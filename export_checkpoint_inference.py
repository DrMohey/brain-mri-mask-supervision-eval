#!/usr/bin/env python3
"""Re-run inference from the frozen best.pt checkpoints on each held-out fold.

Purpose (no training, no re-selection):
  1. Reproducibility check: recomputed slice probabilities vs saved slice_predictions.csv.
  2. Traceable per-slice records: PID, fold, method, class probabilities,
     per-slice Dice/IoU vs the expert mask, fusion gate alpha, and
     inference-time mask-confidence features (computed WITHOUT the expert mask).
  3. Mask-confidence deferral: risk-coverage/AURC when the system defers
     units whose predicted lesion map is uncertain.
  4. Traceable qualitative figures: for each class, the held-out slices at the
     10th, 50th and 90th percentile of adaptive-fusion Dice (a fixed rule, not
     hand-picked), shown for all three representations with PID/fold/Dice.

Usage (project root):
    .venv\\Scripts\\python.exe export_checkpoint_inference.py
    .venv\\Scripts\\python.exe export_checkpoint_inference.py --protocol-dir results_paper1_STRICT_FINAL_seed42/real_official --output results_step1_inference_official
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import read_cache
from src.lesion_fusion import LesionAwareFusionViT, METHODS
from src.new_study_data import ChengStudyDataset
from analyze_step1_reliability import aurc, risk_coverage

CLASS_NAMES = ('Meningioma', 'Glioma', 'Pituitary')
PCOLS = ['p_meningioma', 'p_glioma', 'p_pituitary']


@torch.no_grad()
def infer_fold(ckpt_path, arr, test_ix, method, device, batch=32, backbone='deit'):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = ck.get('config', {})
    if backbone != 'deit':
        from src.cnn_backbone import LesionAwareFusionCNN as Model
    else:
        Model = LesionAwareFusionViT
    model = Model(method, backbone=backbone, pretrained=False,
                                 image_size=arr['images'].shape[-1],
                                 min_global_fraction=cfg.get('min_global_fraction', 0.2),
                                 roi_power=cfg.get('roi_power', 2.0))
    model.load_state_dict(ck['state_dict'])
    model.to(device).eval()
    ds = ChengStudyDataset(arr, test_ix, augment=False, augmentation='mri')
    rows, masks = [], {}
    for s in range(0, len(ds), batch):
        items = [ds[k] for k in range(s, min(s + batch, len(ds)))]
        x = torch.stack([it[0] for it in items]).to(device)
        m = torch.stack([it[1] for it in items]).to(device)
        logits, mask_logits = model(x)
        prob = torch.softmax(logits.float(), 1).cpu().numpy()
        mp = torch.sigmoid(mask_logits.float())
        # Gate value for fusion (recomputed exactly as in forward()).
        tokens = model.encoder.forward_features(x)
        g = model.global_proj(tokens[:, 0, :])
        patches = tokens[:, model.prefix:, :]
        b, n, c = patches.shape; h = int(round(n ** .5))
        low = torch.sigmoid(model.mask_head(patches.transpose(1, 2).reshape(b, c, h, h))).flatten(1)
        w = low.clamp_min(1e-6) ** model.roi_power; w = w / w.sum(1, keepdim=True)
        l_ = model.lesion_proj((w.unsqueeze(-1) * patches).sum(1))
        lo = model.min_global_fraction
        alpha = (lo + (1 - 2 * lo) * torch.sigmoid(model.gate_net(torch.cat([g, l_], -1)))).squeeze(1)
        pred_bin = (mp > 0.5).float()
        inter = (pred_bin * m).flatten(1).sum(1)
        den = pred_bin.flatten(1).sum(1) + m.flatten(1).sum(1)
        union = ((pred_bin + m) > 0).float().flatten(1).sum(1)
        dice = torch.where(den > 0, 2 * inter / den.clamp_min(1), torch.ones_like(den))
        iou = torch.where(union > 0, inter / union.clamp_min(1), torch.ones_like(union))
        # Expert-mask-free confidence features of the predicted lesion map.
        pix_ent = -(mp * mp.clamp_min(1e-7).log() + (1 - mp) * (1 - mp).clamp_min(1e-7).log())
        fg = pred_bin.flatten(1).sum(1)
        fg_conf = torch.where(fg > 0, (mp * pred_bin).flatten(1).sum(1) / fg.clamp_min(1),
                              torch.zeros_like(fg))
        roi_entropy = -(w * w.clamp_min(1e-12).log()).sum(1) / np.log(n)
        for k, it in enumerate(items):
            idx = int(it[4])
            rows.append({'row': idx, 'pid': it[3], 'true': int(it[2]),
                         **{c_: float(prob[k, j]) for j, c_ in enumerate(PCOLS)},
                         'dice': float(dice[k]), 'iou': float(iou[k]),
                         'alpha_global': float(alpha[k]) if method == 'adaptive_fusion' else np.nan,
                         'mask_fg_fraction': float(fg[k] / pred_bin[k].numel()),
                         'mask_fg_confidence': float(fg_conf[k]),
                         'mask_mean_pixel_entropy': float(pix_ent[k].mean()),
                         'roi_weight_entropy_norm': float(roi_entropy[k])})
            masks[idx] = mp[k, 0].cpu().numpy().astype(np.float16)
    return pd.DataFrame(rows), masks, int(ck.get('epoch', -1))


def deferral_table(df_m, method, level='pid'):
    """PID-level AURC for classifier vs mask-confidence deferral signals."""
    agg = df_m.groupby('pid').agg(true=('true', 'first'), **{c: (c, 'mean') for c in PCOLS},
                                  mask_fg_conf=('mask_fg_confidence', 'mean'),
                                  mask_entropy=('mask_mean_pixel_entropy', 'mean'),
                                  roi_entropy=('roi_weight_entropy_norm', 'mean'))
    p = agg[PCOLS].to_numpy(); y = agg['true'].to_numpy(int)
    corr = (p.argmax(1) == y).astype(float)
    sig = {'max_prob': p.max(1),
           'mask_fg_confidence': agg['mask_fg_conf'].to_numpy(),
           'neg_mask_entropy': -agg['mask_entropy'].to_numpy(),
           'neg_roi_entropy': -agg['roi_entropy'].to_numpy(),
           # rank-average of classifier and mask confidence
           'combined_rank': (pd.Series(p.max(1)).rank().to_numpy() +
                             pd.Series(agg['mask_fg_conf'].to_numpy()).rank().to_numpy())}
    out = []
    for name, s in sig.items():
        cov, risk = risk_coverage(s, corr)
        out.append({'method': method, 'level': level, 'signal': name, 'n_units': len(y),
                    'errors_total': int((1 - corr).sum()), 'aurc': aurc(s, corr),
                    'risk_at_cov90': float(risk[int(np.ceil(.9 * len(y))) - 1]),
                    'risk_at_cov80': float(risk[int(np.ceil(.8 * len(y))) - 1])})
    return out


def qualitative_figures(arr, recs, masks, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fus = recs['adaptive_fusion']
    fus = fus[fus['true'].notna()]
    chosen = []
    for c in range(3):
        sub = fus[fus['true'] == c].sort_values('dice').reset_index(drop=True)
        for q in (0.10, 0.50, 0.90):
            r = sub.iloc[int(round(q * (len(sub) - 1)))]
            chosen.append((c, q, int(r['row'])))
    log = []
    for c in range(3):
        picks = [t for t in chosen if t[0] == c]
        fig, axes = plt.subplots(len(picks), 4, figsize=(12, 3.1 * len(picks)))
        for i, (_, q, row) in enumerate(picks):
            img = arr['images'][row]; gt = arr['masks'][row] > 0
            axes[i, 0].imshow(img, cmap='gray'); axes[i, 0].contour(gt, levels=[.5], colors='lime', linewidths=1)
            pid = str(arr['pids'][row]); fold = int(recs['adaptive_fusion'].set_index('row').loc[row, 'fold'])
            axes[i, 0].set_title(f'PID {pid} | fold {fold} | P{int(q*100)}\nExpert contour', fontsize=8)
            for j, m in enumerate(METHODS, start=1):
                r = recs[m].set_index('row').loc[row]
                pm = masks[m][row].astype(np.float32)
                pred = int(np.argmax([r[c_] for c_ in PCOLS]))
                axes[i, j].imshow(img, cmap='gray')
                axes[i, j].imshow(np.ma.masked_less(pm, .1), cmap='inferno', alpha=.55, vmin=0, vmax=1)
                axes[i, j].contour(gt, levels=[.5], colors='lime', linewidths=.8)
                axes[i, j].contour(pm, levels=[.5], colors='cyan', linewidths=.8)
                ok = 'correct' if pred == c else f'pred {CLASS_NAMES[pred]}'
                axes[i, j].set_title(f'{m}\nDice {r["dice"]*100:.1f}% | {ok}', fontsize=8)
                log.append({'class': CLASS_NAMES[c], 'percentile_rule': q, 'row': row, 'pid': pid,
                            'fold': fold, 'method': m, 'dice': r['dice'],
                            'pred': CLASS_NAMES[pred], 'p_true': r[PCOLS[c]]})
            for a in axes[i]:
                a.axis('off')
        fig.suptitle(f'{CLASS_NAMES[c]}: held-out slices at P10/P50/P90 of adaptive-fusion Dice '
                     '(green = expert, cyan = prediction > 0.5)', fontsize=9)
        fig.tight_layout()
        fig.savefig(outdir / f'qualitative_traceable_{CLASS_NAMES[c].lower()}.png', dpi=250)
        plt.close(fig)
    pd.DataFrame(log).to_csv(outdir / 'qualitative_traceable_cases.csv', index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default='data/cheng_224.npz')
    ap.add_argument('--protocol-dir', default='results_paper1_GROUPAWARE_seed42/real_stem')
    ap.add_argument('--output', default='results_step1_inference_groupaware')
    ap.add_argument('--backbone', choices=['deit', 'resnet50'], default='deit')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    arr = read_cache(a.cache)
    device = torch.device(a.device)
    recs, masks, repro, defer = {}, {m: {} for m in METHODS}, [], []
    for m in METHODS:
        frames = []
        for fold in range(5):
            fdir = Path(a.protocol_dir) / m / f'fold{fold}'
            te = np.load(fdir / 'split_indices.npz')['test']
            df, mk, ep = infer_fold(fdir / 'best.pt', arr, te, m, device, backbone=a.backbone)
            df['fold'] = fold; df['method'] = m; df['checkpoint_epoch'] = ep
            saved = pd.read_csv(fdir / 'slice_predictions.csv', dtype={'pid': str}).set_index('row')
            diff = np.abs(saved.loc[df['row'], PCOLS].to_numpy() - df[PCOLS].to_numpy())
            same_pred = (saved.loc[df['row'], PCOLS].to_numpy().argmax(1) == df[PCOLS].to_numpy().argmax(1))
            repro.append({'method': m, 'fold': fold, 'slices': len(df), 'max_abs_prob_diff': float(diff.max()),
                          'mean_abs_prob_diff': float(diff.mean()), 'argmax_agreement': float(same_pred.mean()),
                          'mean_dice_recomputed': float(df['dice'].mean())})
            print(f'{m} fold{fold}: slices={len(df)} max|dp|={diff.max():.2e} '
                  f'argmax agree={same_pred.mean():.4f} dice={df["dice"].mean():.4f}', flush=True)
            frames.append(df); masks[m].update(mk)
        recs[m] = pd.concat(frames, ignore_index=True)
        recs[m].to_csv(out / f'slice_records_{m}.csv', index=False)
        defer += deferral_table(recs[m], m)
    pd.DataFrame(repro).to_csv(out / 'reproducibility_check.csv', index=False)
    dt = pd.DataFrame(defer); dt.to_csv(out / 'mask_confidence_deferral.csv', index=False)
    print('\n', dt.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    gate = recs['adaptive_fusion'].groupby('true')['alpha_global'].describe()
    gate.to_csv(out / 'fusion_gate_by_class.csv')
    print('\nFusion gate alpha (weight on global branch) by class:\n', gate.to_string())
    qualitative_figures(arr, recs, masks, out)
    (out / 'README.json').write_text(json.dumps({
        'protocol_dir': a.protocol_dir, 'note': 'Inference only from frozen best.pt; no training or selection.',
        'qualitative_rule': 'per class, held-out slices at P10/P50/P90 of adaptive-fusion slice Dice'},
        indent=2), encoding='utf-8')
    print('\nSaved to', out.resolve())


if __name__ == '__main__':
    main()
