"""Standalone lesion-aware feature fusion experiment runner (new output folder).
Original LFCR and second-study experiments are untouched.
"""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
from checkpoint_policy import checkpoint_decision, POLICY_VERSION
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_
from src.data import read_cache,NAMES
from src.official_splits import experimental_splits
from src.lesion_fusion import LesionAwareFusionViT, fusion_objective, METHODS
from fusion_interventions import evaluate_fusion_interventions
from src.new_study_data import ChengStudyDataset
from src.new_study_evaluation import evaluate
from src.plots import save_confusion, save_roc



def json_write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')


def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def loader(arr,ix,args,augment,shuffle,device):
    ds=ChengStudyDataset(arr,ix,augment=augment,augmentation=args.augmentation)
    return DataLoader(ds,batch_size=args.batch_size,shuffle=shuffle,num_workers=args.workers,
                      pin_memory=(device.type=='cuda'))


def train_epoch(model,data,device,optimizer,args):
    model.train();tot=0.;samples=0;log={'ce':0.,'bce':0.,'dice_loss':0.}
    for x,m,y,_,_ in data:
        x=x.to(device,non_blocking=True);m=m.to(device,non_blocking=True);y=y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss,parts=fusion_objective(model,x,m,y,seg_weight=args.seg_weight,
                     dice_weight=args.dice_weight,positive_weight=args.pos_weight)
        if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss')
        loss.backward();clip_grad_norm_(model.parameters(),1.)
        optimizer.step();batch=len(x);samples+=batch;tot+=float(loss.detach())*batch
        for k,v in parts.items():log[k]+=v*batch
    return tot/max(samples,1), {k:v/max(samples,1) for k,v in log.items()}

@torch.no_grad()
def validate(model, data, device):
    """Evaluate on validation ONLY; never inspect the held-out test fold for selection.

    Checkpoint ranking: patient macro-F1, tie broken by lower slice-level CE.
    Segmentation Dice/IoU are diagnostic only, NOT part of model selection.
    """
    model.eval()
    loss_sum=0.0; n=0; labels=[]; probs=[]; pids=[]
    dice_sum=0.0; iou_sum=0.0; n_masks=0
    from torch.nn import functional as F
    from src.eval import patient_probabilities, metrics
    for x, mask, y, pid, _ in data:
        x=x.to(device, non_blocking=True)
        logits, mask_logits=model(x)
        loss_sum += F.cross_entropy(logits, y.to(device), reduction='sum').item()
        n += len(y)
        labels.extend(y.tolist())
        probs.extend(logits.softmax(-1).cpu().numpy())
        pids.extend(pid)
        gt=(mask.to(device, non_blocking=True)>0.5).flatten(1)
        predicted=(torch.sigmoid(mask_logits)>0.5).flatten(1)
        intersection=(predicted & gt).sum(1).float()
        union=(predicted | gt).sum(1).float()
        total=predicted.sum(1).float()+gt.sum(1).float()
        dice_sum += ((2*intersection+1e-6)/(total+1e-6)).sum().item()
        iou_sum += ((intersection+1e-6)/(union+1e-6)).sum().item()
        n_masks += len(y)
    if n==0:
        raise ValueError('Validation split is empty')
    yy=np.asarray(labels); pp=np.asarray(probs); pid=np.asarray(pids)
    py, pr, _=patient_probabilities(yy,pp,pid)
    score=metrics(py,pr)['macro_f1']
    return {
        'patient_macro_f1':float(score),
        'slice_ce':float(loss_sum/n),
        'mean_slice_dice':float(dice_sum/n_masks),
        'mean_slice_iou':float(iou_sum/n_masks),
        'val_patients':len(py),
        'val_slices':n,
    }


def find_occlusion_subset(arr,test_indices,num_samples,seed):
    if num_samples < 0: raise ValueError('--occlusion-samples must be >=0')
    if num_samples == 0:return np.asarray(test_indices,dtype=int)
    # Deterministic, equal-class sampling across methods, not based on model accuracy.
    rng=np.random.default_rng(seed);inds=np.asarray(test_indices,dtype=int)
    bins=[rng.permutation(inds[arr['labels'][inds]==c]) for c in range(3)]
    selected=[]
    for i in range(max(map(len,bins))):
        for c in range(3):
            if i < len(bins[c]) and len(selected)<num_samples:selected.append(int(bins[c][i]))
        if len(selected)>=num_samples:break
    return np.asarray(selected,dtype=int)


def picture(model,arr,indices,device,dest):
    """Images are held-out MRI and predicted masks; no GT masks in forward pass."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if model.method not in METHODS:return
    rng=np.random.default_rng(2026);chosen=[]
    ix=np.asarray(indices)
    for cls in range(3):
        options=ix[arr['labels'][ix]==cls]
        if len(options):chosen.append(int(rng.choice(options)))
    ds=ChengStudyDataset(arr,chosen,augmentation='none')
    fig,ax=plt.subplots(len(chosen),3,figsize=(9,3*len(chosen)),squeeze=False)
    model.eval()
    with torch.no_grad():
        for j,(x,m,y,pid,row) in enumerate(ds):
            p,ml=model(x[None].to(device)); pred=torch.sigmoid(ml)[0,0].cpu().numpy()
            image=arr['images'][row]/255.
            gt=arr['masks'][row]>0
            ax[j,0].imshow(image,cmap='gray');ax[j,0].set_title(f'{NAMES[y]} | original MRI')
            ax[j,1].imshow(image,cmap='gray');ax[j,1].contour(gt,colors='lime',linewidths=1.1);ax[j,1].set_title('Expert contour (evaluation only)')
            ax[j,2].imshow(image,cmap='gray');ax[j,2].imshow(pred,cmap='magma',alpha=.48,vmin=0,vmax=1)
            ax[j,2].set_title('Model-predicted lesion probability')
    for a in ax.flat:a.axis('off')
    fig.tight_layout();fig.savefig(dest,dpi=175);plt.close(fig)


def run_one(args,arr,method,fold,device,kind):
    set_seed(args.seed+fold)  # same initialization and data-shuffle RNG per method
    tr,va,te=experimental_splits(arr,protocol=args.split_protocol,fold=fold,
                                 folds=5,seed=args.seed,cvind_path=args.cvind)
    protocol='real_'+args.split_protocol if kind=='real' else 'synthetic_smoke'
    dest=Path(args.output)/protocol/method/f'fold{fold}'
    metrics_path=dest/'metrics.json'
    if metrics_path.exists() and not args.overwrite:
        saved=json.loads(metrics_path.read_text(encoding='utf8'))
        if (saved.get('method')==method and saved.get('fold')==fold and
                saved.get('seed')==args.seed and saved.get('augmentation')==args.augmentation and
                saved.get('experiment_config',{})==settings(args)):
            print('SKIPPING completed run:',metrics_path,flush=True)
            return saved
        raise RuntimeError(f'Existing results use different hyperparameters: {dest}\n'
                           'Choose another --output or explicitly --overwrite.')
    if dest.exists() and any(dest.iterdir()) and not args.overwrite:
        raise RuntimeError(f'Incomplete run exists in {dest}; do not overwrite by accident. '
                           'Use a different --output or --overwrite to restart.')
    dest.mkdir(parents=True,exist_ok=True)
    dltr=loader(arr,tr,args,True,True,device);dlva=loader(arr,va,args,False,False,device)
    dlte=loader(arr,te,args,False,False,device)
    print(f'{method},fold={fold}: train={len(tr)} / val={len(va)} / test={len(te)} '
          f'patients={len(set(arr["pids"][tr]))}/{len(set(arr["pids"][va]))}/{len(set(arr["pids"][te]))}',flush=True)
    np.savez_compressed(dest/'split_indices.npz',train=tr,val=va,test=te)
    model=LesionAwareFusionViT(method,backbone=args.backbone,pretrained=not args.no_pretrained,
                             image_size=arr['images'].shape[-1],
                             min_global_fraction=args.min_global_fraction,roi_power=args.roi_power).to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    best_f1=None; best_ce=float('inf'); best_dice=None; best_epoch=0; bad=0; hist=[]
    for epoch in range(1,args.epochs+1):
        trloss,parts=train_epoch(model,dltr,device,optim,args)
        val=validate(model,dlva,device)
        val_patient_f1=val['patient_macro_f1']; val_ce=val['slice_ce']
        reason=checkpoint_decision(val_patient_f1, val_ce, best_f1, best_ce,
                                   f1_tol=args.checkpoint_f1_tol,
                                   ce_tol=args.checkpoint_ce_tol)
        if reason is not None:
            best_f1=val_patient_f1
            best_ce=val_ce
            best_dice=val['mean_slice_dice']
            best_epoch=epoch
            bad=0
            torch.save({'state_dict':model.state_dict(), 'model':method,
                        'backbone':args.backbone,
                        'best_val_patient_macro_f1':best_f1,
                        'best_val_ce':best_ce, 'best_val_dice':best_dice,
                        'checkpoint_policy':POLICY_VERSION,
                        'epoch':epoch, 'config':settings(args)},dest/'best.pt')
        else:
            bad+=1
        h={'epoch':epoch,'train_total_loss':trloss,
           'val_ce':val_ce,'val_patient_macro_f1':val_patient_f1,
           'val_mean_slice_dice':val['mean_slice_dice'],
           'val_mean_slice_iou':val['mean_slice_iou'],
           'checkpoint_saved':bool(reason),
           'checkpoint_reason':reason,
           'patience_counter':bad,
           **{'train_'+k:v for k,v in parts.items()}}
        hist.append(h)
        marker=(' [SAVED: '+reason+']') if reason else ''
        print(f'[{method}, fold={fold}] epoch={epoch:02d} objective={trloss:.4f} '
              f'val_ce={val_ce:.4f} val_patient_F1={val_patient_f1:.4f} '
              f'val_Dice={val["mean_slice_dice"]:.4f}' + marker,flush=True)
        if bad >= args.patience:
            print(f'Early stopping: {bad} epochs without F1 or tie-CE improvement',flush=True)
            break
    checkpoint=torch.load(dest/'best.pt',map_location=device,weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    score,raw=evaluate(model,dlte,device,compute_occlusion=False,
                      gate_ablation=False)
    interventions,intervention_raw=evaluate_fusion_interventions(model,dlte,device)
    score['feature_interventions']=interventions
    if method=='adaptive_fusion':
        patient_rows={'pid':intervention_raw['pid'],'true':intervention_raw['true']}
        for intervention_mode,pred in intervention_raw['patient_probabilities'].items():
            for c,label in enumerate(NAMES):
                patient_rows[f'{intervention_mode}_p_{label.lower()}']=pred[:,c]
        pd.DataFrame(patient_rows).to_csv(dest/'fusion_intervention_patients.csv',index=False)
    if args.occlusion_samples>=0:
        inds=find_occlusion_subset(arr,te,args.occlusion_samples,args.seed+fold)
        dl_occlusion=loader(arr,inds,args,False,False,device)
        occ,raw_occ=evaluate(model,dl_occlusion,device,compute_occlusion=True,
                            occlusion_repeats=args.occlusion_repeats,seed=args.seed+fold)
        score['occlusion']=occ['occlusion']
        pd.DataFrame(raw_occ['occlusion']).to_csv(dest/'occlusion_samples.csv',index=False)
    score.update({'provenance':'REAL_CHENG_IMAGES' if kind=='real' else 'SYNTHETIC_SMOKE_TEST_NOT_MEDICAL',
                  'study':'lesion_aware_feature_fusion_extension','method':method,'backbone':args.backbone,
                  'fold':fold,'seed':args.seed,'split_protocol':args.split_protocol,
                  'augmentation':args.augmentation,'best_epoch':best_epoch,
                  'epochs_completed':len(hist),'best_val_patient_macro_f1':best_f1,
                  'best_val_ce':best_ce,'best_val_dice':best_dice,
                  'checkpoint_policy':POLICY_VERSION,
                  'parameters':sum(p.numel() for p in model.parameters()),
                  'train_slices':len(tr),'val_slices':len(va),'test_slices':len(te),
                  'train_patients':len(set(arr['pids'][tr])),'val_patients':len(set(arr['pids'][va])),
                  'test_patients':len(set(arr['pids'][te])),
                  'experiment_config':settings(args)})
    json_write(dest/'metrics.json',score);json_write(dest/'history.json',hist)
    p=pd.DataFrame({'row':raw['row'],'pid':raw['pid'],'true':raw['y'],
                    **{f'p_{label.lower()}':raw['p'][:,i] for i,label in enumerate(NAMES)}})
    p.to_csv(dest/'slice_predictions.csv',index=False)
    pd.DataFrame({'pid':raw['patient_id'],'true':raw['patient_y'],
                  **{f'p_{label.lower()}':raw['patient_p'][:,i] for i,label in enumerate(NAMES)}}).to_csv(dest/'patient_predictions.csv',index=False)
    if len(raw['seg_rows']):
        pd.DataFrame({'row':raw['seg_rows'],'dice':raw['seg_dice'], 'iou':raw['seg_iou']}).to_csv(dest/'mask_predictions_metrics.csv',index=False)
    save_confusion(raw['patient_y'],raw['patient_p'],dest/'confusion_patient.png')
    save_roc(raw['patient_y'],raw['patient_p'],dest/'roc_patient.png')
    if method!='baseline':picture(model,arr,te,device,dest/'mask_examples.png')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,3));ax.plot([r['epoch'] for r in hist],
        [r['val_patient_macro_f1'] for r in hist],label='Validation patient macro-F1')
    ax.set(xlabel='Epoch',ylabel='Macro-F1',title='Validation: checkpoint selection')
    ax.axvline(best_epoch,color='gray',linestyle='--',alpha=.6,label=f'Selected epoch {best_epoch}')
    ax.legend(fontsize=8)
    ax.grid(alpha=.2);fig.tight_layout();fig.savefig(dest/'validation_macro_f1.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,3.2))
    axs[0].plot([r['epoch'] for r in hist],[r['val_ce'] for r in hist],label='Val CE')
    axs[0].set(title='Validation CE',xlabel='Epoch',ylabel='CE')
    axs[1].plot([r['epoch'] for r in hist],[r['val_mean_slice_dice'] for r in hist],label='Val Dice')
    axs[1].set(title='Validation mask Dice (diagnostic)',xlabel='Epoch',ylabel='Dice')
    for a in axs:
        a.axvline(best_epoch,color='gray',linestyle='--',alpha=.6)
        a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(dest/'validation_ce_dice.png',dpi=170);plt.close(fig)
    json_write(dest/'checkpoint_summary.json', {
        'selected_epoch':best_epoch,'best_patient_macro_f1':best_f1,
        'best_validation_ce':best_ce,'validation_dice_at_selected_epoch':best_dice,
        'rule':POLICY_VERSION, 'f1_tolerance':args.checkpoint_f1_tol,
        'ce_tolerance':args.checkpoint_ce_tol,
        'selection_uses_test':False, 'dice_used_to_select_checkpoint':False})
    print('Saved',metrics_path,flush=True)
    return score


def settings(args):
    return {'lr':args.lr,'weight_decay':args.weight_decay,'seg_weight':args.seg_weight,
            'dice_weight':args.dice_weight,'pos_weight':args.pos_weight,
            'min_global_fraction':args.min_global_fraction,'roi_power':args.roi_power,'patience':args.patience,
            'occlusion_samples':args.occlusion_samples,'occlusion_repeats':args.occlusion_repeats,
            'epochs_max':args.epochs,'pretrained':not args.no_pretrained,
            'batch_size':args.batch_size,
            'checkpoint_policy':POLICY_VERSION,
            'checkpoint_f1_tol':args.checkpoint_f1_tol,
            'checkpoint_ce_tol':args.checkpoint_ce_tol,
            'deterministic':args.deterministic}


def main():
    p=argparse.ArgumentParser(description='Lesion-aware feature fusion controlled study')
    p.add_argument('--cache',default='data/cheng_224.npz')
    p.add_argument('--cvind',default='data/original_zips/cvind.mat')
    p.add_argument('--split-protocol',choices=['official','stem','grouped'],default='official')
    p.add_argument('--method',choices=list(METHODS)+['all'],default='adaptive_fusion')
    p.add_argument('--backbone',choices=['deit','toy'],default='deit')
    p.add_argument('--fold',type=int,default=0)
    p.add_argument('--all-folds',action='store_true')
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--patience',type=int,default=9)
    p.add_argument('--checkpoint-f1-tol',type=float,default=1e-5,
                   help='Patient macro-F1 equivalence tolerance for CE tie-break')
    p.add_argument('--checkpoint-ce-tol',type=float,default=1e-6,
                   help='Minimum CE reduction required for tie-break')
    p.add_argument('--deterministic',action='store_true',
                   help='Request deterministic PyTorch kernels when possible')
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--weight-decay',type=float,default=.01)
    p.add_argument('--seg-weight',type=float,default=.5)
    p.add_argument('--dice-weight',type=float,default=.5)
    p.add_argument('--pos-weight',type=float,default=4.)
    p.add_argument('--min-global-fraction',type=float,default=.2)
    p.add_argument('--roi-power',type=float,default=2.0)
    p.add_argument('--augmentation',choices=['mri','legacy','none'],default='mri')
    p.add_argument('--occlusion-samples',type=int,default=60,
                   help='0 uses ALL test slices; positive selects deterministic balanced subset')
    p.add_argument('--occlusion-repeats',type=int,default=5)
    p.add_argument('--output',default='results_fusion_checkpoint_v2')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--no-pretrained',action='store_true')
    p.add_argument('--overwrite',action='store_true',help='Deliberately replace same-run checkpoint and metrics')
    args=p.parse_args()
    if args.epochs<1 or args.patience<1 or args.batch_size<1 or args.occlusion_repeats<1:
        p.error('epochs/patience/batch-size/occlusion-repeats must be positive')
    if not (0<=args.fold<=4):p.error('--fold must be 0 to 4')
    if not 0<=args.min_global_fraction<.5:p.error('Invalid --min-global-fraction')
    if args.roi_power<1:p.error('Invalid --roi-power')
    if args.checkpoint_f1_tol < 0 or args.checkpoint_ce_tol < 0:
        p.error('Checkpoint tolerances must be non-negative')
    set_seed(args.seed);torch.set_num_threads(min(4,torch.get_num_threads()))
    if args.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(
            True, warn_only=False
        )
    device=torch.device('cuda' if args.device=='cuda' or (args.device=='auto' and torch.cuda.is_available()) else 'cpu')
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA not available')
    arr=read_cache(args.cache)
    kind='synthetic' if str(arr.get('kind',''))=='synthetic' else 'real'
    if kind=='real':
        if args.backbone=='toy':raise ValueError('Toy backbone forbidden for real MRI experiments')
        if len(arr['labels'])!=3064 or len(set(arr['pids'].astype(str)))!=233:
            raise ValueError('Expected the complete 3,064 slices and 233 official PID labels')
    else:
        print('*** SYNTHETIC SMOKE TEST — NOT FOR RESEARCH RESULTS ***')
        if args.split_protocol=='official':raise ValueError('Use --split-protocol grouped for synthetic smoke test')
    print('Torch:',torch.__version__,'device:',device,'cache:',kind,
          'images:',len(arr['labels']),'protocol:',args.split_protocol,flush=True)
    methods=METHODS if args.method=='all' else (args.method,)
    folds=range(5) if args.all_folds else (args.fold,)
    for fold in folds:
        for method in methods:
            run_one(args,arr,method,fold,device,kind)
    d=Path(args.output)/('real_'+args.split_protocol if kind=='real' else 'synthetic_smoke')
    summaries=[]
    for file in d.glob('*/fold*/metrics.json'):
        row=json.loads(file.read_text(encoding='utf8'))
        if row.get('provenance')==('REAL_CHENG_IMAGES' if kind=='real' else 'SYNTHETIC_SMOKE_TEST_NOT_MEDICAL'):
            summaries.append(row)
    json_write(d/'summary.json',summaries)
    rows=[]
    for r in summaries:
        rows.append({'method':r['method'],'fold':r['fold'],'patients':r['patient']['n'],
            'patient_macro_f1':r['patient']['macro_f1'],'patient_accuracy':r['patient']['accuracy'],
            'patient_auc':r['patient']['macro_auc_ovr'],
            'slice_macro_f1':r['slice']['macro_f1'],
            'mask_dice':None if not r['segmentation'] else r['segmentation']['mean_slice_dice'],
            'mask_iou':None if not r['segmentation'] else r['segmentation']['mean_slice_iou'],
            'lesion_minus_bg_occlusion':None if not r.get('occlusion') else r['occlusion']['paired_drop_difference']})
    pd.DataFrame(rows).sort_values(['fold','method']).to_csv(d/'summary.csv',index=False)
    print('Completed results:',len(summaries),'(expected 15 for 3 methods x 5 folds). Output:',d,flush=True)

if __name__=='__main__':main()
