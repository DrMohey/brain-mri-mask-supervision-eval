"""Reproducible segmentation, patient, and controlled-occlusion measures."""
from __future__ import annotations
import numpy as np
import torch
from torch.nn import functional as F


def seg_scores(mask_logits, target, threshold=0.5):
    p=(torch.sigmoid(mask_logits)>=threshold).float()
    gt=(target>=.5).float()
    dims=(1,2,3)
    inter=(p*gt).sum(dims)
    area=p.sum(dims)+gt.sum(dims)
    union=area-inter
    dice=((2*inter+1e-6)/(area+1e-6)).cpu().numpy()
    iou=((inter+1e-6)/(union+1e-6)).cpu().numpy()
    return dice,iou


def random_background_region(mask, rng, max_attempts=120):
    """Translate the *same lesion shape* to non-lesion background when possible.

    Falls back to randomly selected non-lesion pixels if no non-overlapping
    translation exists; the metric records this fallback frequency explicitly.
    """
    source=np.asarray(mask)>0.5
    h,w=source.shape
    yy,xx=np.nonzero(source)
    k=len(yy)
    if k==0:return np.zeros_like(source), False
    dxlo,dxhi=-int(xx.min()),int(w-1-xx.max())
    dylo,dyhi=-int(yy.min()),int(h-1-yy.max())
    for _ in range(max_attempts):
        dx=int(rng.integers(dxlo,dxhi+1))
        dy=int(rng.integers(dylo,dyhi+1))
        if dx==0 and dy==0:continue
        y2=yy+dy;x2=xx+dx
        if not np.any(source[y2,x2]):
            out=np.zeros_like(source);out[y2,x2]=True
            return out, True
    candidates=np.flatnonzero(~source)
    number=min(k,len(candidates))
    out=np.zeros(source.size,dtype=bool)
    if number:out[rng.choice(candidates,size=number,replace=False)]=True
    return out.reshape(source.shape),False

@torch.no_grad()
def evaluate(model, loader, device, compute_occlusion=False, occlusion_repeats=5,
             seed=42, gate_ablation=False):
    from .eval import metrics,patient_probabilities
    ys=[];ps=[];pids=[];rows=[];seg_dice=[];seg_iou=[];seg_rows=[];occl=[];gate_pairs=[]
    model.eval()
    for x,m,y,pid,row in loader:
        xx=x.to(device,non_blocking=True); mm=m.to(device,non_blocking=True)
        logits,pred_mask=model(xx)
        proba=logits.softmax(-1)
        ys.extend(y.numpy().tolist());ps.extend(proba.cpu().numpy());pids.extend(list(pid));rows.extend(row.numpy().tolist())
        if pred_mask is not None:
            d,i=seg_scores(pred_mask,mm);seg_dice.extend(d.tolist());seg_iou.extend(i.tolist());seg_rows.extend(row.numpy().tolist())
        if gate_ablation and model.method=='lesion_guided':
            alt,_=model(xx,uniform_gate=True)
            gate_pairs.extend((proba.argmax(1)!=alt.argmax(1)).float().cpu().tolist())
        if compute_occlusion:
            for j in range(len(y)):
                image=xx[j:j+1];mask=mm[j:j+1]
                cls=proba[j].argmax()
                base=float(proba[j,cls])
                filler=image.mean(dim=(2,3),keepdim=True)
                lesion_image=image*(1-mask)+filler*mask
                pt=float(model(lesion_image)[0].softmax(-1)[0,cls])
                bg_drops=[];translated=[]
                for rep in range(occlusion_repeats):
                    rng=np.random.default_rng(seed+int(row[j])*1009+rep)
                    bg,is_translated=random_background_region(mask[0,0].cpu().numpy(),rng)
                    translated.append(bool(is_translated))
                    bm=torch.from_numpy(bg.astype(np.float32)).to(device).view(1,1,*bg.shape)
                    background_image=image*(1-bm)+filler*bm
                    pb=float(model(background_image)[0].softmax(-1)[0,cls])
                    bg_drops.append(base-pb)
                occl.append({'row':int(row[j]),'patient_id':str(pid[j]),'class':int(y[j]),
                             'lesion_drop':base-pt,'background_drop':float(np.mean(bg_drops)),
                             'drop_difference':base-pt-float(np.mean(bg_drops)),
                             'mask_pixels':int(mask.sum()),
                             'translated_shape_fraction':float(np.mean(translated))})
    ys=np.asarray(ys);ps=np.asarray(ps);pids=np.asarray(pids);rows=np.asarray(rows)
    py,pp,keys=patient_probabilities(ys,ps,pids)
    result={'slice':metrics(ys,ps),'patient':metrics(py,pp)}
    if seg_dice:
        result['segmentation']={'n':len(seg_dice),'mean_slice_dice':float(np.mean(seg_dice)),
                                'mean_slice_iou':float(np.mean(seg_iou)),
                                'median_slice_dice':float(np.median(seg_dice)),
                                'median_slice_iou':float(np.median(seg_iou))}
    else: result['segmentation']=None
    if occl:
        result['occlusion']={'n':len(occl),'repeats':occlusion_repeats,
                             'lesion_drop':float(np.mean([z['lesion_drop'] for z in occl])),
                             'matched_random_background_drop':float(np.mean([z['background_drop'] for z in occl])),
                             'paired_drop_difference':float(np.mean([z['drop_difference'] for z in occl])),
                             'shape_matched_fraction':float(np.mean([z['translated_shape_fraction'] for z in occl]))}
    if gate_pairs:
        result['gate_ablation']={'n':len(gate_pairs),'fraction_changed_argmax':float(np.mean(gate_pairs))}
    return result,{'y':ys,'p':ps,'pid':pids,'row':rows,'patient_y':py,'patient_p':pp,'patient_id':keys,
                   'seg_dice':np.asarray(seg_dice),'seg_iou':np.asarray(seg_iou),'seg_rows':np.asarray(seg_rows),'occlusion':occl}
