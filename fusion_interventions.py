"""Test-time fusion ablations on the SAME trained checkpoint (no expert masks)."""
from __future__ import annotations
import numpy as np
import torch
from src.eval import metrics,patient_probabilities

MODES=('native','uniform_roi','shifted_roi','global_branch_only','lesion_branch_only')

@torch.no_grad()
def evaluate_fusion_interventions(model,loader,device):
    model.eval()
    observations={mode:[] for mode in MODES}
    ylist=[];pids=[];rows=[];gate=[]
    for x,m,y,pid,row in loader:
        xx=x.to(device,non_blocking=True)
        _,_,aux=model(xx,return_aux=True)
        gate.append((float(aux['mean_alpha_global']),len(y)))
        for mode in MODES:
            logits,_=model(xx,intervention=mode)
            observations[mode].append(logits.softmax(-1).cpu().numpy())
        ylist.extend(y.tolist());pids.extend(list(pid));rows.extend(row.tolist())
    yy=np.asarray(ylist,dtype=int);pids=np.asarray(pids,dtype=str)
    p={mode:np.concatenate(chunks) for mode,chunks in observations.items()}
    ref=p['native']
    yp,pp,patient_ids=patient_probabilities(yy,ref,pids)
    by_mode={};patient_probs={}
    for mode in MODES:
        ypm,ppm,ids=patient_probabilities(yy,p[mode],pids)
        if not np.array_equal(patient_ids,ids) or not np.array_equal(yp,ypm):
            raise RuntimeError('Patient alignment mismatch during gate ablation')
        patient_probs[mode]=ppm
        by_mode[mode]={
            'slice':metrics(yy,p[mode]),'patient':metrics(yp,ppm),
            'changed_slice_predictions':int((p[mode].argmax(1)!=ref.argmax(1)).sum()),
            'changed_patient_predictions':int((ppm.argmax(1)!=pp.argmax(1)).sum()),
            'mean_abs_probability_delta_slice':float(np.abs(p[mode]-ref).mean()),
            'mean_abs_probability_delta_patient':float(np.abs(ppm-pp).mean())
        }
    avg_alpha=sum(alpha*n for alpha,n in gate)/max(sum(n for _,n in gate),1)
    return {'by_mode':by_mode,'mean_global_gate_weight':avg_alpha,'n_patients':len(patient_ids)}, {
        'pid':patient_ids,'true':yp,'patient_probabilities':patient_probs,
        'slice_rows':np.asarray(rows,dtype=int),'slice_labels':yy,'slice_pids':pids,
        'slice_probabilities':p}
