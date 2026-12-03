import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import confusion_matrix,roc_auc_score,accuracy_score,f1_score,balanced_accuracy_score,precision_score,recall_score

LABELS=[0,1,2]


def probabilities(model,loader,device):
    model.eval();ys=[];pred=[];pids=[];rows=[]
    with torch.no_grad():
        for x,m,y,pid,idx in loader:
            a=torch.softmax(model(x.to(device)),dim=1).cpu().numpy()
            pred.append(a);ys.extend(y.numpy().tolist());pids.extend(pid);rows.extend(idx.numpy().tolist())
    return np.array(ys),np.concatenate(pred),np.array(pids),np.array(rows)


def metrics(y,pr):
    yp=pr.argmax(axis=1)
    result={'n':int(len(y)),'accuracy':float(accuracy_score(y,yp)),'macro_f1':float(f1_score(y,yp,labels=LABELS,average='macro',zero_division=0)),
        'balanced_acc':float(balanced_accuracy_score(y,yp)),'macro_precision':float(precision_score(y,yp,labels=LABELS,average='macro',zero_division=0)),
        'macro_recall':float(recall_score(y,yp,labels=LABELS,average='macro',zero_division=0)),
        'confusion':confusion_matrix(y,yp,labels=LABELS).tolist(),
        'per_class_recall':recall_score(y,yp,labels=LABELS,average=None,zero_division=0).tolist()}
    try:result['macro_auc_ovr']=float(roc_auc_score(y,pr,labels=LABELS,multi_class='ovr',average='macro'))
    except ValueError:result['macro_auc_ovr']=None
    return result


def patient_probabilities(y,pr,pids):
    keys=sorted(set(pids.tolist())); yy=[]; pp=[]
    for pid in keys:
        which=(pids==pid)
        unique=np.unique(y[which])
        if len(unique)!=1:raise ValueError('Single patient assigned multiple tumor labels: '+pid)
        yy.append(unique[0]);pp.append(pr[which].mean(0))
    return np.asarray(yy),np.asarray(pp),keys


def gradcam(model,x,target=None,backbone='deit'):
    """Gradient-weighted feature attribution, using ViT patch embeddings or CNN late features.
    ViT output is 14x14 for 224x224/16. It is not an expert segmentation map.
    """
    mod=model.layer4[-1] if backbone=='resnet' else model.patch_embed.proj
    box={}
    def hook(module,inp,out):
        box['features']=out
        out.register_hook(lambda grad: box.__setitem__('grad',grad))
    handle=mod.register_forward_hook(hook)
    was_training=model.training
    model.eval()
    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            y=model(x)
            if target is None:target=y.argmax(dim=1)
            target=torch.as_tensor(target,device=y.device).reshape(-1)
            y.gather(1,target[:,None]).sum().backward()
            feat=box['features'].detach();grad=box['grad'].detach()
            heat=F.relu((feat*grad.mean(dim=(2,3),keepdim=True)).sum(dim=1,keepdim=True))
            heat=F.interpolate(heat,size=x.shape[-2:],mode='bilinear',align_corners=False)
            heat=heat-heat.amin(dim=(-2,-1),keepdim=True)
            heat=heat/(heat.amax(dim=(-2,-1),keepdim=True)+1e-8)
            return heat.squeeze(1).cpu().numpy()
    finally:
        handle.remove();model.train(was_training);model.zero_grad(set_to_none=True)


def xai_metrics(model,loader,device,backbone='deit',max_samples=60):
    lesion_relevance=[];localization_iou=[];delta_lesion=[];delta_background=[];examples=[]
    model.eval()
    for x,m,y,pids,rows in loader:
        for i in range(len(x)):
            if len(lesion_relevance)>=max_samples:break
            xx=x[i:i+1].to(device); mm=m[i:i+1].to(device)
            h=gradcam(model,xx,backbone=backbone)[0]
            mask=mm[0,0].cpu().numpy()>0.5
            relevance=float((h*mask).sum()/(h.sum()+1e-8))
            k=int(mask.sum()); flat=h.ravel()
            top=np.zeros(len(flat),dtype=bool)
            top[np.argpartition(flat,-k)[-k:]]=True
            top=top.reshape(mask.shape)
            iou=float(np.logical_and(top,mask).sum()/(np.logical_or(top,mask).sum()+1e-8))
            # Class probability drop after hiding lesion vs equally sized high-background patch.
            # Complement mask selects equal count from the off-lesion background.
            bg=np.zeros_like(mask)
            background_ids=np.flatnonzero(~mask)
            selected=background_ids[np.argsort(flat[background_ids])[-min(k,len(background_ids)):]]
            bg.ravel()[selected]=True
            fill=xx.mean(dim=(2,3),keepdim=True)
            with torch.no_grad():
                pb=torch.softmax(model(xx),dim=1)[0]
                cls=int(pb.argmax().item())
                mask2=mm.expand_as(xx)
                bg2=torch.from_numpy(bg.astype('float32')).to(device)[None,None].expand_as(xx)
                pred_lesion=torch.softmax(model(xx*(1-mask2)+fill*mask2),dim=1)[0,cls]
                pred_bg=torch.softmax(model(xx*(1-bg2)+fill*bg2),dim=1)[0,cls]
            dl=float((pb[cls]-pred_lesion).item());db=float((pb[cls]-pred_bg).item())
            lesion_relevance.append(relevance);localization_iou.append(iou)
            delta_lesion.append(dl);delta_background.append(db)
            if len(examples)<12:
                examples.append({'image':x[i,0].numpy(),'mask':mask.astype('float32'),'heat':h,'class':int(y[i]),'pid':pids[i]})
        if len(lesion_relevance)>=max_samples:break
    if not lesion_relevance: return None,[]
    return {'n_xai':len(lesion_relevance),'R_lesion':float(np.mean(lesion_relevance)),
            'iou':float(np.mean(localization_iou)),'lesion_drop':float(np.mean(delta_lesion)),
            'background_drop':float(np.mean(delta_background))},examples


def inference_ms(model,loader,device,max_batches=10):
    model.eval();times=[]
    with torch.no_grad():
        for j,(x,*_) in enumerate(loader):
            if j>=max_batches:break
            xx=x.to(device)
            if device.type=='cuda':torch.cuda.synchronize()
            start=time.perf_counter();model(xx)
            if device.type=='cuda':torch.cuda.synchronize()
            times.append((time.perf_counter()-start)*1000/len(xx))
    return float(np.median(times)) if times else None
