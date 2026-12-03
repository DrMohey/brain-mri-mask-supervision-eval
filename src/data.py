"""Read Jun Cheng's original .mat files and build a reproducible uint8 cache.
Labels: 1=meningioma, 2=glioma, 3=pituitary -> zero-based 0,1,2.
Patient identifiers are used only to form disjoint partitions.
"""
import json
from pathlib import Path
import h5py
import numpy as np
from PIL import Image
from scipy.io import loadmat
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch.utils.data import Dataset

NAMES = ['Meningioma', 'Glioma', 'Pituitary']


def _read_h5(path):
    with h5py.File(path, 'r') as f:
        d=f['cjdata']
        label=int(np.asarray(d['label']).reshape(-1)[0])
        img=np.asarray(d['image']).T
        mask=np.asarray(d['tumorMask']).T
        raw=np.asarray(d['PID'])
        pid=''.join(chr(int(c)) for c in raw.flatten() if int(c)>0).strip()
    return img, mask, label, pid


def _read_old_mat(path):
    mat=loadmat(path, squeeze_me=True, struct_as_record=False)['cjdata']
    return np.asarray(mat.image), np.asarray(mat.tumorMask), int(np.asarray(mat.label).item()), str(mat.PID).strip()


def read_one(path):
    try:
        return _read_h5(path)
    except OSError:
        return _read_old_mat(path)


def build_cache(data_dir, out_file, size=224):
    files=sorted(p for p in Path(data_dir).rglob('*.mat') if p.name.lower() != 'cvind.mat')
    if not files:
        raise FileNotFoundError('No MRI .mat files found. Extract all four Figshare ZIP files first.')
    images=[]; masks=[]; labels=[]; pids=[]; names=[]
    for j,path in enumerate(files):
        img, mask, label, pid=read_one(path)
        if img.ndim!=2 or img.shape != mask.shape or label not in [1,2,3] or not pid:
            raise ValueError(f'Invalid image/mask/label/PID in {path}: {img.shape} / {mask.shape} / {label} / {pid}')
        img=img.astype(np.float32)
        lo, hi=np.percentile(img,[0.5,99.5]); img=np.clip((img-lo)/max(hi-lo,1.e-5),0,1)
        im=Image.fromarray((img*255).astype(np.uint8)).resize((size,size),Image.Resampling.BILINEAR)
        mk=Image.fromarray((mask>0).astype(np.uint8)*255).resize((size,size),Image.Resampling.NEAREST)
        im=np.asarray(im,dtype=np.uint8);mk=(np.asarray(mk)>0).astype(np.uint8)
        if not mk.any(): raise ValueError(f'Empty tumor mask in {path}')
        images.append(im); masks.append(mk); labels.append(label-1); pids.append(pid); names.append(str(path))
        if (j+1)%250==0: print('Prepared',j+1,'/',len(files),flush=True)
    unique=len(set(pids))
    print('Slices:',len(files),'Patients:',unique,'Classes:',np.bincount(labels,minlength=3).tolist())
    if len(files)!=3064 or unique!=233:
        print('WARNING: incomplete or nonstandard dataset. Publication runs should have 3,064 slices / 233 patients.')
    out=Path(out_file);out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,images=np.stack(images),masks=np.stack(masks),labels=np.array(labels,dtype=np.int64),pids=np.array(pids),sources=np.array(names),kind=np.array('original'))
    print('Saved:',out)


def read_cache(path):
    with np.load(path,allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    needed=['images','masks','labels','pids']
    if not all(k in data for k in needed): raise ValueError('Incomplete npz cache')
    n=len(data['images'])
    assert len(data['masks'])==len(data['labels'])==len(data['pids'])==n
    return data


def group_splits(labels,pids,fold=0,n_folds=5,seed=42):
    labels=np.asarray(labels); pids=np.asarray(pids).astype(str)
    if len(set(pids))<n_folds: raise ValueError('Not enough distinct patients for folds')
    # Group-aware stratification. A patient belongs to exactly one outer test fold.
    sg=StratifiedGroupKFold(n_splits=n_folds,shuffle=True,random_state=seed)
    splits=list(sg.split(np.zeros(len(labels)),labels,groups=pids))
    tr_val,te=splits[fold]
    inner=StratifiedGroupKFold(n_splits=min(4,len(set(pids[tr_val]))),shuffle=True,random_state=seed+11)
    train_rel,val_rel=next(inner.split(np.zeros(len(tr_val)),labels[tr_val],groups=pids[tr_val]))
    tr,va=tr_val[train_rel],tr_val[val_rel]
    p_sets=[set(pids[ix]) for ix in (tr,va,te)]
    assert not(p_sets[0]&p_sets[1] or p_sets[0]&p_sets[2] or p_sets[1]&p_sets[2]), 'PATIENT LEAKAGE!'
    for nm,ix in [('train',tr),('val',va),('test',te)]:
        if len(set(labels[ix]))!=3: raise ValueError(f'All three classes required for {nm} fold {fold}. Try a different seed.')
    return tr,va,te


class MRIDataset(Dataset):
    def __init__(self,arrays,indices,augment=False):
        self.images=arrays['images'];self.masks=arrays['masks']
        self.labels=arrays['labels'];self.pids=arrays['pids'];self.indices=np.array(indices)
        self.augment=augment
        self.mean=torch.tensor([0.485,0.456,0.406]).view(3,1,1)
        self.std=torch.tensor([0.229,0.224,0.225]).view(3,1,1)
    def __len__(self):return len(self.indices)
    def __getitem__(self,index):
        row=int(self.indices[index]); a=self.images[row].copy(); b=self.masks[row].copy()
        if self.augment:
            # Identical orientation transforms for image and mask. No patient-dependent data mixing.
            if np.random.rand()<.5:a=np.flip(a,axis=1).copy();b=np.flip(b,axis=1).copy()
            if np.random.rand()<.25:a=np.flip(a,axis=0).copy();b=np.flip(b,axis=0).copy()
            if np.random.rand()<.35:
                k=np.random.randint(0,4);a=np.rot90(a,k).copy();b=np.rot90(b,k).copy()
            if np.random.rand()<.4:a=np.clip(a.astype('float32')*np.random.uniform(.92,1.08),0,255).astype('uint8')
        x=torch.from_numpy(a.astype('float32')/255).unsqueeze(0).repeat(3,1,1)
        x=(x-self.mean)/self.std
        m=torch.from_numpy(b.astype('float32')).unsqueeze(0)
        return x,m,int(self.labels[row]),str(self.pids[row]),row
