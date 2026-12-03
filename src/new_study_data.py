"""Medical-orientation-conscious transforms; image/mask transforms are synchronized."""
from __future__ import annotations
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class ChengStudyDataset(Dataset):
    def __init__(self,arrays,indices,augment=False,augmentation='mri',seed=42):
        self.arrays=arrays;self.indices=np.asarray(indices,dtype=int)
        self.augment=augment;self.augmentation=augmentation
        if augmentation not in ('mri','none','legacy'):
            raise ValueError('augmentation must be mri, none or legacy')
        self.mean=torch.tensor([.485,.456,.406]).view(3,1,1)
        self.std=torch.tensor([.229,.224,.225]).view(3,1,1)
        self.legacy=None
        if augmentation=='legacy':
            from .data import MRIDataset
            self.legacy=MRIDataset(arrays,self.indices,augment=augment)

    def __len__(self):return len(self.indices)
    def __getitem__(self,k):
        if self.legacy is not None:
            return self.legacy[k]
        index=int(self.indices[k]);im=self.arrays['images'][index].copy()
        mask=self.arrays['masks'][index].copy()
        if self.augment and self.augmentation=='mri':
            # Small in-plane rotation; no 90-degree rotations or vertical flips.
            # For mixed axial/coronal/sagittal scans this is a conservative default.
            if np.random.rand()<.7:
                angle=float(np.random.uniform(-8,8))
                im=np.asarray(Image.fromarray(im).rotate(angle,Image.Resampling.BILINEAR,fillcolor=0))
                mask=np.asarray(Image.fromarray(mask).rotate(angle,Image.Resampling.NEAREST,fillcolor=0))
            if np.random.rand()<.5:
                factor=float(np.random.uniform(.90,1.10))
                im=np.clip(im.astype(np.float32)*factor,0,255).astype(np.uint8)
        x=torch.tensor(im,dtype=torch.float32).unsqueeze(0).repeat(3,1,1)/255
        x=(x-self.mean)/self.std
        y=int(self.arrays['labels'][index])
        m=torch.tensor((mask>0).astype(np.float32)).unsqueeze(0)
        return x,m,y,str(self.arrays['pids'][index]),index
