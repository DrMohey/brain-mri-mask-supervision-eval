"""All manuscript-quality figures under results/real must derive from model predictions."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay,roc_curve,auc
from .data import NAMES


def save_curves(history,dest):
    fig,ax=plt.subplots(figsize=(6.4,3.2))
    t=np.arange(1,len(history)+1)
    ax.plot(t,[r['train_loss'] for r in history],label='Train objective',marker='o',markersize=3)
    ax.plot(t,[r['val_loss'] for r in history],label='Validation CE',marker='s',markersize=3)
    ax.set(xlabel='Epoch',ylabel='Loss',title='Training and validation curves')
    ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(dest,dpi=190);plt.close(fig)


def save_confusion(y,p,dest):
    from sklearn.metrics import confusion_matrix
    cm=confusion_matrix(y,p.argmax(1),labels=[0,1,2])
    fig,ax=plt.subplots(figsize=(5.6,4.8))
    ConfusionMatrixDisplay(cm,display_labels=NAMES).plot(ax=ax,cmap='Blues',colorbar=False,values_format='d')
    ax.tick_params(axis='x',labelrotation=20);ax.set_title('Held-out patient confusion matrix')
    fig.tight_layout();fig.savefig(dest,dpi=190);plt.close(fig)


def save_roc(y,p,dest):
    fig,ax=plt.subplots(figsize=(5.6,4.4))
    for i,name in enumerate(NAMES):
        yt=(y==i).astype(int)
        if len(set(yt))<2:continue
        fpr,tpr,_=roc_curve(yt,p[:,i]);ax.plot(fpr,tpr,label=f'{name} (AUC={auc(fpr,tpr):.3f})')
    ax.plot([0,1],[0,1],'k--',lw=1)
    ax.set(xlabel='False positive rate',ylabel='True positive rate',title='Patient-level ROC (held-out)')
    ax.legend(loc='lower right',fontsize=8);ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(dest,dpi=190);plt.close(fig)


def save_heatmaps(examples,dest,max_cols=4):
    if not examples:return
    n=min(len(examples),max_cols)
    fig,axs=plt.subplots(3,n,figsize=(3*n,8),squeeze=False)
    for i,ex in enumerate(examples[:n]):
        img=ex['image'];img=(img-img.min())/(img.max()-img.min()+1e-8)
        axs[0,i].imshow(img,cmap='gray');axs[0,i].set_title(NAMES[ex['class']],fontsize=10)
        axs[1,i].imshow(img,cmap='gray');axs[1,i].contour(ex['mask'],colors='lime',linewidths=1.4);axs[1,i].set_title('Annotated mask')
        axs[2,i].imshow(img,cmap='gray');axs[2,i].imshow(ex['heat'],cmap='jet',alpha=.42,vmin=0,vmax=1);axs[2,i].set_title('Gradient attribution')
    for ax in axs.flat:ax.axis('off')
    fig.suptitle('Real held-out MRI examples; visual overlays are not clinical validation',fontsize=11)
    fig.tight_layout();fig.savefig(dest,dpi=170);plt.close(fig)


def save_method_comparison(rows,dest):
    # Real results only. Caller must verify all rows are real experiment results.
    if not rows:return
    names=[x['method'] for x in rows];vals=[x['patient']['macro_f1'] for x in rows]
    fig,ax=plt.subplots(figsize=(max(6,len(names)*1.5),3.7))
    bars=ax.bar(names,vals)
    for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,b.get_height()+.005,f'{v:.3f}',ha='center',fontsize=9)
    ax.set_ylim(0,1.06);ax.set_ylabel('Patient-level macro-F1');ax.set_title('Same patient-disjoint test fold')
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(dest,dpi=190);plt.close(fig)
