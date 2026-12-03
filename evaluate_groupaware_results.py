"""Report raw-PID and conservative-group out-of-fold metrics for a GROUP-AWARE run.

Group units are NOT medically verified patients. McNemar/bootstrap at group level
are sensitivity analyses with uncertain identity semantics, not clinical proof.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

METHODS = ('global_only','lesion_only','adaptive_fusion')
CLASSES = ('meningioma','glioma','pituitary')
PROB_COLS = ('p_meningioma','p_glioma','p_pituitary')


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def scores(y, p):
    y=np.asarray(y,dtype=int)
    p=np.asarray(p,dtype=float)
    yh=np.argmax(p,axis=1)
    result={
        'n':int(len(y)), 'correct':int(np.sum(y==yh)),
        'accuracy':float(accuracy_score(y,yh)),
        'macro_f1':float(f1_score(y,yh,labels=[0,1,2],average='macro',zero_division=0)),
        'confusion':confusion_matrix(y,yh,labels=[0,1,2]).tolist(),
        'class_recall':{name:float(np.mean(yh[y==i]==i)) for i,name in enumerate(CLASSES)}
    }
    result['macro_auc_ovr']=float(roc_auc_score(y,p,multi_class='ovr',average='macro',labels=[0,1,2]))
    return result


def load_oof(resultdir, pid_to_group):
    by_model, rows=[],[]
    for method in METHODS:
        tables=[]
        slice_rows=[]
        for fold in range(5):
            directory=resultdir/method/f'fold{fold}'
            metrics_file=directory/'metrics.json'
            if not metrics_file.exists():
                raise FileNotFoundError(metrics_file)
            metrics=json.loads(metrics_file.read_text(encoding='utf-8'))
            if metrics['method']!=method or metrics['fold']!=fold:
                raise ValueError(f'Wrong method/fold for {metrics_file}')
            patient_csv=directory/'patient_predictions.csv'
            slice_csv=directory/'slice_predictions.csv'
            if not patient_csv.exists() or not slice_csv.exists():
                raise FileNotFoundError(f'Missing predictions: {patient_csv} or {slice_csv}')
            patient=pd.read_csv(patient_csv,dtype={'pid':str})
            slice_df=pd.read_csv(slice_csv,dtype={'pid':str})
            for df in (patient,slice_df):
                if not set(('pid','true',*PROB_COLS)).issubset(df):
                    raise ValueError('Missing required prediction columns')
                df['pid']=df['pid'].str.strip().str.upper()
                if df[list(PROB_COLS)].isnull().any().any():
                    raise ValueError('Invalid probabilities (NaN)')
            if patient['pid'].duplicated().any():
                raise ValueError(f'Duplicate patient predictions within {directory}')
            if len(patient)!=metrics['patient']['n'] or len(slice_df)!=metrics['slice']['n']:
                raise ValueError(f'Prediction count differs from metrics in {directory}')
            p=patient[list(PROB_COLS)].to_numpy(float)
            raw=scores(patient['true'].values,p)
            for key in ('accuracy','macro_f1','macro_auc_ovr'):
                if not np.isclose(raw[key],metrics['patient'][key],atol=1e-7):
                    raise ValueError(f'{method}/fold{fold}: recalculated patient {key} differs from published metrics')
            patient['fold']=fold
            patient['method']=method
            patient['group_id']=patient['pid'].map(pid_to_group)
            if patient['group_id'].isna().any():
                raise ValueError(f'Unmapped PID in {directory}')
            tables.append(patient)
            slice_rows.append(slice_df.assign(method=method,fold=fold))
            rows.append({'method':method,'fold':fold,'patient_macro_f1':raw['macro_f1'],
                         'patient_accuracy':raw['accuracy'],
                         'slice_dice':metrics['segmentation']['mean_slice_dice'],
                         'slice_iou':metrics['segmentation']['mean_slice_iou'],
                         'patient_correct':raw['correct'],'patient_count':raw['n']})
        full=pd.concat(tables,ignore_index=True)
        if full['pid'].duplicated().any() or set(full.pid)!=set(pid_to_group):
            raise ValueError(f'{method}: outer-fold PID coverage is incomplete/repeated')
        full_slices=pd.concat(slice_rows,ignore_index=True)
        if 'row' not in full_slices or full_slices.row.duplicated().any() or len(full_slices)!=3064:
            raise ValueError(f'{method}: outer test slice coverage incomplete/repeated')
        for gid, unit in full.groupby('group_id'):
            if unit.fold.nunique()!=1 or unit.true.nunique()!=1:
                raise ValueError(f'{method}: group {gid} crosses test folds or class labels')
        by_model.append(full)
    # All three models must evaluate identical 233 raw IDs with identical reference labels.
    canonical=by_model[0].set_index('pid')['true'].sort_index()
    for df in by_model[1:]:
        if not canonical.equals(df.set_index('pid')['true'].sort_index()):
            raise ValueError('Patient ground truth differs across models')
    if len(set(by_model[0].group_id)) != 209:
        raise ValueError('Not 209 conservative groups in test predictions')
    return by_model, pd.DataFrame(rows)


def grouped_probability_table(frame):
    rows=[]
    for gid,g in frame.groupby('group_id',sort=True):
        r={'group_id':gid,'true':int(g['true'].iloc[0]),'fold':int(g['fold'].iloc[0]),
           'n_raw_pids':int(len(g)), 'raw_pids':';'.join(sorted(g.pid.tolist()))}
        for col in PROB_COLS:
            r[col]=float(g[col].mean())   # equal weight to each raw PID (not slice count)
        rows.append(r)
    return pd.DataFrame(rows).sort_values('group_id').reset_index(drop=True)


def paired(a,b,units,seed,bootstrap):
    a=a.sort_values(units).reset_index(drop=True)
    b=b.sort_values(units).reset_index(drop=True)
    if not a[units].equals(b[units]) or not a.true.equals(b.true):
        raise ValueError('Cannot pair nonmatching grouping units or ground-truth labels')
    ya=a.true.to_numpy(int)
    pa=a[list(PROB_COLS)].to_numpy(float)
    pb=b[list(PROB_COLS)].to_numpy(float)
    pred_a=pa.argmax(axis=1)
    pred_b=pb.argmax(axis=1)
    correct_a=(pred_a==ya)
    correct_b=(pred_b==ya)
    ab=int(np.sum(correct_a & ~correct_b))
    ba=int(np.sum(~correct_a & correct_b))
    mc=float(binomtest(min(ab,ba),n=ab+ba,p=.5).pvalue) if ab+ba else 1.
    rng=np.random.default_rng(seed)
    diffs=[]
    for _ in range(bootstrap):
        ix=rng.integers(0,len(ya),size=len(ya))
        y=ya[ix]
        diffs.append(float(f1_score(y,pred_a[ix],labels=[0,1,2],average='macro',zero_division=0)-
                           f1_score(y,pred_b[ix],labels=[0,1,2],average='macro',zero_division=0)))
    low,high=map(float,np.quantile(diffs,[.025,.975])) if diffs else (None,None)
    delta=float(f1_score(ya,pred_a,labels=[0,1,2],average='macro',zero_division=0)-
                f1_score(ya,pred_b,labels=[0,1,2],average='macro',zero_division=0))
    return {'a':str(a.method.iloc[0]),'b':str(b.method.iloc[0]),'unit_type':units,'n':len(ya),
            'macro_f1_difference_a_minus_b':delta,'macro_f1_bootstrap_95_low':low,
            'macro_f1_bootstrap_95_high':high,
            'mcnemar_exact_p':mc,'a_correct_b_wrong':ab,'a_wrong_b_correct':ba,
            'paired_discordant':ab+ba,'n_bootstrap':bootstrap}


def analyse(output, resultdir, pid_to_group, n_bootstrap=3000, seed=9043):
    out=Path(output)
    all_patient, folds =load_oof(Path(resultdir),pid_to_group)
    folds.to_csv(out/'GROUPAWARE_FOLD_METRICS.csv',index=False)
    fold_summary=[]
    for method, sub in folds.groupby('method'):
        x={'method':method}
        for col in ('patient_macro_f1','patient_accuracy','slice_dice','slice_iou'):
            x[col+'_mean']=float(sub[col].mean())
            x[col+'_sd']=float(sub[col].std(ddof=1))
        fold_summary.append(x)
    pd.DataFrame(fold_summary).to_csv(out/'GROUPAWARE_FIVEFOLD_DESCRIPTIVE.csv',index=False)
    group_tables={}
    raw_tables={}
    metrics=[]
    for df in all_patient:
        method=df.method.iloc[0]
        group_df=grouped_probability_table(df)
        group_df['method']=method
        raw_tables[method]=df
        group_tables[method]=group_df
        metrics.append({'method':method,'unit_type':'raw_pid','units':233,**scores(df.true,df[list(PROB_COLS)].to_numpy())})
        metrics.append({'method':method,'unit_type':'conservative_group','units':209,
                        **scores(group_df.true,group_df[list(PROB_COLS)].to_numpy())})
    pd.concat(list(group_tables.values()),ignore_index=True).to_csv(out/'GROUPAWARE_GROUP_OOF_PREDICTIONS.csv',index=False)
    pd.concat(list(raw_tables.values()),ignore_index=True).to_csv(out/'GROUPAWARE_RAWPID_OOF_PREDICTIONS.csv',index=False)
    write_json(out/'GROUPAWARE_OOF_METRICS.json',metrics)
    pd.DataFrame([{k:v for k,v in m.items() if k not in ('confusion','class_recall')} for m in metrics]).to_csv(
        out/'GROUPAWARE_OOF_METRICS.csv',index=False)
    paired_rows=[]
    pairs=(('adaptive_fusion','global_only'),('lesion_only','global_only'),('adaptive_fusion','lesion_only'))
    for a,b in pairs:
        paired_rows.append(paired(group_tables[a],group_tables[b],'group_id',seed,n_bootstrap))
        paired_rows.append(paired(raw_tables[a],raw_tables[b],'pid',seed+1,n_bootstrap))
    pd.DataFrame(paired_rows).to_csv(out/'GROUPAWARE_PAIRED_TESTS.csv',index=False)
    output_summary={'status':'COMPLETED_15_RUNS','methods':list(METHODS),
        'n_raw_pids':233,'n_conservative_groups':209,'n_slices':3064,
        'group_probability_aggregation':'mean across raw PID-level probabilities in each conservative group',
        'identity_status':'unverified; group units are NOT known unique physical patients',
        'comparison_caution':'Do not claim causal benefit or direct matched cohort vs official CV: split/training composition changed',
        'paired_bootstrap_units':'sample group IDs with replacement, separately report raw PID exploratory results',
        'method_results':metrics}
    write_json(out/'GROUPAWARE_FINAL_AUDIT.json',output_summary)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,4.3))
        for method in METHODS:
            d=folds[folds.method==method].sort_values('fold')
            ax.plot(d.fold+1,d.patient_macro_f1*100,marker='o',label=method)
        ax.set(xlabel='New conservative group-aware test fold (1–5)',ylabel='Original-PID patient Macro-F1 (%)',
               title='Conservative group-aware CV (not original Cheng folds)')
        ax.legend(fontsize=8);ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(out/'GROUPAWARE_FOLD_MACRO_F1.png',dpi=180);plt.close(fig)
    except ImportError:
        pass
    print('GROUP-AWARE RESULTS:',out/'GROUPAWARE_OOF_METRICS.csv',flush=True)
    for m in metrics:
        print(m['method'],m['unit_type'],f"Macro-F1={m['macro_f1']*100:.2f}%", f"accuracy={m['accuracy']*100:.2f}%",flush=True)

