import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
from pathlib import Path
import json,itertools,warnings
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist,cdist
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler,RobustScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score,balanced_accuracy_score
from sklearn.model_selection import GroupKFold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[3]; OUT=Path(__file__).resolve().parent
MAG=('__mav_uv','__rms_uv','__sd_uv','__variance_uv2','__waveform_length_uv','__total_power')

def transform(df,cols):
    a=df[cols].astype(float).copy()
    for c in cols:
        if c.endswith(MAG): a[c]=np.log(np.maximum(a[c],1e-30))
    assert np.isfinite(a.to_numpy()).all()
    return a.to_numpy()

def model(name):
    if name=='LDA': return make_pipeline(StandardScaler(),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))
    return ExtraTreesClassifier(n_estimators=200,max_features='sqrt',min_samples_leaf=2,class_weight='balanced',random_state=20260909,n_jobs=6)

records=[]; summaries=[]
def cv(df,cols,target,splits,dataset,task,models=('LDA','ExtraTrees')):
    x=transform(df,cols); y=df[target].astype(str).to_numpy()
    for name in models:
        truth=[]; predictions=[]; subs=[]
        for fold,(train,test) in enumerate(splits):
            if not len(train) or not len(test): continue
            assert not set(train).intersection(test)
            if task in ['gesture_cross_subject','shape_cross_subject','shape_cross_session']:
                assert not set(df.iloc[train].subject).intersection(df.iloc[test].subject)
            if task=='identity_unseen_gestures':
                assert not set(df.iloc[train].gesture).intersection(df.iloc[test].gesture)
            clf=model(name); clf.fit(x[train],y[train]); pred=clf.predict(x[test])
            truth.extend(y[test]); predictions.extend(pred); subs.extend(df.iloc[test].subject.astype(str))
            for i,v in zip(test,pred):
                records.append(dict(dataset=dataset,task=task,model=name,fold=fold,row=int(i),subject=str(df.iloc[i].subject),truth=y[i],prediction=v))
        classes=len(np.unique(y)); acc=accuracy_score(truth,predictions); ba=balanced_accuracy_score(truth,predictions)
        summaries.append(dict(dataset=dataset,task=task,model=name,n_features=len(cols),n_predictions=len(truth),n_classes=classes,accuracy=acc,balanced_accuracy=ba,chance=1/classes,adjusted_balanced_accuracy=(ba-1/classes)/(1-1/classes)))
        print(dataset,task,name,round(ba,4),flush=True)
        pd.DataFrame(summaries).to_csv(OUT/'classification_summary.csv',index=False)
        pd.DataFrame(records).to_csv(OUT/'predictions.csv',index=False)

def leaveout(groups):
    groups=np.asarray(groups); return [(np.flatnonzero(groups!=g),np.flatnonzero(groups==g)) for g in np.unique(groups)]

def within(df,kind):
    result=[]
    for s in df.subject.unique():
        mask=df.subject.eq(s).to_numpy(); r=df.repetition.to_numpy()
        if kind=='alternating': a=r%2==1
        else: a=r<=3
        for reverse in [False,True]:
            choose=~a if reverse else a
            result.append((np.flatnonzero(mask&choose),np.flatnonzero(mask&~choose)))
    return result

def geometry(df,cols,label,subject,matched=None):
    x=RobustScaler().fit_transform(transform(df,cols)); total=((x-x.mean(axis=0))**2).sum()
    main={}
    factors=[subject,label]+(['hand','size_mm'] if matched else [])
    for factor in factors:
        ss=0
        for v in df[factor].unique():
            z=x[df[factor].eq(v).to_numpy()]; ss+=len(z)*((z.mean(axis=0)-x.mean(axis=0))**2).sum()
        main[factor]=float(ss/total)
    nuisance=[]; classes=[]
    if matched:
        for _,g in df.groupby(matched):
            idx=g.index.to_numpy()
            for a,b in itertools.combinations(idx,2):
                if df.loc[a,label]==df.loc[b,label] and df.loc[a,subject]!=df.loc[b,subject]: nuisance.append(np.linalg.norm(x[a]-x[b]))
                if df.loc[a,subject]==df.loc[b,subject] and df.loc[a,label]!=df.loc[b,label]: classes.append(np.linalg.norm(x[a]-x[b]))
    else:
        for _,g in df.groupby(label): nuisance.extend(pdist(x[g.index.to_numpy()]))
        for _,g in df.groupby(subject): classes.extend(pdist(x[g.index.to_numpy()]))
    return {'nuisance_distance_median':float(np.median(nuisance)),'class_distance_median':float(np.median(classes)),'distance_ratio':float(np.median(nuisance)/np.median(classes)),'main_effect_variance_fractions':main,'residual_fraction':float(1-sum(main.values()))}

def temporal_geometry(trials,cols):
    # Descriptive scale only; no prediction or test-set fitted transforms.
    x=RobustScaler().fit_transform(transform(trials,cols)); z=pd.DataFrame(x,columns=cols)
    z['subject']=trials.subject.to_numpy(); z['gesture']=trials.gesture.to_numpy(); z['period']=(trials.repetition.to_numpy()>3).astype(int)
    centres=z.groupby(['subject','gesture','period'])[cols].median().reset_index(); per=[]
    for s,g in centres.groupby('subject'):
        shift=[]; gestures=[]
        for _,c in g.groupby('gesture'):
            if len(c)==2: shift.append(np.linalg.norm(c[cols].iloc[0].to_numpy()-c[cols].iloc[1].to_numpy()))
        for _,c in g.groupby('period'): gestures.extend(pdist(c[cols].to_numpy()))
        per.append(dict(subject=s,temporal_shift=float(np.median(shift)),gesture_distance=float(np.median(gestures)),ratio=float(np.median(shift)/np.median(gestures))))
    return per

def main():
    db=pd.read_csv(OUT/'db2_repetition_features.csv')
    cols=[c for c in db if '__' in c and not c.startswith('four_')]; four=[c for c in db if c.startswith('four_')]
    cent=db.groupby(['subject','gesture'],as_index=False)[cols+four].median()
    assert len(cent)==920
    local=pd.read_csv(P/'artifacts/features/features_500ms_50pct_overlap.csv'); local=local[local.grip.eq('SPH')].copy(); feat=[c for c in local if '__' in c]
    loc=local.groupby(['file_id','participant_id','hand','shape','size_mm'],as_index=False)[feat].median().rename(columns={'participant_id':'subject'}).reset_index(drop=True)
    assert len(loc)==534
    loc.to_csv(OUT/'local_file_features.csv',index=False)
    cyc=local.groupby(['file_id','participant_id','cycle_index','hand','shape','size_mm'],as_index=False)[feat].median().rename(columns={'participant_id':'subject','cycle_index':'repetition'}).reset_index(drop=True)
    ses=pd.read_csv(P/'artifacts/analysis/p00_p16_p17_cross_session/file_level_features.csv').rename(columns={'participant_id':'subject'}).reset_index(drop=True)
    assert len(ses)==108
    for label,columns,models in [('DB2 12ch',cols,('LDA','ExtraTrees')),('DB2 first4',four,('LDA',))]:
        cv(cent,columns,'gesture',leaveout(cent.subject),label,'gesture_cross_subject',models)
        split=list(GroupKFold(5).split(cent,groups=cent.gesture))
        cv(cent,columns,'subject',split,label,'identity_unseen_gestures',models)
        cv(db,columns,'gesture',within(db,'alternating'),label,'gesture_within_subject_alternating',models)
        cv(db,columns,'gesture',within(db,'early_late'),label,'gesture_within_subject_early_late',models)
    cv(loc,feat,'shape',leaveout(loc.subject),'Ours 15 people','shape_cross_subject')
    cv(cyc,feat,'shape',within(cyc,'alternating'),'Ours 15 people','shape_within_person_same_files')
    cv(ses,feat,'shape',leaveout(ses.subject),'Ours 3 sessions','shape_cross_session')
    condition=ses.hand.astype(str)+'_'+ses['shape']+'_'+ses.size_mm.astype(str)
    cv(ses,feat,'subject',leaveout(condition),'Ours 3 sessions','session_unseen_conditions')
    # Session/identity information limited to frequency-domain features as sensitivity.
    spectral=lambda names:[c for c in names if 'bandpower_' in c or c.endswith(('__mean_frequency_hz','__median_frequency_hz','__spectral_entropy'))]
    cv(cent,spectral(cols),'subject',list(GroupKFold(5).split(cent,groups=cent.gesture)),'DB2 spectrum','identity_unseen_gestures',('LDA',))
    cv(cent,spectral(cols),'gesture',leaveout(cent.subject),'DB2 spectrum','gesture_cross_subject',('LDA',))
    cv(ses,spectral(feat),'subject',leaveout(condition),'Ours spectrum','session_unseen_conditions',('LDA',))
    cv(ses,spectral(feat),'shape',leaveout(ses.subject),'Ours spectrum','shape_cross_session',('LDA',))
    geom={'db2_12ch':geometry(cent,cols,'gesture','subject'),'db2_first4':geometry(cent,four,'gesture','subject'),'ours_sessions':geometry(ses,feat,'shape','subject',['hand','size_mm'])}
    temp=temporal_geometry(db,cols); pd.DataFrame(temp).to_csv(OUT/'db2_temporal_distances.csv',index=False)
    geom['db2_early_late_ratio_median']=float(np.median([r['ratio'] for r in temp]))
    (OUT/'geometry.json').write_text(json.dumps(geom,indent=2),encoding='utf8')
    # Per-held-subject rates expose heterogeneity; predictions, not overlapping windows, are the units.
    pred=pd.DataFrame(records); pred['correct']=pred.truth.eq(pred.prediction)
    pred.groupby(['dataset','task','model','subject']).correct.agg(['mean','count']).to_csv(OUT/'subject_accuracy.csv')
    df=pd.DataFrame(summaries)
    chosen=[('DB2 12ch','gesture_within_subject_alternating'),('DB2 12ch','gesture_within_subject_early_late'),('DB2 12ch','gesture_cross_subject'),('DB2 12ch','identity_unseen_gestures'),('Ours 3 sessions','shape_cross_session'),('Ours 3 sessions','session_unseen_conditions')]
    labels=['DB2 gesture\nwithin person','DB2 gesture\nearly / late','DB2 gesture\ncross person','DB2 identity\nunseen gestures','Ours shape\ncross session','Ours session\nunseen conditions']
    fig,ax=plt.subplots(figsize=(12,5),layout='constrained'); xx=np.arange(len(chosen))
    for offset,name in [(-.19,'LDA'),(.19,'ExtraTrees')]:
        vals=[df[(df.dataset==d)&(df.task==t)&(df.model==name)].balanced_accuracy.iloc[0] for d,t in chosen]
        bars=ax.bar(xx+offset,np.array(vals)*100,.36,label=name)
        ax.bar_label(bars,fmt='%.1f',fontsize=9)
    for i,(d,t) in enumerate(chosen):
        chance=df[(df.dataset==d)&(df.task==t)].chance.iloc[0]*100; ax.plot([i-.38,i+.38],[chance,chance],color='black',linestyle='--')
    ax.set_xticks(xx,labels,fontsize=9); ax.set_ylim(0,110); ax.set_ylabel('Balanced accuracy (%)'); ax.set_title('Fixed diagnostic classifiers; dashed lines = chance\nDB2 identity is not a repeated-session experiment'); ax.legend()
    fig.savefig(OUT/'classification.png',dpi=180); plt.close(fig)
    print('DIAGNOSTICS COMPLETE',flush=True)
if __name__=='__main__': main()

