from __future__ import annotations

import csv, json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .cnn_data import choose_validation_participants, load_shape_window_index, participant_loso


META={"window_id","window_config","segment_id","file_id","relative_path","participant_id","hand","gender","shape","size_mm","grip","condition_key","cycle_index","segmentation_status","segmentation_flags","window_start_sample","window_end_sample","window_start_s","window_end_s"}
LABELS=("cuboid","cylinder","sphere")


def load_data(path:Path):
    x=[]; y=[]; participants=[]; files=[]; segments=[]; metadata=[]
    with path.open(encoding="utf-8-sig",newline="") as h:
        reader=csv.DictReader(h); names=[n for n in reader.fieldnames or [] if n not in META]
        for r in reader:
            if r["grip"]!="SPH": continue
            x.append([float(r[n]) for n in names]); y.append(LABELS.index(r["shape"])); participants.append(r["participant_id"]); files.append(r["file_id"]); segments.append(r["segment_id"]); metadata.append(r)
    return np.asarray(x,np.float32),np.asarray(y),np.asarray(participants,object),np.asarray(files,object),np.asarray(segments,object),metadata


def probabilities(model,x):
    if hasattr(model,"predict_proba"): return model.predict_proba(x)
    return softmax(model.decision_function(x),axis=1)


def aggregate(ids,y,prob):
    groups=defaultdict(list)
    for i,g in enumerate(ids): groups[str(g)].append(i)
    truth=[]; pred=[]; rows=[]
    for g,pos in groups.items():
        labels=set(int(y[i]) for i in pos)
        if len(labels)!=1: raise ValueError(f"conflicting labels {g}")
        p=prob[pos].mean(0); t=labels.pop(); q=int(p.argmax()); truth.append(t); pred.append(q); rows.append((g,t,q,p))
    return np.asarray(truth),np.asarray(pred),rows


def metrics(y,p):
    return {"macro_f1":float(f1_score(y,p,average="macro",zero_division=0)),"balanced_accuracy":float(balanced_accuracy_score(y,p)),"recall":recall_score(y,p,labels=[0,1,2],average=None,zero_division=0).tolist(),"confusion":confusion_matrix(y,p,labels=[0,1,2]).tolist()}


def build(name,param,seed):
    if name=="lda": clf=LinearDiscriminantAnalysis(solver="lsqr",shrinkage="auto")
    elif name=="logistic_regression": clf=LogisticRegression(C=param,class_weight="balanced",max_iter=3000,random_state=seed)
    elif name=="linear_svm": clf=LinearSVC(C=param,class_weight="balanced",dual="auto",max_iter=10000,random_state=seed)
    elif name=="extra_trees": clf=ExtraTreesClassifier(n_estimators=300,max_features="sqrt",min_samples_leaf=param,class_weight="balanced_subsample",n_jobs=-1,random_state=seed)
    elif name=="hist_gradient_boosting": clf=HistGradientBoostingClassifier(max_leaf_nodes=param,learning_rate=.08,max_iter=200,class_weight="balanced",random_state=seed)
    else: raise ValueError(name)
    return make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),clf)


def main():
    seed=20260829; x,y,participants,files,segments,meta=load_data(Path("artifacts/features/features_500ms_50pct_overlap.csv"))
    # Lightweight records only to reuse the already-tested participant validation splitter.
    from .cnn_data import WindowRecord
    records=[WindowRecord(str(i),segments[i],files[i],"",participants[i],meta[i]["hand"],meta[i]["shape"],int(meta[i]["size_mm"]),"SPH",int(meta[i]["cycle_index"]),0,1) for i in range(len(y))]
    grids={"lda":[0],"logistic_regression":[.1,1.,10.],"linear_svm":[.1,1.],"extra_trees":[1,2,5],"hist_gradient_boosting":[15,31,63]}
    out=Path("artifacts/modeling/shape_classic_baselines"); out.mkdir(parents=True,exist_ok=True)
    fold_rows=[]; prediction_rows=[]
    for fold,(test_participant,outer_train,test) in enumerate(participant_loso(records),1):
        fit,val,val_participants=choose_validation_participants(records,outer_train,3,seed+fold)
        for name,candidates in grids.items():
            scored=[]
            for candidate in candidates:
                model=build(name,candidate,seed); model.fit(x[fit],y[fit]); vt,vp,_=aggregate(files[val],y[val],probabilities(model,x[val])); scored.append((metrics(vt,vp)["macro_f1"],candidate))
            _,best=max(scored,key=lambda z:(z[0],-float(z[1]) if z[1] else 0))
            model=build(name,best,seed); model.fit(x[outer_train],y[outer_train]); prob=probabilities(model,x[test]); truth,pred,rows=aggregate(files[test],y[test],prob); m=metrics(truth,pred)
            fold_rows.append({"participant":test_participant,"model":name,"selected_parameter":best,"macro_f1":m["macro_f1"],"balanced_accuracy":m["balanced_accuracy"],"recall":json.dumps(m["recall"]),"confusion":json.dumps(m["confusion"]),"validation_participants":",".join(val_participants)})
            for group,t,q,p in rows: prediction_rows.append({"participant":test_participant,"model":name,"file_id":group,"y_true":t,"y_pred":q,"probabilities":json.dumps(p.tolist(),separators=(",",":"))})
            print(f"{fold}/15 {test_participant} {name}: macro={m['macro_f1']:.4f} bacc={m['balanced_accuracy']:.4f}")
    for filename,rows in (("fold_metrics.csv",fold_rows),("file_predictions.csv",prediction_rows)):
        with (out/filename).open("w",encoding="utf-8-sig",newline="") as h: w=csv.DictWriter(h,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary={}
    for name in grids:
        selected=[r for r in fold_rows if r["model"]==name]; predictions=[r for r in prediction_rows if r["model"]==name]; truth=np.asarray([int(r["y_true"]) for r in predictions]); pred=np.asarray([int(r["y_pred"]) for r in predictions]); pooled=metrics(truth,pred)
        summary[name]={"participant_mean_macro_f1":float(np.mean([r["macro_f1"] for r in selected])),"participant_mean_balanced_accuracy":float(np.mean([r["balanced_accuracy"] for r in selected])),"pooled":pooled}
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8"); print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
