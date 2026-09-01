from __future__ import annotations

import csv,json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,recall_score,confusion_matrix


def load(path:Path,model:str|None=None):
    rows=list(csv.DictReader(path.open(encoding="utf-8-sig"))); output={}
    for r in rows:
        if model and r.get("model")!=model: continue
        key=r.get("file_id") or r.get("group_id"); output[key]=(int(r["y_true"]),np.asarray(json.loads(r["probabilities"]),dtype=float),r["participant"])
    return output


def score(sources):
    keys=set(sources[0])
    for source in sources[1:]: keys &= set(source)
    truth=[];pred=[];participants=[];rows=[]
    for key in sorted(keys):
        labels={s[key][0] for s in sources}
        if len(labels)!=1: raise ValueError(key)
        probability=np.mean([s[key][1] for s in sources],axis=0); t=labels.pop(); q=int(probability.argmax()); participant=sources[0][key][2]
        truth.append(t);pred.append(q);participants.append(participant);rows.append({"participant":participant,"file_id":key,"y_true":t,"y_pred":q,"probabilities":json.dumps(probability.tolist(),separators=(",",":"))})
    y=np.asarray(truth);p=np.asarray(pred)
    participant_metrics=[]
    participant_array=np.asarray(participants)
    for participant in sorted(set(participants)):
        selected=participant_array==participant
        participant_metrics.append((f1_score(y[selected],p[selected],average="macro",zero_division=0),balanced_accuracy_score(y[selected],p[selected])))
    return {"file_count":len(y),"accuracy":float(accuracy_score(y,p)),"macro_f1":float(f1_score(y,p,average="macro",zero_division=0)),"balanced_accuracy":float(balanced_accuracy_score(y,p)),"participant_mean_macro_f1":float(np.mean([m[0] for m in participant_metrics])),"participant_mean_balanced_accuracy":float(np.mean([m[1] for m in participant_metrics])),"class_recall":recall_score(y,p,labels=[0,1,2],average=None,zero_division=0).tolist(),"confusion_matrix":confusion_matrix(y,p,labels=[0,1,2]).tolist()},rows


def main():
    cnn500=load(Path("artifacts/modeling/shape_cnn_size_specific_heads_loso/file_predictions.csv"))
    classic=load(Path("artifacts/modeling/shape_classic_baselines/file_predictions.csv"),"extra_trees")
    cnn250=load(Path("artifacts/modeling/shape_cnn_window_250ms_loso/size_specific_heads/file_predictions.csv"))
    cnn1000=load(Path("artifacts/modeling/shape_cnn_window_1000ms_loso/size_specific_heads/file_predictions.csv"))
    mixup=load(Path("artifacts/modeling/shape_cnn_mixup_loso/file_predictions.csv"))
    configurations={"cnn500_extra_trees_equal":[cnn500,classic],"cnn250_500_1000_extra_trees_equal":[cnn250,cnn500,cnn1000,classic],"cnn500_mixup_equal":[cnn500,mixup],"cnn500_mixup_extra_trees_equal":[cnn500,mixup,classic]}
    out=Path("artifacts/modeling/shape_ensembles");out.mkdir(parents=True,exist_ok=True); summary={}
    for name,sources in configurations.items():
        metrics,rows=score(sources);summary[name]=metrics
        with (out/f"{name}_predictions.csv").open("w",encoding="utf-8-sig",newline="") as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8");print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
