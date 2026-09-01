from __future__ import annotations

import csv, json, random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .batch_qc import load_config as load_preprocessing_config
from .cnn_data import choose_validation_participants, fit_channel_normalization, apply_channel_normalization, load_shape_window_index, materialize_windows, participant_loso
from .cnn_models import SmallCNNEncoder

LABELS=("cuboid","cylinder","sphere"); SIZE_INDEX={s:i for i,s in enumerate((30,40,50,60,70,80))}


class FileBagDataset(Dataset):
    def __init__(self,x,records,indices):
        grouped=defaultdict(list)
        for i in indices: grouped[records[int(i)].file_id].append(int(i))
        self.x=x; self.records=records; self.groups=list(grouped.values())
    def __len__(self): return len(self.groups)
    def __getitem__(self,index):
        ids=self.groups[index]; r=self.records[ids[0]]
        return torch.from_numpy(self.x[ids]),torch.tensor(SIZE_INDEX[r.size_mm]),torch.tensor(LABELS.index(r.shape)),r.file_id


def collate(batch):
    maximum=max(item[0].shape[0] for item in batch); channels=batch[0][0].shape[1:]
    x=torch.zeros(len(batch),maximum,*channels); mask=torch.zeros(len(batch),maximum,dtype=torch.bool)
    sizes=[]; labels=[]; files=[]
    for i,(windows,size,label,file_id) in enumerate(batch):
        x[i,:len(windows)]=windows; mask[i,:len(windows)]=True; sizes.append(size); labels.append(label); files.append(file_id)
    return x,mask,torch.stack(sizes),torch.stack(labels),files


class FileMIL(nn.Module):
    def __init__(self):
        super().__init__(); self.encoder=SmallCNNEncoder(); width=self.encoder.output_dim
        self.attention=nn.Sequential(nn.Linear(width,64),nn.Tanh(),nn.Linear(64,1))
        self.heads=nn.ModuleList([nn.Sequential(nn.Dropout(.3),nn.Linear(width,3)) for _ in range(6)])
    def forward(self,x,mask,size):
        b,n,c,t=x.shape; features=self.encoder(x.reshape(b*n,c,t)).reshape(b,n,-1)
        score=self.attention(features).squeeze(-1).masked_fill(~mask,-1e4); weight=torch.softmax(score,1)
        pooled=(features*weight.unsqueeze(-1)).sum(1); all_logits=torch.stack([head(pooled) for head in self.heads],1)
        return all_logits[torch.arange(b,device=x.device),size]


def metrics(y,p):
    return {"accuracy":float(accuracy_score(y,p)),"macro_f1":float(f1_score(y,p,average="macro",zero_division=0)),"balanced_accuracy":float(balanced_accuracy_score(y,p)),"class_recall":recall_score(y,p,labels=[0,1,2],average=None,zero_division=0).tolist(),"confusion_matrix":confusion_matrix(y,p,labels=[0,1,2]).tolist()}


@torch.no_grad()
def predict(model,loader,device):
    model.eval(); truth=[]; pred=[]; rows=[]
    for x,mask,size,y,files in loader:
        prob=torch.softmax(model(x.to(device),mask.to(device),size.to(device)),1).cpu().numpy(); q=prob.argmax(1)
        truth.extend(y.numpy()); pred.extend(q)
        rows.extend({"file_id":f,"y_true":int(t),"y_pred":int(z),"probabilities":json.dumps(a.tolist(),separators=(",",":"))} for f,t,z,a in zip(files,y.numpy(),q,prob,strict=True))
    return np.asarray(truth),np.asarray(pred),rows


def main():
    seed=20260829; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); device=torch.device("cuda")
    _,pre=load_preprocessing_config(Path("configs/preprocessing.json")); records=load_shape_window_index(Path("artifacts/segmentation/segments.csv"),pre.sampling_rate_hz,.5,.25,"SPH",LABELS,{"pass","warning"})
    all_idx=np.arange(len(records)); raw,_=materialize_windows(Path("."),records,all_idx,Path("configs/preprocessing.json"),("EDC","FCR","FDS","FCU"),True)
    out=Path("artifacts/modeling/shape_cnn_file_mil"); out.mkdir(parents=True,exist_ok=True); fold_rows=[]; prediction_rows=[]
    for fold,(participant,outer_train,test) in enumerate(participant_loso(records),1):
        fit,val,val_people=choose_validation_participants(records,outer_train,3,seed+fold); mean,std=fit_channel_normalization(raw[fit]); x=apply_channel_normalization(raw,mean,std)
        loaders={name:DataLoader(FileBagDataset(x,records,idx),batch_size=6,shuffle=name=="fit",collate_fn=collate,pin_memory=True) for name,idx in (("fit",fit),("val",val),("test",test))}
        model=FileMIL().to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4); scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",factor=.5,patience=3,min_lr=1e-5); loss_fn=nn.CrossEntropyLoss(); scaler=torch.amp.GradScaler("cuda")
        best=-1.; state=None; stale=0
        for epoch in range(1,61):
            model.train()
            for windows,mask,size,y,_ in loaders["fit"]:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.float16): loss=loss_fn(model(windows.to(device),mask.to(device),size.to(device)),y.to(device))
                scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(),5.); scaler.step(optimizer); scaler.update()
            vt,vp,_=predict(model,loaders["val"],device); score=metrics(vt,vp)["macro_f1"]; scheduler.step(score)
            if score>best+1e-8: best=score; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; stale=0
            else: stale+=1
            if stale>=10: break
        model.load_state_dict(state); torch.save({"model_state":state},out/f"fold_{fold:02d}_{participant}.pt")
        truth,pred,rows=predict(model,loaders["test"],device); m=metrics(truth,pred); fold_rows.append({"participant":participant,"macro_f1":m["macro_f1"],"balanced_accuracy":m["balanced_accuracy"],"accuracy":m["accuracy"],"epochs":epoch,"validation_participants":",".join(val_people)})
        prediction_rows.extend({"participant":participant,**r} for r in rows); print(f"{fold}/15 {participant}: macro={m['macro_f1']:.4f} bacc={m['balanced_accuracy']:.4f}")
    for name,rows in (("fold_metrics.csv",fold_rows),("file_predictions.csv",prediction_rows)):
        with (out/name).open("w",encoding="utf-8-sig",newline="") as h: w=csv.DictWriter(h,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    truth=np.asarray([r["y_true"] for r in prediction_rows]); pred=np.asarray([r["y_pred"] for r in prediction_rows]); summary={"participant_mean_macro_f1":float(np.mean([r["macro_f1"] for r in fold_rows])),"participant_mean_balanced_accuracy":float(np.mean([r["balanced_accuracy"] for r in fold_rows])),"participant_mean_accuracy":float(np.mean([r["accuracy"] for r in fold_rows])),"pooled":metrics(truth,pred)}
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8"); print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
