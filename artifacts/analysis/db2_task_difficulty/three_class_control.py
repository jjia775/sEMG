import itertools,json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score
import diagnose as a
rng=np.random.default_rng(20260909)
all_triples=list(itertools.combinations(range(18,41),3))
triples=[all_triples[i] for i in rng.choice(len(all_triples),20,replace=False)]
(a.OUT/'three_class_design.json').write_text(json.dumps({'seed':20260909,'db2_subjects':'S01-S15 (numeric order, not selected by performance)','local_condition':'SPH, right hand, 60 mm (complete 15x3 condition grid)','triples':triples,'folds':5,'train_subjects':12,'test_subjects':3,'models':'fixed LDA','note':'DB2 has no corresponding shape classes. This controls counts and feature dimension, not task semantics or anatomical electrode locations.'},indent=2),encoding='utf8')
db=pd.read_csv(a.OUT/'db2_repetition_features.csv'); db=db[db.subject.isin([f'S{i:02}' for i in range(1,16)])]
full=[c for c in db if '__' in c and not c.startswith('four_')]; four=[c for c in db if c.startswith('four_')]
db=db.groupby(['subject','gesture'],as_index=False)[full+four].median()
local=pd.read_csv(a.OUT/'local_file_features.csv'); local=local[local.hand.eq('R')&local.size_mm.eq(60)].reset_index(drop=True); feat=[c for c in local if '__' in c]
assert len(local)==45
rows=[]
def evaluate(df,cols,target):
    x=a.transform(df,cols); y=df[target].to_numpy(); pp=np.empty(len(y),dtype=y.dtype)
    for tr,te in GroupKFold(5).split(x,groups=df.subject):
        assert not set(df.iloc[tr].subject)&set(df.iloc[te].subject)
        clf=a.model('LDA'); clf.fit(x[tr],y[tr]); pp[te]=clf.predict(x[te])
    return balanced_accuracy_score(y,pp)
ours=evaluate(local,feat,'shape')
for t,trip in enumerate(triples):
    df=db[db.gesture.isin(trip)].reset_index(drop=True); assert len(df)==45
    for label,cols in [('DB2 12ch',full),('DB2 first4',four)]:
        rows.append(dict(triple_index=t,gestures=str(trip),dataset=label,balanced_accuracy=evaluate(df,cols,'gesture')))
pd.DataFrame(rows).to_csv(a.OUT/'three_class_results.csv',index=False)
summary={'ours_right60_shape_ba':float(ours),'db2':{g:{'median':float(f.balanced_accuracy.median()),'min':float(f.balanced_accuracy.min()),'max':float(f.balanced_accuracy.max()),'q25':float(f.balanced_accuracy.quantile(.25)),'q75':float(f.balanced_accuracy.quantile(.75))} for g,f in pd.DataFrame(rows).groupby('dataset')}}
(a.OUT/'three_class_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
print(json.dumps(summary,indent=2))
