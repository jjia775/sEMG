import pandas as pd
import diagnose as a
# Append repetition-level cross-person controls without rerunning prior diagnostics.
old=pd.read_csv(a.OUT/'classification_summary.csv'); old=old[~old.dataset.str.endswith(' repetitions')]; a.summaries=old.to_dict('records')
old=pd.read_csv(a.OUT/'predictions.csv',dtype={'subject':str,'truth':str,'prediction':str}); old=old[~old.dataset.str.endswith(' repetitions')]; a.records=old.to_dict('records')
d=pd.read_csv(a.OUT/'db2_repetition_features.csv')
full=[c for c in d if '__' in c and not c.startswith('four_')]
four=[c for c in d if c.startswith('four_')]
a.cv(d,full,'gesture',a.leaveout(d.subject),'DB2 12ch repetitions','gesture_cross_subject')
a.cv(d,four,'gesture',a.leaveout(d.subject),'DB2 first4 repetitions','gesture_cross_subject',('LDA',))

pred=pd.DataFrame(a.records); pred['correct']=pred.truth.astype(str).eq(pred.prediction.astype(str)); pred.groupby(['dataset','task','model','subject']).correct.agg(['mean','count']).to_csv(a.OUT/'subject_accuracy.csv')

