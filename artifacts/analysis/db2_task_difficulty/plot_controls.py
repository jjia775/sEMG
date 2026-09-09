import json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent; g=json.loads((p/'geometry.json').read_text()); t=json.loads((p/'three_class_summary.json').read_text())
fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
vals=[g['db2_12ch']['distance_ratio'],g['ours_sessions']['distance_ratio'],g['db2_early_late_ratio_median']]
b=ax[0].bar(['DB2: cross-person\nsame gesture / cross-gesture','Ours: cross-session\nsame shape / cross-shape','DB2: within-person\nreps 1-3 vs 4-6 / gestures'],vals,color=['#3178b5','#d98335','#3b9778']); ax[0].bar_label(b,fmt='%.2f'); ax[0].axhline(1,color='black',linestyle='--'); ax[0].set_ylim(0,1.75); ax[0].set_ylabel('Median distance ratio'); ax[0].set_title('Identity/session shift vs class differences'); ax[0].tick_params(axis='x',labelsize=8)
r=pd.read_csv(p/'three_class_results.csv'); ax[1].boxplot([r[r.dataset==k].balanced_accuracy*100 for k in ['DB2 12ch','DB2 first4']],positions=[1,2],tick_labels=['DB2 12ch','DB2 first 4ch']); ax[1].scatter([3],[t['ours_right60_shape_ba']*100],color='#d98335',s=80); ax[1].set_xticks([1,2,3],['DB2 12ch','DB2 first 4ch','Ours right hand\n60 mm shape']); ax[1].axhline(100/3,color='black',linestyle='--'); ax[1].set_ylim(20,90); ax[1].set_ylabel('Balanced accuracy (%)'); ax[1].set_title('Three-class control: 15 people, 12 train / 3 test\nDB2 boxes: 20 fixed random gesture triples'); ax[1].tick_params(axis='x',labelsize=9)
fig.savefig(p/'difficulty_controls.png',dpi=180)
# Use repetition-level cross-person results in the main classification figure.
s=pd.read_csv(p/'classification_summary.csv')
chosen=[('DB2 12ch','gesture_within_subject_alternating'),('DB2 12ch','gesture_within_subject_early_late'),('DB2 12ch repetitions','gesture_cross_subject'),('DB2 12ch','identity_unseen_gestures'),('Ours 3 sessions','shape_cross_session'),('Ours 3 sessions','session_unseen_conditions')]
labels=['DB2 gesture\nwithin person','DB2 gesture\nreps 1-3 vs 4-6','DB2 gesture\ncross person','DB2 identity\nunseen gestures','Ours shape\ncross session','Ours session\nunseen conditions']
fig,ax=plt.subplots(figsize=(12,5),layout='constrained'); xx=np.arange(len(chosen))
for offset,name in [(-.19,'LDA'),(.19,'ExtraTrees')]:
    vals=[s[(s.dataset==d)&(s.task==t)&(s.model==name)].balanced_accuracy.iloc[0]*100 for d,t in chosen]
    b=ax.bar(xx+offset,vals,.36,label=name); ax.bar_label(b,fmt='%.1f',fontsize=9)
for i,(d,t) in enumerate(chosen):
    chance=s[(s.dataset==d)&(s.task==t)].chance.iloc[0]*100; ax.plot([i-.38,i+.38],[chance,chance],color='black',linestyle='--')
ax.set_xticks(xx,labels,fontsize=9); ax.set_ylim(0,110); ax.set_ylabel('Balanced accuracy (%)'); ax.set_title('Fixed diagnostic classifiers; dashed lines = chance\nDB2 identity is not a repeated-session experiment'); ax.legend(); fig.savefig(p/'classification.png',dpi=180); plt.close(fig)
