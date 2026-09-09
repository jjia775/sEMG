import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
from pathlib import Path
import sys,zipfile,json
import numpy as np
import pandas as pd
from scipy import io,signal
P=Path(__file__).resolve().parents[3]; OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'src'))
from semg_pipeline.features import extract_window_features
BANDS=((20.,60.),(60.,150.),(150.,250.),(250.,450.))

def main():
    rows=[]; qc=[]
    sos=signal.butter(4,[20,450],fs=2000,btype='bandpass',output='sos')
    notch=np.vstack([signal.tf2sos(*signal.iirnotch(f,f/4,fs=2000)) for f in range(50,401,50)])
    for sub in range(1,41):
        with zipfile.ZipFile(P/f'Data/NinaPro/DB2/DB2_s{sub}.zip') as z:
            name=next(n for n in z.namelist() if '_E2_' in n and n.endswith('.mat'))
            with z.open(name) as f: d=io.loadmat(f,variable_names=['emg','restimulus','rerepetition'])
        x=d['emg']; lab=d['restimulus'].ravel(); rep=d['rerepetition'].ravel()
        key=lab.astype(int)*10+rep
        cuts=np.r_[0,np.flatnonzero(key[1:]!=key[:-1])+1,len(key)]
        count=0
        for start,end in zip(cuts[:-1],cuts[1:]):
            if lab[start]==0 or rep[start]==0: continue
            if end-start<1000:
                qc.append(dict(subject=sub,gesture=int(lab[start]),repetition=int(rep[start]),reason='fragment less than 500 ms')); continue
            # Up to .5 s margin at each labelled edge; shorten margins for short trials.
            raw=x[start:end].astype(float); raw-=np.median(raw,axis=0)
            filt=signal.sosfiltfilt(notch,signal.sosfiltfilt(sos,raw,axis=0),axis=0)
            filt=signal.resample_poly(filt,3,5,axis=0)
            margin=min(600,max(0,(len(filt)-600)//2)); lo=margin; hi=len(filt)-margin
            win_starts=np.arange(lo,hi-600+1,600)
            if len(win_starts)>6: win_starts=win_starts[np.linspace(0,len(win_starts)-1,6,dtype=int)]
            full=[]; four=[]
            for k in win_starts:
                w=filt[k:k+600]
                full.append(extract_window_features(w,1200,tuple(f'C{i:02}' for i in range(1,13)),BANDS,.01))
                four.append(extract_window_features(w[:,:4],1200,tuple(f'C{i:02}' for i in range(1,5)),BANDS,.01))
            a=pd.DataFrame(full).median().to_dict(); b=pd.DataFrame(four).median().to_dict()
            row=dict(subject=f'S{sub:02}',gesture=int(lab[start]),repetition=int(rep[start]),n_windows=len(full),duration_s=(end-start)/2000)
            row.update(a); row.update({'four_'+k:v for k,v in b.items()}); rows.append(row); count+=1
        print(f'EXTRACT {sub}/40: {count} trials',flush=True)
        pd.DataFrame(rows).to_csv(OUT/'db2_repetition_features.csv',index=False)
    f=pd.DataFrame(rows)
    f=f.groupby(['subject','gesture','repetition'],as_index=False).median(numeric_only=True)
    f.to_csv(OUT/'db2_repetition_features.csv',index=False)
    assert len(f)>=40*23*5,(len(f),qc)
    assert np.isfinite(f.select_dtypes('number')).all().all()
    (OUT/'extraction_qc.json').write_text(json.dumps({'rows':len(f),'expected_rows':5520,'subjects':40,'gestures':23,'repetitions':6,'excluded':qc,'full_features':336,'four_features':80,'sampling_rate_hz':1200,'window_ms':500,'amplitude_unit':'native DB2 numerical units; legacy feature suffix _uv does not assert calibrated microvolts'},indent=2),encoding='utf8')
    print('EXTRACTION COMPLETE',flush=True)
if __name__=='__main__': main()


