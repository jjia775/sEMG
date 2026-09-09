import sys,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import io,signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PROJ=Path(__file__).resolve().parents[3]
ROOT=PROJ.parent
DB2_ROOT=PROJ/'Data/NinaPro/DB2'
if not DB2_ROOT.exists(): DB2_ROOT=ROOT/'data/NinaPro/DB2'
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(PROJ/'src'))
from semg_pipeline.io import load_recording

def blocks(x,runs,fs,maximum=None):
    valid=[(a,b) for a,b in runs if b-a>=int(3*fs)]
    if maximum and len(valid)>maximum:
        valid=[valid[i] for i in np.linspace(0,len(valid)-1,maximum,dtype=int)]
    # Four-second excerpts where possible; only central two seconds enter metrics.
    arr=[]
    for a,b in valid:
        mid=(a+b)//2; lo=max(a,mid-int(2*fs)); hi=min(b,mid+int(2*fs))
        arr.append(x[lo:hi].astype(float))
    return arr

def summarize(arr,fs):
    sos=signal.butter(4,[20,450],fs=fs,btype='bandpass',output='sos')
    notches=np.vstack([signal.tf2sos(*signal.iirnotch(f,f/4,fs=fs)) for f in range(50,401,50)])
    records=[]; psds=[]; rawpsds=[]
    for x in arr:
        raw=x-np.median(x,axis=0)
        y=signal.sosfiltfilt(notches,signal.sosfiltfilt(sos,raw,axis=0),axis=0)
        mid=len(x)//2; sl=slice(mid-int(fs),mid+int(fs)); raw=raw[sl]; y=y[sl]
        f,p=signal.welch(raw,fs=fs,nperseg=int(2*fs),axis=0)
        _,q=signal.welch(y,fs=fs,nperseg=int(2*fs),axis=0)
        band=(f>=20)&(f<=450); high=(f>450); broad=(f>=1)
        line=np.any(np.abs(f[:,None]-np.arange(50,451,50)[None,:])<=1,axis=1)&band
        def ratio(a,mask): return a[mask].sum(axis=0)/np.maximum(a[band].sum(axis=0),1e-30)
        norm=q[band]/np.maximum(q[band].sum(axis=0),1e-30)
        mdf=f[band][np.argmax(np.cumsum(norm,axis=0)>=.5,axis=0)]
        rms=np.sqrt(np.mean(y*y,axis=0)); mav=np.mean(np.abs(y),axis=0)
        corr=np.corrcoef(y.T); pair=corr[np.triu_indices(y.shape[1],1)]
        rec={'raw_harmonic_pct':np.median(ratio(p,line))*100,'filtered_harmonic_pct':np.median(ratio(q,line))*100,
             'raw_low_20_pct':np.median(p[(f>=1)&(f<20)].sum(axis=0)/p[broad].sum(axis=0))*100,
             'raw_above450_pct':np.median(p[high].sum(axis=0)/p[broad].sum(axis=0))*100,
             'rms_native':np.median(rms),'mav_over_rms':np.median(mav/np.maximum(rms,1e-30)),
             'median_frequency_hz':np.median(mdf),'mean_frequency_hz':np.median((norm*f[band,None]).sum(axis=0)),
             'power20_100_pct':np.median(ratio(q,(f>=20)&(f<100)))*100,
             'zcr_per_s':np.median(np.mean(y[1:]*y[:-1]<0,axis=0)*fs),
             'abs_channel_corr':np.median(np.abs(pair))}
        records.append(rec)
        psds.append(np.mean(norm,axis=1)); rawpsds.append(np.mean(p[band]/p[band].sum(axis=0),axis=1))
    frame=pd.DataFrame(records)
    return frame.median().to_dict(),np.median(psds,axis=0),np.median(rawpsds,axis=0)

def runs(labels,active):
    cuts=np.r_[0,np.flatnonzero(labels[1:]!=labels[:-1])+1,len(labels)]
    return [(int(a),int(b)) for a,b in zip(cuts[:-1],cuts[1:]) if (labels[a]>0)==active]

def main():
    rows=[]; spectra=[]; inventories=[]
    mf=pd.read_csv(PROJ/'artifacts/data_audit/manifest_frozen.csv')
    mf=mf[mf.include_main.astype(str).str.lower()=='true']
    extra=pd.read_csv(PROJ/'artifacts/p00_p16_p17_processing/manifest.csv')
    mf=pd.concat([mf,extra]).drop_duplicates('relative_path').sort_values('relative_path')
    # All frozen main recordings plus all three explicitly identified repeat sessions.
    for idx,(_,r) in enumerate(mf.iterrows()):
        x,meta=load_recording(PROJ/r.relative_path); fs=meta.sampling_rate_hz
        act=[(int((10*k+5)*fs),min(len(x),int((10*k+10)*fs))) for k in range(5)]
        rest=[(int(10*k*fs),min(len(x),int((10*k+5)*fs))) for k in range(5)]
        a,ps,rawps=summarize(blocks(x,act,fs),fs); b,_,_=summarize(blocks(x,rest,fs),fs)
        group='Local P01-P15' if r.participant_corrected not in ['P00','P16','P17'] else 'Local '+r.participant_corrected
        rows.append(dict(dataset=group,subject=r.participant_corrected,file=r.relative_path,hand=r.hand_corrected,shape=r.shape_corrected,grip=r.grip,size_mm=r.size_mm,duration_s=len(x)/fs,**a,active_rest_rms_ratio=a['rms_native']/b['rms_native']))
        spectra.append((group,ps,rawps))
        if idx%100==0: print(f'LOCAL {idx+1}/{len(mf)}',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'file_metrics.csv',index=False)
    for subject in range(1,41):
        with zipfile.ZipFile(DB2_ROOT/f'DB2_s{subject}.zip') as z:
            for name in [n for n in z.namelist() if n.endswith('.mat')]:
                exercise=int(name.split('_E')[1][0])
                variables=['restimulus','rerepetition','subject','exercise']+(['emg'] if exercise==2 else [])
                with z.open(name) as handle: d=io.loadmat(handle,variable_names=variables)
                labels=d['restimulus'].ravel(); reps=d['rerepetition'].ravel()
                inventories.append(dict(subject=subject,exercise=exercise,file=name,samples=len(labels),duration_s=len(labels)/2000,labels=np.unique(labels).tolist(),repetitions=np.unique(reps).tolist(),active_runs=len(runs(labels,True)),rest_fraction=float(np.mean(labels==0))))
                if exercise!=2: continue
                x=d['emg']; fs=2000
                a,ps,rawps=summarize(blocks(x,runs(labels,True),fs,24),fs)
                b,_,_=summarize(blocks(x,runs(labels,False),fs,24),fs)
                rows.append(dict(dataset='DB2 E2',subject=f'S{subject:02}',file=name,hand='R',shape='multiple gestures',grip='',size_mm=np.nan,duration_s=len(x)/fs,**a,active_rest_rms_ratio=a['rms_native']/b['rms_native']))
                spectra.append(('DB2 E2',ps,rawps))
        print(f'DB2 {subject}/40',flush=True)
        pd.DataFrame(rows).to_csv(OUT/'file_metrics.csv',index=False)
    (OUT/'db2_inventory.json').write_text(json.dumps(inventories,indent=2),encoding='utf8')
    df=pd.DataFrame(rows)
    # Equal weight per person/session: first median across files within each ID.
    numeric=[c for c in df.select_dtypes('number').columns if c not in ['size_mm','duration_s']]
    unit=df.groupby(['dataset','subject'])[numeric].median().reset_index()
    unit.to_csv(OUT/'subject_metrics.csv',index=False)
    summary={g:{k:{'median':float(v[k].median()),'q25':float(v[k].quantile(.25)),'q75':float(v[k].quantile(.75))} for k in numeric} for g,v in unit.groupby('dataset')}
    (OUT/'summary.json').write_text(json.dumps({'file_counts':df.dataset.value_counts().to_dict(),'subject_counts':unit.dataset.value_counts().to_dict(),'metrics':summary,'db2_total_hours':sum(x['duration_s'] for x in inventories)/3600,'local_included_hours':df[df.dataset!='DB2 E2'].duration_s.sum()/3600},indent=2),encoding='utf8')
    groups=['Local P01-P15','DB2 E2','Local P00','Local P16','Local P17']
    fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    keys=['raw_harmonic_pct','filtered_harmonic_pct','median_frequency_hz','power20_100_pct','active_rest_rms_ratio','abs_channel_corr']
    titles=['Raw 50-Hz harmonic band power (%)','Filtered harmonic band power (%)','Filtered median frequency (Hz)','Filtered 20-100 Hz power (%)','Active/rest median RMS ratio','Filtered median absolute channel correlation']
    for ax,k,title in zip(axs.flat,keys,titles):
        ax.boxplot([unit[unit.dataset==g][k] for g in groups],tick_labels=['Ours\n15 people','DB2 E2\n40 people','P00','P16','P17'],showfliers=True)
        ax.set_title(title,fontsize=10); ax.grid(axis='y',alpha=.25)
    fig.suptitle('Measured signal comparison | shared 20-450 Hz + 50-Hz harmonic notch',fontsize=14)
    fig.savefig(OUT/'comparison.png',dpi=180); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained'); f=np.arange(20,450.1,.5)
    for g in ['Local P01-P15','DB2 E2']:
        # PSD illustration aggregates files; not used for participant-level statistics.
        for ax,j in zip(axs,[2,1]):
            arr=np.stack([v[j] for v in spectra if v[0]==g]); p=np.median(arr,axis=0)
            ax.plot(f,10*np.log10(np.maximum(p,1e-15)),label=g)
    for ax,title in zip(axs,['Before shared filtering','After shared filtering']):
        ax.set_title(title); ax.set_xlabel('Frequency (Hz)'); ax.set_ylabel('Normalized PSD (dB / bin)'); ax.legend(); ax.grid(alpha=.2)
    fig.savefig(OUT/'spectra.png',dpi=180); plt.close(fig)
    print('COMPLETE',flush=True)
if __name__=='__main__': main()
