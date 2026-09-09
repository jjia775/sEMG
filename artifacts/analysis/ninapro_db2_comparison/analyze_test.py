import json,hashlib
import analyze as a
import pandas as pd
rows=[]; seen={}; duplicate=[]; errors=[]
TEST_ROOT=a.PROJ/'Data/ExternalTest/Data'
if not TEST_ROOT.exists(): TEST_ROOT=a.ROOT/'test/Data'
for path in sorted(TEST_ROOT.glob('*.hdf5')):
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest in seen: duplicate.append({'file':path.name,'same_as':seen[digest],'sha256':digest})
    else: seen[digest]=path.name
    try: x,m=a.load_recording(path); fs=m.sampling_rate_hz
    except Exception as e:
        errors.append({'file':path.name,'error':str(e)}); continue
    runs=[(i,min(i+int(4*fs),len(x))) for i in range(0,len(x),int(4*fs))]
    metrics,_,_=a.summarize(a.blocks(x,runs,fs),fs)
    rows.append(dict(file=path.name,subject=path.name.split('-')[1],channels=x.shape[1],channel_names=str(m.channel_names),fs=fs,unit=m.unit,duration_s=len(x)/fs,duplicate=digest in [d['sha256'] for d in duplicate],**metrics))
df=pd.DataFrame(rows); df.to_csv(a.OUT/'test_data_metrics.csv',index=False)
(a.OUT/'test_data_summary.json').write_text(json.dumps({'file_count':len(df),'read_errors':errors,'unique_file_hashes':len(seen),'duplicate_pairs':duplicate,'ids':sorted(df.subject.unique().tolist()),'channel_counts':df.channels.value_counts().to_dict(),'duration_range_s':[df.duration_s.min(),df.duration_s.max()],'whole_recording_medians':df.select_dtypes('number').median().to_dict()},indent=2),encoding='utf8')
print('TEST COMPLETE',len(df),len(duplicate))

