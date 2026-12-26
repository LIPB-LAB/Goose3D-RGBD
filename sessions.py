import json,os,csv,collections,hashlib
from pathlib import Path
f=Path(os.environ['C'])/'surface_reference'
data=Path(os.environ['O'])/'03_Data'
b={x['Capture_ID']:x['Calibration_Batch']for x in csv.DictReader(open(data/'Weight/capture_predictions.csv'))}
rows=[x for x in json.load(open(f/'input_535.json'))['captures']if x['capture']in b]
assert len(rows)==len(b)==520
out=[]
for x in rows:
 g=x['group'];n=x['capture'];assert g in b[n].lower()
 face=json.load(open(f/'face_calibrations'/g/'training_bundle.json'))
 h=lambda t:hashlib.sha256(json.dumps(t,sort_keys=True).encode()).hexdigest()
 a=[r for r in csv.DictReader(open('results/foreground.csv')) if r['capture']==n]
 assert len(a)==6 and all(r['session']==g for r in a)
 def count(z):
  v={r['candidates']for r in a if r['support']==z};assert len(v)==1;return int(v.pop())
 out.append([n,g,x['calibration'],h(x['ba']),h(x['icp']),h(face['T_cam_rig']),count('ba'),count('icp')])
for g in ['morning','afternoon']:
 t=[a for a in out if a[1]==g];print(g,len(t),collections.Counter(x[2] for x in t),[len(set(v))for v in zip(*t)],min(x[-1] for x in t),max(x[-1]for x in t))
for i in [3,4,5]:print('overlap',i,len({r[i]for r in out if r[1]=='morning'}&{r[i] for r in out if r[1]=='afternoon'}))
with open(Path('results/session_check.csv'),'w')as q:
 w=csv.writer(q);w.writerow('capture session calibration ba_sha icp_sha face_sha ba_candidates icp_candidates'.split());w.writerows(out)
