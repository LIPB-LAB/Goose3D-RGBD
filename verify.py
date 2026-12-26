"""Usage: python -B verify.py /path/to/extracted-review-package"""
import csv,os,sys,hashlib,subprocess,tempfile,math,collections,statistics
from pathlib import Path
if not __debug__:raise SystemExit('Run without -O')
code=Path(__file__).resolve().parent; root=Path(sys.argv[1]).resolve()
os.chdir(root)
D=Path('03_Data')
def rows(p):return list(csv.DictReader((D/p).open(encoding='utf-8-sig')))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
sums=Path('SHA256SUMS.txt')
if sums.exists():
 a=sums.read_text().splitlines()
 for line in a:
  h,n=line.split('  ',1);assert sha(Path(n))==h,n
 print('Verified SHA256',len(a),flush=True)
else:raise FileNotFoundError(sums)
r=rows('Weight/bird_predictions.csv');w={x['Goose_ID']:float(x['Weight_kg'])for x in r}
assert len(w)==211 and sum(t['Split_Role']=='Development'for t in r)==169
assert w=={t['Goose_ID']:float(t['Weight_kg']) for t in rows('Weight/Measured_kg_211.csv')}
ids={x['Capture_ID']:x['Goose_ID']for x in rows('Weight/capture_predictions.csv')}
assert len(ids)==520
m=rows('Masks/S5_index.csv');assert len(m)==len(set((x['capture'],x['camera'])for x in m))==2080
for x in m:assert sha(D/'Masks/Final'/(x['capture']+'__'+x['camera']+'.png'))==x['Mask_SHA256']
v=rows('Masks/view_candidates.csv');a=[x['capture']for x in v if int(x['candidates'])>1]
assert (sum(int(x['pixels'])>0 for x in v),len(a),len(set(a)),len(set(ids[t]for t in a)))==(2079,188,156,99)
assert collections.Counter(x['split']for x in rows('Masks/Round2/split.csv'))==dict(train=130,valid=23,test=43)
s=rows('Experiments/session_check.csv');assert collections.Counter(x['session']for x in s)==dict(morning=375,afternoon=145)
for k in ['ba_sha','icp_sha','face_sha']:assert not {x[k]for x in s if x['session']=='morning'}&{x[k]for x in s if x['session']=='afternoon'}
t=rows('Geometry/volumes520.csv');assert {x['capture']:x['bird']for x in t}==ids
for col,target in [('hull_L',6.64),('mesh_L',2.03)]:
 z=collections.defaultdict(list)
 for x in t:z[x['bird']].append(float(x[col]))
 cv=[statistics.stdev(a)/statistics.mean(a)*100 for a in z.values()if len(a)>1]
 assert len(cv)==173 and round(statistics.median(cv),2)==target
print('Cohort, masks, splits, sessions, Table 8C passed',flush=True)
def equal(a,b):
 if a==b:return True
 try:return math.isclose(float(a),float(b),rel_tol=1e-6,abs_tol=1e-6)
 except ValueError:return False
with tempfile.TemporaryDirectory() as dest:
 subprocess.run([sys.executable,'-B',str(code/'analysis.py'),str(D),dest],check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
 files=sorted((D/'Results').glob('*.csv'));assert len(files)==13
 assert {p.name for p in files}=={p.name for p in Path(dest).glob('*.csv')}
 for p in files:
  a,b=[list(csv.reader(q.open()))for q in [p,Path(dest)/p.name]]
  assert len(a)==len(b),p
  for i,(x,y)in enumerate(zip(a,b)):
   assert len(x)==len(y) and all(equal(l,r)for l,r in zip(x,y)),(p,i,x,y)
 print('PASS: all 13 summary files reproduced')
with tempfile.TemporaryDirectory()as td:
 for task in ['mask','pose']:
  subprocess.run([sys.executable,'-B',str(code/'matched_summary.py'),str(root),task],cwd=td,check=True)
 for name in ['manual41.csv','by_bird.csv','pairs31.csv']:
  a,b=[list(csv.reader(q.open())) for q in [D/'Matched'/name,Path(td)/name]]
  assert len(a)==len(b)
  for i,(x,y)in enumerate(zip(a,b)):
   assert len(x)==len(y)and all(equal(l,r)for l,r in zip(x,y)),(name,i)
 print('PASS: S7E and S8B reproduced')
from decimal import Decimal
weights={x['Goose_ID']:Decimal(x['Weight_kg'])for x in rows('Weight/Measured_kg_211.csv')}
assert len(weights)==211
for file,key in [('Weight/capture_predictions','Goose_ID'),('Weight/bird_predictions','Goose_ID'),('Weight/gates_S15','Goose_ID'),('Cohort/id_map_v12_v16','New_Goose_ID'),('Cohort/split_169_42','New_Goose_ID'),('Cohort/bird_capture_manifest','New_Goose_ID_v17')]:
 for x in rows(file+'.csv'):
  if x.get('Retention_Status','Retained')=='Retained':assert Decimal(x['Weight_kg'])==weights[x[key]],(file,x[key])
print('PASS: final scale weights in all six tables')
def paired_cv(data):
 v=collections.defaultdict(list)
 assert len(data)==520 and {x['capture']:x['bird'] for x in data}==ids
 for x in data:v[x['bird']].append(float(x['hull_L']))
 return {k:100*statistics.stdev(q)/statistics.mean(q) for k,q in v.items() if len(q)>1}
obs=paired_cv(rows('Geometry/observation_hulls520.csv'))
sam=paired_cv(rows('Geometry/volumes520.csv'))
assert len(obs)==173 and round(statistics.median(obs.values()),2)==30.21 and sum(obs[k]>sam[k] for k in obs)==158
print('PASS: Table 8C observation hulls and paired decreases')

with tempfile.TemporaryDirectory() as tmp:
 subprocess.run([sys.executable,'-B',str(code/'audit29.py'),'.',tmp],check=True)
 for f in Path(tmp).glob('*.csv'):
  reference=list(csv.reader((D/'Audit29'/f.name).open()))
  actual=list(csv.reader(f.open()))
  assert len(reference)==len(actual),f
  for a,b in zip(reference,actual):
   assert len(a)==len(b)
   for x,y in zip(a,b):
    if x!=y:assert math.isclose(float(x),float(y),rel_tol=1e-8,abs_tol=1e-8),(f,x,y)
 print('PASS: V33 weight replay, fold assignment, timing, S7E overlap and S14D')
import numpy as np
dev=rows('Analysis/dev.csv')
oof=rows('Analysis/oof.csv')
dev_ids={x['Goose_ID']for x in r if x['Split_Role']=='Development'}
assert len(oof)==169 and {x['goose']for x in oof}==dev_ids
assert len(dev)==407 and {x['cap']for x in dev}=={c for c,i in ids.items() if i in dev_ids}
assert all(ids[x['cap']]==x['id'] and Decimal(x['weight'])==weights[x['id']]for x in dev)
assert all(Decimal(x['weight'])==weights[x['goose']]for x in oof)
with np.load(D/'Analysis/dev_features.npz')as data:
 assert len(data['caps'])==407
 for cap,gid,y in zip(data['caps'],data['gids'],data['ys'],strict=True):
  assert gid==ids[cap] and gid in dev_ids and y==float(weights[gid])
pred=collections.defaultdict(list)
for x in rows('Weight/capture_predictions.csv'):
 pred[x['Goose_ID']].append(Decimal(x['Pred_Geom3D_Plus_RGB_kg']))
for x in r+rows('Weight/gates_S15.csv'):
 i=x['Goose_ID'];v=statistics.median(pred[i]);error=v-weights[i]
 assert v==Decimal(x['Pred_3D_RGB_kg']) and Decimal(x['Signed_Error_g'])==1000*error
 assert abs(Decimal(x['APE_pct'])-100*abs(error)/weights[i])<Decimal('1e-9')
paired={(x['group'],x['A'],x['B']):x for x in rows('Audit29/S14A.csv')}
assert len(paired)==44
for x in rows('Weight/paired_model_differences.csv'):
 t=paired[x['Cohort'],x['Model_A'],x['Model_B']]
 for key,suffix in [('MAPE','_pp'),('R2',''),('RMSE','_kg')]:
  assert equal(x['Delta_'+key+suffix],t[key])
  for side in ['_lo','_hi']:assert equal(x['Delta_'+key+'_95CI'+side],t[key+side])
print('PASS: V33 cached targets, OOF labels, bird-level errors and paired intervals')
overlap={x['excluded']:x for x in rows('Audit29/S16_overlap.csv')}
for x in rows('Analysis/sensitivity.csv'):
 if x['set']=='Gate':
  t=next(t for t in rows('Audit29/T9_S16.csv') if t['cohort']=='holdout_42_full' and t['model']=='Geom3D_Plus_RGB' and t['gate']=='MP')
  assert equal(t['MAPE'],x['MAPE']) and equal(t['RMSE'],x['RMSE']) and equal(float(t['MAE_g'])/1000,x['MAE'])
 else:
  t=overlap['all' if x['set']=='All' else x['set'].split()[-1]]
  for k in ['MAPE','lo','hi','MAE','RMSE']:assert equal(t[k],x[k])
 assert x['within10']==t['hits'] and x['n']==t['n']==str(len(x['IDs'].split()))
summary={(x['cohort'],x['gate']):x for x in rows('Audit29/T9_S16.csv') if x['model']=='Geom3D_Plus_RGB'}
for x in rows('Weight/repeatability_133g_audit.csv'):
 label,kind=x['Row_Label'].split('__')
 group={'full_42':'holdout_42_full','primary_31':'holdout_31_primary'}.get(label,label)
 gate={'Table5_SingleBird':'SB','Table5_ZeroFlag':'ZF','MultiPass_ge2_Fill_lt035':'MP','Geom3D_Plus_RGB':'all'}[kind]
 t=summary[group,gate]
 assert t['K2']==x['K_ge_2_Birds'] and equal(round(float(t['SD_g']),3),x['Median_SD_g_exact'])
print('PASS: overlap sensitivity and repeatability')
