"""Refresh weight tables in a working copy. Without input paths, replay the distributed predictions."""
import argparse, csv, os, subprocess, sys
from pathlib import Path
from decimal import Decimal
from statistics import median
from collections import defaultdict
import numpy as np
code=Path(__file__).resolve().parent
root=Path(sys.argv.pop(1)).resolve()
if (root/'SHA256SUMS.txt').exists(): raise SystemExit('Use a scratch copy containing only 03_Data')
D=root/'03_Data'
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--capture',type=Path)
p.add_argument('--oof',type=Path)
args=p.parse_args()
def read(f):
 with (D/f).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def write(f,a):
 with (D/f).open('w',newline='') as h:
  w=csv.DictWriter(h,list(a[0]));w.writeheader();w.writerows(a)

master='Weight/Measured_kg_211.csv'
w={x['Goose_ID']:x['Weight_kg'] for x in read(master)}
assert len(w)==211

pred='Weight/capture_predictions.csv'
oof='Analysis/oof.csv'
def update(f,external,key):
 a=read(f)
 if external:
  rows=read(external.resolve())
  q={r[key]:r for r in rows}
  assert len(rows)==len(q)==len(a) and set(q)=={r[key]for r in a}
  for r in a:
   new=q[r[key]]
   if f==pred:
    assert new['Goose_ID']==r['Goose_ID']
    names=[n for n in r if n.startswith('Pred_')]
   else:
    assert float(new['fold'])==float(r['fold'])
    names=list(r)[3:]
   for n in names:
    assert np.isfinite(float(new[n]))
    r[n]=new[n]
 return a
captures=update(pred,args.capture,'Capture_ID')
folds=update(oof,args.oof,'goose')
groups=defaultdict(list)
for r in captures:groups[r['Goose_ID']].append(r)
for f,key in [(master,'Goose_ID'),(pred,'Goose_ID'),('Weight/bird_predictions.csv','Goose_ID'),('Weight/gates_S15.csv','Goose_ID'),('Cohort/id_map_v12_v16.csv','New_Goose_ID'),('Cohort/split_169_42.csv','New_Goose_ID'),('Cohort/bird_capture_manifest.csv','New_Goose_ID_v17'),('Analysis/dev.csv','id'),(oof,'goose'),('Geometry/withheld_24holes_per_bird.csv','Goose_ID')]:
 a=captures if f==pred else folds if f==oof else read(f)
 for r in a:
  if r.get('Retention_Status','Retained')!='Retained':continue
  i=r[key];r['Weight_kg' if 'Weight_kg' in r else 'weight']=w[i]
  if 'Pred_3D_RGB_kg' in r:
   y=Decimal(w[i]);v=median(Decimal(t['Pred_Geom3D_Plus_RGB_kg']) for t in groups[i])
   r.update(Pred_3D_RGB_kg=v,Signed_Error_g=(v-y)*1000,APE_pct=round(100*abs(v-y)/y,10))
 write(f,a)
fp=D/'Analysis/dev_features.npz'
with np.load(fp) as z:arr=dict(z)
ys=np.array([float(w[i]) for i in arr['gids']])
if not np.array_equal(ys,arr['ys']):
 arr['ys']=ys;np.savez_compressed(fp,**arr)
for s,base,out in [('audit29',root,'Audit29'),('analysis',D,'Results')]:
 subprocess.run([sys.executable,'-B',code/f'{s}.py',base,D/out,*(['--weights'] if s=='analysis' else [])],check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
pair='Weight/paired_model_differences.csv'
a=read(pair)
lookup={(x['group'],x['A'],x['B']):x for x in read('Audit29/S14A.csv')}
assert len(a)==len(lookup)==44
for r in a:
 t=lookup[r['Cohort'],r['Model_A'],r['Model_B']]
 assert [r[k]for k in ['Cohort','Model_A','Model_B']]==[t[k]for k in ['group','A','B']]
 for k in ['MAPE','R2','RMSE']:
  for suffix in ['','_lo','_hi']:
   r['Delta_'+k+('_95CI'+suffix if suffix else {'MAPE':'_pp','R2':'','RMSE':'_kg'}[k])]=t[k+suffix]
  if k!='RMSE':r[k+'_Sig']=float(t[k+'_lo'])*float(t[k+'_hi'])>0
write(pair,a)
summary={(x['cohort'],x['gate']):x for x in read('Audit29/T9_S16.csv') if x['model']=='Geom3D_Plus_RGB'}
ind=read('Audit29/S14BC_S15.csv')
repeat='Weight/repeatability_133g_audit.csv'
a=read(repeat)
for r in a:
 label,kind=r['Row_Label'].split('__')
 group={'full_42':'holdout_42_full','primary_31':'holdout_31_primary'}.get(label,label)
 gate={'Table5_SingleBird':'SB','Table5_ZeroFlag':'ZF','MultiPass_ge2_Fill_lt035':'MP','Geom3D_Plus_RGB':'all'}[kind]
 t=summary[group,gate]
 vals=sorted((float(x['SD_g']),x['bird'],x['passes'])for x in ind if (x['group'],x['gate'])==(group,gate) and x['SD_g'])
 k=len(vals)//2
 assert len(vals)==int(t['K2'])
 r.update(K_ge_2_Birds=len(vals),Median_relMAD_pct=round(float(t['relMAD_pct']),2),Median_SD_g_exact=round(float(t['SD_g']),3),Median_SD_g_int=round(float(t['SD_g'])),Central_Birds_SD_g='; '.join(f'{i}:{v:.2f}g(K={n})'for v,i,n in vals[max(k-1,0):k+2]))
write(repeat,a)
# Keep the original sequential overlap bootstrap, including the gate resample.
sensitivity='Analysis/sensitivity.csv'
a=read(sensitivity)
bird={x['bird']:x for x in ind if x['group']=='holdout_42_full' and x['gate']=='all'}
rng=np.random.default_rng(20261211)
for r in a:
 ids=r['IDs'].split()
 assert len(ids)==int(r['n'])
 ape=np.array([float(bird[i]['APE']) for i in ids])
 error=np.array([float(bird[i]['signed']) for i in ids])
 lo,hi=np.percentile(rng.choice(ape,(10000,len(ids))).mean(1),[2.5,97.5])
 r.update(MAPE=ape.mean(),lo=lo,hi=hi,MAE=abs(error).mean(),RMSE=np.mean(error**2)**.5,within10=sum(ape<=10))
write(sensitivity,a)
feature='Geometry/table_s_104d_features_complete.csv'
a=read(feature)
Y=np.array([float(w[i]) for i in np.unique(arr['gids'])])
X=np.array([np.median(arr['X_bio'][arr['gids']==i],axis=0)for i in np.unique(arr['gids'])])
for r,name,x in zip(a,arr['bio_names'],X.T,strict=True):
 assert r['Feature_Name']==name
 if np.std(x)>1e-8:r['Dev169_Pearson_r']=round(float(np.corrcoef(x,Y)[0,1]),4)
write(feature,a)
