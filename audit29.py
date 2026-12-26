"""Rebuild from the distributed decimal predictions. Run with archive root and a fresh output directory."""
import csv,sys,json,numpy as np
from collections import defaultdict
from pathlib import Path
D=Path(sys.argv[1])/'03_Data';out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def read(name):return list(csv.DictReader((D/(name+'.csv')).open(encoding='utf-8-sig')))
def save(f,a):
 with open(out/(f+'.csv'),'w',newline='')as h:
  w=csv.DictWriter(h,list(a[0]));w.writeheader();w.writerows(a)
rows=read('Weight/capture_predictions');G=defaultdict(list)
w={r['Goose_ID']:float(r['Weight_kg'])for r in read('Weight/Measured_kg_211')}
manifest={r['Capture_ID']:r for r in read('Cohort/bird_capture_manifest')if r['Retention_Status']=='Retained'}
for r in sorted(rows,key=lambda r:r['Capture_ID']):
 i=r['Goose_ID'];G[i].append(r);m=manifest[r['Capture_ID']]
 assert i==m['New_Goose_ID_v17'] and m['Split_Role']==r['Split_Role'] and float(r['Weight_kg'])==w[i]
assert len({r['Capture_ID']for r in rows})==len(rows)==len(manifest)==520 and len(G)==len(w)==211
assert all(len({(r['Split_Role'],r['Cohort_Tier'])for r in a})==1 for a in G.values())
dev=sorted(i for i in G if G[i][0]['Split_Role']=='Development');hold=sorted(set(G)-set(dev))
assert len(dev)==169 and len(hold)==42
cont=lambda g:[i for i in g if G[i][0]['Cohort_Tier']=='Primary_Continuous']
# Preserve the original bird assignments, even after scale-label corrections.
F={x['goose']:int(x['fold']) for x in read('Analysis/folds')}
assert set(F)==set(dev) and sorted(list(F.values()).count(k) for k in range(5))==[33,34,34,34,34]
assert F=={x['goose']:int(float(x['fold'])) for x in read('Analysis/oof')}
a=json.loads((D/'Matched/split18/accepted_labels.json').read_text())
U={s:{x['bird'] for x in a if x['split']==s} for s in ['train','valid','test']}
assert sum(map(len,U.values()))==len(set.union(*U.values()))
def time(t):return t[17:29].replace('-',':',2).replace('-','.')
save('assignment',[dict(bird=i,fold=F.get(i,'holdout'),role=r['Split_Role'],tier=r['Cohort_Tier'],capture=r['Capture_ID'],kg=w[i],split_S7E=next((s for s in U if i in U[s]),'absent'))for i in sorted(G)for r in G[i]])
def profile(k,L):
 t=[r['Capture_ID']for i in L for r in G[i]];y=[w[i]for i in L]
 return dict(group=k,birds=len(L),passes=len(t),start=time(min(t)),end=time(max(t)),mean=np.mean(y),sd=np.std(y,ddof=1),minimum=min(y),median=np.median(y),maximum=max(y),midday=len(L)-len(cont(L)))
profiles=[profile('dev',dev),profile('holdout',hold)]+[profile('fold'+str(k),[i for i in dev if F[i]==k])for k in range(5)]
for k,L in [('dev',dev),('holdout',hold),('all',sorted(G))]:
 for j,B in [('continuous',cont(L)),('midday',sorted(set(L)-set(cont(L))))]:
  profiles.append(profile(k+'_'+j,B))
for h in sorted({r['Capture_ID'][17:19]for r in rows}):
 B=[i for i in G if G[i][0]['Capture_ID'][17:19]==h]
 if B:profiles.append(profile('first_hour_'+h,B))
save('cohorts',profiles)
M='Geom3D_Plus_RGB';mods=[s[5:-3]for s in rows[0]if s.startswith('Pred_')]
def ga(i,gate):
 l=G[i]
 if gate=='MP':return l if len(l)>=2 and np.mean([float(x['Fill_Fraction'])for x in l])<.35 else []
 if gate in ['SB','ZF']:return [r for r in l if r[{'SB':'Table5_SingleBird_Usable','ZF':'Table5_ZeroFlag_Clean'}[gate]]=='1']
 return l
seed=20261211
def ag(Y,P):
 e=P-Y
 with np.errstate(divide='ignore',invalid='ignore'):
  return np.mean(abs(e)/Y,axis=-1)*100,1-(e**2).sum(-1)/((Y-Y.mean(-1,keepdims=True))**2).sum(-1),np.sqrt((e**2).mean(-1))
def bounds(x):return np.nanpercentile(x,[2.5,97.5])
stats=[];paired=[];ind=[];repeat=[];gates=[];over=[]
rng=np.random.default_rng(seed);sg=read('Cohort/segmentation_round2_overlap')
for name,B in [('holdout_42_full',hold),('holdout_31_primary',cont(hold)),('dev_169_all',dev),('dev_128_primary',cont(dev)),('dev_64_core',[i for i in dev if G[i][0]['Clean_MultiPass_Core']=='1']),('midday',sorted(set(hold)-set(cont(hold))))]:
 for gate in (['all','MP','SB','ZF']if name.startswith('holdout')else ['all']):
  ids=[i for i in B if ga(i,gate)];n=len(ids);y=np.array([w[i]for i in ids]);scores={}
  idx=np.random.default_rng(seed).integers(0,n,(10000,n))
  for m in mods if gate=='all' and name not in ['dev_64_core','midday']else [M]:
   ar=[np.array([float(r['Pred_'+m+'_kg'])for r in ga(i,gate)])for i in ids]
   p=np.array(list(map(np.median,ar)));ape=100*abs(p-y)/y
   base,boot=scores[m]=ag(y,p),ag(y[idx],p[idx])
   rep=[v for v in ar if len(v)>1]
   hit=int(sum(ape<=10));r=dict(cohort=name,gate=gate,model=m,n=n,parent=len(B),K2=len(rep),MAE_g=np.mean(abs(p-y))*1000,MedAPE=np.median(ape),hits=hit,coverage=n/len(B)*100,eval_pct=hit/n*100,all_pct=hit/len(B)*100,relMAD_pct=np.median([100*np.median(abs(v-np.median(v)))/np.median(v)for v in rep]),SD_g=np.median([np.std(v,ddof=1)*1000 for v in rep]))
   for k,t in enumerate(['MAPE','R2','RMSE']):
    r[t]=base[k];r[t+'_lo'],r[t+'_hi']=bounds(boot[k])
   stats.append(r)
   if m!=M:continue
   for i,v,pr,ap in zip(ids,ar,p,ape):
    ind.append(dict(group=name,gate=gate,bird=i,passes=len(v),scale=w[i],pred=pr,APE=ap,signed=pr-w[i],SD_g=np.std(v,ddof=1)*1000 if len(v)>1 else ''))
   if name=='holdout_42_full'and gate=='all':
    for label,sub in [('',ids)]+([(s,[i for i in ids if i not in {r['Goose_ID']for r in sg if r['Seg_Split']in s.split('+')}])for s in ['train','train+valid','train+valid+test']]):
     if label=='train':rng.choice(ape[[bool(ga(i,'MP'))for i in ids]],(10000,32))
     mask=np.isin(ids,sub);aa=ape[mask];e=(p-y)[mask];lo,hi=bounds(rng.choice(aa,(10000,len(sub))).mean(1));over.append(dict(excluded=label or gate,n=len(sub),MAPE=aa.mean(),lo=lo,hi=hi,MAE=np.mean(abs(e)),RMSE=np.mean(e**2)**.5,hits=sum(aa<=10)))
   if name in ['holdout_42_full','holdout_31_primary','dev_169_all'] and gate=='all':
    rnd=np.random.default_rng(seed);bb=[(v,t)for v,t in zip(ar,y)if len(v)>=2]
    one=np.array([[abs(rnd.choice(v)-t)/t*100 for v,t in bb]for _ in range(100)]).mean(0)
    full=np.array([abs(np.median(v)-t)/t*100 for v,t in bb]);delta=full-one
    lo,hi=bounds(delta[np.random.default_rng(seed).integers(0,len(bb),(10000,len(bb)))].mean(1))
    repeat.append(dict(group=name,n=len(bb),one=one.mean(),two=np.mean([abs(np.median(v[:2])-t)/t*100 for v,t in bb]),all_pass=full.mean(),delta=delta.mean(),lo=lo,hi=hi))
  if gate=='all':
   for row in read('Weight/paired_model_differences'):
    if row['Cohort']!=name:continue
    a,b=row['Model_A'],row['Model_B'];rec=dict(group=name,A=a,B=b)
    for j,key in enumerate(['MAPE','R2','RMSE']):
     rec[key]=scores[a][0][j]-scores[b][0][j];rec[key+'_lo'],rec[key+'_hi']=bounds(scores[a][1][j]-scores[b][1][j])
    paired.append(rec)
for i in hold:
 e={r['gate']:r for r in ind if r['group']=='holdout_42_full'and r['bird']==i}
 gates.append(dict(bird=i,passes=len(G[i]),mean_fill=np.mean([float(t['Fill_Fraction'])for t in G[i]]),**{s:e[s]['APE']if s in e else 'excluded'for s in ['all','SB','MP','ZF']}))
for f,l in [('T9_S16',stats),('S14A',paired),('S14BC_S15',ind),('S15AB',gates),('S15C',repeat),('S16_overlap',over)]:save(f,l)
print('Grouped folds and split verified.',[(s,len(U[s]&set(hold)))for s in U])
oof=read('Analysis/oof')
errors={m:np.array([abs(float(x[m])/float(x['weight'])-1)*100 for x in oof])for m in ['V','VA','G','minus','RGB','nested']}
ix=np.random.default_rng(20261216).integers(0,169,(10000,169))
data=[]
for a,b in [('V',''),('VA',''),('minus',''),('G','minus'),('RGB','G'),('RGB','V'),('G','VA'),('nested','')]:
 row=dict(model=a,MAPE=errors[a].mean(),against=b,delta='',lo='',hi='')
 if b:
  v=errors[a]-errors[b];row['delta']=v.mean();row['lo'],row['hi']=bounds(v[ix].mean(axis=1))
 data.append(row)
save('S14D',data)
mid=[]
for r in ind:
 if r['group']=='midday':
  L=G[r['bird']]
  mid.append(dict(**r,median_vol_L=np.median([float(manifest[x['Capture_ID']]['Mesh_Vol_L'])for x in L]),multi=sum(int(x['Table5_Has_MultiCandidate'])for x in L)))
save('S14C',mid)
# S14B central observations for each archived group having repeat passes.
summ=[]
for name in sorted({(x['group'],x['gate'])for x in ind}):
 a=sorted((x['SD_g'],x['bird'])for x in ind if (x['group'],x['gate'])==name and x['passes']>=2)
 if a:
  summ.append(dict(group=name[0],gate=name[1],n=len(a),median_g=np.median([v for v,i in a]),central=' '.join(i for v,i in a[(len(a)-1)//2:len(a)//2+1])))
save('S14B',summ)
