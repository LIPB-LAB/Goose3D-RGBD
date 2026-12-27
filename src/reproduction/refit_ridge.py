"""Refit S13/B/C & S14D with fixed development partitions.
python 04_Code/refit_ridge.py 03_Data output_dir
ridge_folds.csv is the frozen input in 03_Data/Analysis. Inner -1 = outer test.
"""
import csv,sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler,RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
threadpool_limits(1)
root,out=map(Path,sys.argv[1:3])
out.mkdir(exist_ok=True,parents=True)
data=root/'Analysis'
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,header,rows):
 with (out/name).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(header);w.writerows(rows)
labels={r['cap']:(r['id'],float(r['weight'])) for r in read(data/'dev.csv')}
z=np.load(data/'dev_features.npz',allow_pickle=True)
assert set(labels)==set(z['caps']) and len(labels)==407 and (z['splits']=='dev').all()
gid,y=map(np.array,zip(*(labels[c] for c in z['caps'])))
assert np.allclose(z['ys'],y,atol=.00006)
old=z['gids'].astype(str);u=np.unique(old);assert len(u)==169
Y=np.array([y[old==g][0] for g in u]);G=np.array([gid[old==g][0] for g in u]);assert len(set(G))==169
assert all((y[old==g]==Y[i]).all() and (gid[old==g]==G[i]).all() for i,g in enumerate(u))
X=z['X_bio'].astype(float);names=list(z['bio_names']);assert names[0]=='mesh_vol_L' and names[4]=='surface_area_m2'
agg=np.array([np.median(X[old==g],axis=0) for g in u])
core=[j for j,t in enumerate(names) if t.startswith('core_vol_d')]
remove=[j for j,t in enumerate(names) if any(k in t for k in ['core','shell','peeled'])]
groups={'V':[0],'VA':[0,4],'minus':[j for j in range(104) if j not in remove],'G':list(range(104)),'RGB':list(range(104))}
groups.update({names[j]:[j] for j in core})
table=read(root/'Geometry/table_s_104d_features_complete.csv')
assert len(table)==len(names)==104
for r,t,x in zip(table,names,agg.T):
 assert r['Feature_Name']==t
 if np.std(x)>1e-8:r['Dev169_Pearson_r']=round(float(np.corrcoef(x,Y)[0,1]),4)
save('table_s_104d_features_complete.csv',table[0].keys(),[r.values() for r in table])
save('S13C_rho.csv',['feature','rho'],[(names[j],spearmanr(agg[:,j],Y).statistic) for j in [0,*core,53,54,55]])
print('Core intercorrelation',np.median(np.abs(spearmanr(agg[:,core]).statistic[np.triu_indices(len(core),1)])))
fold=read(data/'ridge_folds.csv')
assert [r['goose'] for r in fold]==list(G)
F=np.array([int(r['outer']) for r in fold]);assert set(F)==set(range(5))
def pred(a,c,models):
 tr=np.isin(old,u[a]);te=np.isin(old,u[c]);w=np.array([1/(old==g).sum() for g in old[tr]]);w/=w.mean()
 rgb=[]
 for name,n in [('dino_all',16),('rn_all',10),('col_all',0)]:
  t=z[name].astype(float);t=StandardScaler().fit(t[tr]).transform(t)
  if n:t=PCA(n_components=n,svd_solver='full').fit(t[tr]).transform(t)
  rgb.append(t)
 result={}
 for name,ix in groups.items():
  als=[al for k,al in models if k==name]
  if not als:continue
  x=X[:,ix] if name!='RGB' else np.column_stack([X]+rgb)
  x=SimpleImputer(strategy='median').fit(x[tr]).transform(x)
  x=RobustScaler().fit(x[tr]).transform(x).clip(-6,6)
  for al in als:
   p=np.exp(Ridge(alpha=al).fit(x[tr],np.log(y[tr]),sample_weight=w).predict(x[te]))
   result[name,al]=np.array([np.median(p[old[te]==g]) for g in u[c]])
 return result
P={k:np.zeros(169) for k in [*groups,'nested']}
records=[]
for i in range(5):
 a=np.flatnonzero(F!=i);c=np.flatnonzero(F==i)
 inner=np.array([int(r[f'inner_{i}']) for r in fold])
 assert set(inner[a])=={0,1,2} and (inner[c]==-1).all()
 score={(k,al):[] for al in [0.1,1,10,100] for k in ['G','RGB']}
 for j in range(3):
  aa=a[inner[a]!=j];cc=a[inner[a]==j]
  d=pred(aa,cc,score)
  for key in score:score[key].append(abs(d[key]/Y[cc]-1)*100)
 means={key:np.mean(np.concatenate(v)) for key,v in score.items()}
 best=min(means,key=means.get)
 print('outer fold',i,'selected',best)
 for key,v in score.items():records.append([i,*key,*map(np.mean,v),means[key],int(key==best)])
 d=pred(a,c,[(k,1) for k in groups]+[best])
 for k in groups:P[k][c]=d[k,1]
 P['nested'][c]=d[best]
save('ridge_search.csv',['outer','model','alpha','inner0_MAPE','inner1_MAPE','inner2_MAPE','pooled_MAPE','selected'],records)
save('oof.csv',['goose','weight','fold',*P],zip(G,Y,F.astype(float),*P.values()))
A={k:100*abs(v/Y-1) for k,v in P.items()}
save('S13B.csv',['feature','MAPE'],[(k,v.mean()) for k,v in A.items() if k.startswith('core')])
idx=np.random.default_rng(20261216).integers(0,169,(10000,169))
rows=[]
for k,j in [('V',''),('VA',''),('minus',''),('G','minus'),('RGB','G'),('RGB','V'),('G','VA'),('nested','')]:
 vals=['']*3
 if j:
  d=A[k]-A[j];vals=[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5])]
 rows.append([k,A[k].mean(),j,*vals])
save('S14D.csv',['model','MAPE','against','delta','lo','hi'],rows)
