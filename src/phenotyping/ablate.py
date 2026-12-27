import csv,sys,numpy as np
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler,RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from scipy.stats import spearmanr
from collections import Counter
base=Path(sys.argv[2])
labels={r['cap']:(r['id'],float(r['weight'])) for r in csv.DictReader(open(base/'dev.csv'))}
z=np.load(sys.argv[1],allow_pickle=True)
b=np.array([str(x) in labels for x in z['caps']])
assert b.sum()==407 and np.all(b==(z['splits']=='dev'))
gid,y=zip(*(labels[str(c)] for c in z['caps'][b]));gid=np.array(gid);y=np.array(y)
assert np.allclose(z['ys'][b],y,atol=.00006)
old=z['gids'][b].astype(str);u=np.unique(old);assert len(u)==169
Y=np.array([y[old==g][0] for g in u]);G=np.array([gid[old==g][0] for g in u]);assert len(set(G))==169
X=z['X_bio'][b].astype(float);names=list(z['bio_names']);assert names[0]=='mesh_vol_L' and names[4]=='surface_area_m2'
agg=np.array([np.median(X[old==g],axis=0) for g in u])
core=[j for j,t in enumerate(names) if t.startswith('core_vol_d')]
remove=[j for j,t in enumerate(names) if any(k in t for k in ['core','shell','peeled'])]
print('excluded',len(remove),'core levels',[names[i] for i in core])
print('correlation',np.nanmedian(np.abs(spearmanr(agg[:,core]).statistic[np.triu_indices(len(core),1)])))
groups={'V':[0],'VA':[0,4],'minus':[j for j in range(104) if j not in remove],'G':list(range(104)),'RGB':list(range(104))}
groups.update({names[j]:[j] for j in core})
def splits(I,k,seed):
 q=np.argsort(np.argsort(Y[I]))*5//len(I)
 for a,c in StratifiedKFold(k,shuffle=True,random_state=seed).split(I,q):yield I[a],I[c]
def pred(a,c,al):
 tr=np.isin(old,u[a]);te=np.isin(old,u[c]);w=np.array([1/(old==g).sum() for g in old[tr]]);w/=w.mean()
 rgb=[]
 for name,n in [('dino_all',16),('rn_all',10),('col_all',0)]:
  t=z[name][b].astype(float);h=StandardScaler().fit(t[tr]);t=h.transform(t)
  if n:t=PCA(n_components=n,svd_solver='full').fit(t[tr]).transform(t)
  rgb.append(t)
 out={}
 for name,ix in groups.items():
  if al!=1 and name not in ['G','RGB']:continue
  x=X[:,ix] if name!='RGB' else np.column_stack([X]+rgb)
  x=SimpleImputer(strategy='median').fit(x[tr]).transform(x)
  x=RobustScaler().fit(x[tr]).transform(x).clip(-6,6)
  p=np.exp(Ridge(alpha=al).fit(x[tr],np.log(y[tr]),sample_weight=w).predict(x[te]))
  out[name]=np.array([np.median(p[old[te]==g]) for g in u[c]])
 return out
P={k:np.zeros(169) for k in [*groups,'nested']};F=np.zeros(169)
for i,(a,c) in enumerate(splits(np.arange(169),5,2026)):
 F[c]=i
 score={}
 for al in [0.1,1,10,100]:
  for aa,cc in splits(a,3,2100+i):
   d=pred(aa,cc,al)
   for k in ['G','RGB']:score.setdefault((k,al),[]).extend(abs(d[k]/Y[cc]-1))
 k,al=min(score,key=lambda a:np.mean(score[a]))
 print('inner choice',i,k,al)
 for n,x in pred(a,c,1).items():P[n][c]=x
 P['nested'][c]=pred(a,c,al)[k]
with open(sys.argv[3],'x') as f:
 w=csv.writer(f);w.writerow(['goose','weight','fold',*P]);w.writerows(zip(G,Y,F,*P.values()))
A={k:100*abs(v/Y-1) for k,v in P.items()}
for k,v in A.items():print(k,round(v.mean(),4))
idx=np.random.default_rng(20261216).integers(0,169,(10000,169))
for k,j in [('G','minus'),('RGB','G'),('RGB','V'),('G','VA')]:
 d=A[k]-A[j];print(k,j,d.mean(),np.percentile(d[idx].mean(1),[2.5,97.5]))
