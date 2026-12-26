"""Recompute V25 comparisons. Run from review root with input and output folders."""
import csv,sys,math
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion,distance_transform_edt
from scipy.stats import spearmanr
from collections import Counter,defaultdict
D=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
def read(name):return list(csv.DictReader(open(D/(name+'.csv'),encoding='utf-8-sig')))
def save(name,head,rows):
 with open(out/(name+'.csv'),'w') as f:
  w=csv.writer(f);w.writerow(head.split())
  for row in rows:w.writerow([round(float(i),8) if isinstance(i,(float,np.floating))else i for i in row])
def ci(a):
 a=np.asarray(a);return np.percentile(a[np.random.default_rng(20261219).integers(0,len(a),(10000,len(a)))].mean(1),[2.5,97.5],axis=0)
def mean(a):return np.mean(list(a))
def groups(items,key):
 r=defaultdict(list)
 for x in items:r[key(x)].append(x)
 return r
pred=read('Weight/capture_predictions');b=groups(pred,lambda x:x['Goose_ID']);assert len(b)==211 and len(pred)==520
meta={x['Capture_ID']:x for x in read('Cohort/bird_capture_manifest')};v=read('Masks/view_candidates');vv=groups(v,lambda x:x['capture']);cand={(x['capture'],x['device']):x for x in v}
def cat(c):
 a=vv[c]
 if min(int(x['pixels'])for x in a)==0:return 'Three'
 if max(int(x['candidates'])for x in a)>1:return 'Multiple'
 if any('edge'in x['flags'] for x in a):return 'Edge'
 return 'Single'
assert Counter(map(cat,vv))==dict(Three=1,Multiple=156,Edge=321,Single=42)
weight=lambda x:float(x['Pred_Geom3D_Plus_RGB_kg'])
wgt=lambda x:float(x['Weight_kg'])
G=[];decisions=[]
for k,f in [(1,1),(2,.35)]:
 dif=[];extra=0
 for g,a in b.items():
  if a[0]['Split_Role']=='Development':continue
  a=sorted(a,key=lambda x:x['Capture_ID']);w=wgt(a[0]);p=np.median([weight(t) for t in a]);fill=mean(float(t['Fill_Fraction']) for t in a)
  keep=len(a)>=k and fill<f
  if keep:dif.append([p-w,abs(p/w-1)*100])
  else:extra+=max(1,k-len(a),math.floor(fill*len(a)/f-len(a)+1e-9)+1)
  if f==.35:
   first=next((j for j in range(2,len(a)+1) if mean(float(t['Fill_Fraction']) for t in a[:j])<f),0)
   decisions.append([g,len(a),first,int(keep),w,p,fill])
 x,y=np.array(dif).T;n=len(x);h=sum(y<=10)
 G.append([k,f,n,n/42*100,y.mean(),abs(x).mean(),np.sqrt((x*x).mean()),h,h/n*100,h/42*100,extra])
save('gate','K below_fill n coverage_pct MAPE MAE RMSE hits retained_hit_pct arrival_hit_pct extra_lower_bound',G)
save('replay','goose passes first_eligible final_eligible scale prediction fill',decisions)
print('first2',sum(t[2]==2 for t in decisions),sum(t[2]>0 for t in decisions))
T=read('Rig/frames');hz=[]
for cam,a in groups(T,lambda x:x['camera']).items():
 assert len(a)==520 and all(t['mode']==('PRIMARY' if cam=='38'else 'SECONDARY') for t in a)
 z=[(int(y['index'])-int(x['index']))*1e6/(int(y['us'])-int(x['us']))for x,y in zip(a,a[1:])if 1e5<int(y['us'])-int(x['us'])<3e7 and int(y['index'])>int(x['index'])]
 hz.append([cam,len(z),*np.percentile(z,[25,50,75])])
save('timing','cam intervals q1 median_Hz q3',hz)
save('motion','m_per_s mm_0.595ms mm_1.543ms mm_12.8ms mm_20.3ms',[[s,*[s*t for t in [.595,1.543,12.8,20.3]]]for s in [.25,.5,1.]])
z=np.load(D/'Analysis/dev_features.npz',allow_pickle=False)
names=z['bio_names'].astype(str);X=z['X_bio'].astype(float);assert X.shape==(407,104)
dev={r['cap']:r for r in read('Analysis/dev')};ids=groups(range(407),lambda i:dev[z['caps'][i]]['id'])
A=np.array([np.nanmedian(X[a],axis=0)for a in ids.values()]);y=np.array([float(dev[z['caps'][a[0]]]['weight'])for a in ids.values()])
M=np.where(np.isfinite(A),A,np.nanmedian(A,axis=0));M=(M-M.mean(0))/np.where(M.std(0)>0,M.std(0),1)
sv=np.linalg.svd(M,compute_uv=False)**2;q=sv[sv>1e-10]/sv.sum()
save('dimension','geese features effective_rank PCs_for_95pct',[[len(y),104,np.exp(-sum(q*np.log(q))),np.searchsorted(q.cumsum(),.95)+1]])
E=[]
for j,name in enumerate(names):
 if not(name=='mesh_vol_L' or name.startswith(('core_vol_d','shell_'))):continue
 a=[];f=[]
 for rr in ids.values():
  vals=X[rr,j]
  if len(rr)<2 or not np.all(np.isfinite(vals)) or vals.mean()<=0:continue
  a.append(vals.std(ddof=1)/vals.mean()*100)
  if len(set(cat(str(z['caps'][i])) for i in rr))>1:f.append(a[-1])
 E.append([name,len(a),*np.percentile(a,[25,50,75]),spearmanr(A[:,j],y,nan_policy='omit').statistic,len(f),np.median(f)])
save('erosion','feature n_cv q1 median_cv q3 rho_weight n_mixedflag mixedflag_median_cv',E)
if "--weights" in sys.argv:sys.exit(0)
# Human contour comparison: interior 8-connected boundary, symmetric distance tolerance in RGB pixels
M=[]
for x in read('Masks/teacher'):
 n=x['file'];f=D/'Masks/human'/n
 if not f.exists():continue
 a,c=[np.array(Image.open(q)) for q in (D/'Masks/predictions'/n,f)]
 assert a.shape==c.shape==(1080,1920) and all(np.all((t==0)|(t==255))for t in [a,c])
 a=a>0;c=c>0;u=(a|c).sum();k=(a&c).sum()
 y,xp=np.where(a|c);box=np.s_[max(0,y.min()-4):y.max()+5,max(0,xp.min()-4):xp.max()+5]
 ia,ib=[v[box]^binary_erosion(v[box],np.ones((3,3))) for v in [a,c]]
 r,s=distance_transform_edt(~ia)[ib],distance_transform_edt(~ib)[ia]
 bd=[]
 for t in [1,2,3]:
  h,l=(r<=t).mean(),(s<=t).mean();bd.append(2*h*l/(h+l) if h+l else 0)
 cap,cam=n[:-4].split('__');v0=cand.get((cap,cam))
 M.append([n,x['bird'],cam,int(x['S7B']),int(x['probe_bird']),int(v0['candidates']) if v0 else -1,int('edge' in v0['flags']) if v0 else -1,2*k/(u+k),k/u,k/a.sum(),k/c.sum(),*bd])
assert len(M)==42
save('manual','file bird camera eligible probe_bird candidates edge Dice IoU precision recall BF1 BF2 BF3',M)
A=[t for t in M if t[3]];Q=[t for t in A if not t[4]];assert len(A)==41 and len(Q)==34
ar=lambda a:np.asarray([i[7:]for i in a])
G=[]
for label,a in [('All',M),('Study',A),('NoProbe',Q)]+[(k,[r for r in A if r[2]==k])for k in ['38','D7','49','RF']]+[(label,[r for r in A if r[6]==k])for k,label in enumerate(['ClearEdge','Edge'])]+[(label,[r for r in A if (r[5]>1)==k])for k,label in enumerate(['One','Multi'])]:
 if not a:continue
 birds=groups(a,lambda t:t[1]);G.append([label,len(a),len(birds),*ar(a).mean(0)])
 if label in ['Study','NoProbe']:
  t=np.array([ar(r).mean(0) for r in birds.values()])
  for lab,bv in zip(['Bird','L95','U95'],[t.mean(0),*ci(t)]):G.append([label+lab,len(a),len(t),*bv])
save('mask_summary','group views ids Dice IoU precision recall BF1 BF2 BF3',G)
P=read('Experiments/perturb')
Z=[]
for k,a in groups(P,lambda x:x['noise_px']).items():
 good=[x for x in a if int(x['converged'])]
 Z.append([k,len(good),*[v for key in ['center_mm','rotation_deg','radial_rmse_px']for v in np.percentile([float(x[key])for x in good],[50,95])]])
save('sensitivity','noise n center50 center95 rotation50 rotation95 rms50 rms95',Z)
L=read('Experiments/foreground');assert len(L)==3120
res=[];delta=[]
for support in ['ba','icp']:
 for sess in ['All','morning','afternoon']:
  v=[x for x in L if x['support']==support and (x['session']==sess or sess=='All')]
  ms=groups(v,lambda x:x['method']);raw={}
  for method,a in ms.items():
   assert all(t['median_mm'] for t in a)
   tot=lambda k:sum(int(t[k])for t in a)
   assert tot('sampled_points')==tot('candidates')+tot('occluded')+tot('invalid_or_outside')
   cols='median_mm p95_mm fraction_5mm fraction_10mm fraction_20mm fraction_40mm'.split()
   raw[method]=np.asarray([[float(t[k])for k in cols]for t in a])
   res.append([support,sess,method,len(a),sum(int(t['valid_pairs'])for t in a),tot('candidates')/tot('sampled_points')*100,tot('finite_correspondences')/tot('candidates')*100,*raw[method].mean(0)])
  for method in ['ba','icp']:
   diff=raw['face'][:,:2]-raw[method][:,:2]
   ids=groups(range(len(diff)),lambda i:ms['face'][i]['bird']);B=np.array([diff[j].sum(0)for j in ids.values()]);cnt=np.array([len(j) for j in ids.values()])
   ii=np.random.default_rng(20261219).integers(0,len(ids),(10000,len(ids)))
   low,hi=np.percentile(B[ii].sum(1)/cnt[ii].sum(1)[:,None],[2.5,97.5],axis=0)
   delta.append([support,sess,method,len(ids),*np.stack([diff.mean(0),low,hi],axis=1).ravel(),sum(diff[:,1]<0)])
save('surfaces','support session method n pairs coverage_pct finite_pct median_mm p95_mm f5 f10 f20 f40',res)
save('contrasts','support session comparator birds dMedian low50 hi50 dP95 low95 hi95 nLowerP95',delta)
F=np.load(D/'Analysis/features520.npz')
assert list(F['names'])==list(names)
g=groups(range(520),lambda i:meta[F['caps'][i]]['Stable_Bird_ID'])
assert len(g)==211
outrows=[];cvs={}
for name,*_ in E:
 j=list(names).index(name);cvs[name]={}
 for bird,ix in g.items():
  a=F['X'][ix,j]
  if len(a)>1 and a.mean()>0:cvs[name][bird]=a.std(ddof=1)/a.mean()*100
 v=cvs[name];outrows.append([name,len(v),*np.percentile(list(v.values()),[25,50,75])])
save('all_erosion','feature n p25 p50 p75',outrows)
save('cv_bird','bird '+' '.join(cvs),[[k,*[v.get(k,'')for v in cvs.values()]]for k in cvs['mesh_vol_L']])
D5=np.array([cvs['core_vol_d05'][k]-v for k,v in cvs['mesh_vol_L'].items()]);print('5mm change',np.median(D5),np.percentile(np.median(D5[np.random.default_rng(20261219).integers(0,len(D5),(10000,len(D5)))],axis=1),[2.5,97.5]))
