import numpy as np,csv,json,sys,itertools,hashlib
from PIL import Image
from pathlib import Path
from collections import defaultdict
D=Path(sys.argv[1]).resolve()/'03_Data';B=D/'Matched'
def write(f,h,rows):
 with open(f+'.csv','w')as q:
  w=csv.writer(q);w.writerow(h.split());w.writerows(rows)
def mask():
 a=json.load(open(B/'split18/accepted_labels.json'))
 s=[{x['bird']for x in a if x['split']==k}for k in ['train','valid','test']]
 assert sum(map(len,s))==len(set.union(*s))==116
 test={Path(x['file']).stem+'.png':x['bird']for x in a if x['split']=='test'}
 assert test=={x['file']:x['bird']for x in csv.DictReader(open(D/'Results/manual.csv')) if x['eligible']=='1'}
 by=defaultdict(list);rows=[]
 for f,g in sorted(test.items()):
  p,h=[np.array(Image.open(x/f))>0 for x in [B/'split18/pred',D/'Masks/human']]
  assert p.shape==h.shape==(1080,1920)
  k=(p&h).sum();m=[2*k/(p.sum()+h.sum()),k/(p|h).sum()]
  rows.append([f,g,p.sum(),h.sum(),*m]);by[g].append(m)
 write('manual41','file bird prediction_pixels reference_pixels Dice IoU',rows)
 birds=np.array([np.mean(v,0)for v in by.values()])
 print('views',len(rows),np.mean([r[4:]for r in rows],0),'birds',len(by),birds.mean(0))
 write('by_bird','bird Dice IoU',[[g,*b]for g,b in zip(by,birds)])
def pose():
 names=(B/'caps').read_text().splitlines()
 assert len(set(names))==len(names)==519
 cam=['38','49','D7','RF']
 ref={s:{r['device']:np.linalg.inv(r['T_wc'])for r in json.load(open(D/'Rig'/(s+'.json')))['cameras']}for s in ['morning','afternoon']}
 sessions={x['capture']:x['session']for x in csv.DictReader(open(D/'Experiments/session_check.csv'))}
 rows=[];digest={}
 for m in ['mast3r','shared_vggt']:
  err=[]
  for n in names:
   q=json.load(open(B/m/(n+'.json')));assert digest.setdefault(n,q['pixels'])==q['pixels']
   p={d:np.vstack([x,[0,0,0,1]])for d,x in zip(cam,q['poses'])}
   for i,j in itertools.combinations(['38','D7','49','RF'],2):
    u,v=[x[j]@np.linalg.inv(x[i]) for x in [ref[sessions[n]],p]]
    a,b=[x[:3,3]/np.linalg.norm(x[:3,3])for x in [u,v]]
    rot,direction=np.degrees(np.arccos(np.clip([(np.trace(u[:3,:3]@v[:3,:3].T)-1)/2,a@b],-1,1)))
    err.append([rot,direction]);rows.append([m,n,i,j,rot,direction])
  assert len(err)==3114 and np.isfinite(err).all()
  print(m,len(err),'mean',np.mean(err,0),'median',np.median(err,0),'p95',np.percentile(err,95,axis=0))
 write('pairs31','model capture camera_a camera_b rotation_deg translation_direction_deg',rows)
if sys.argv[2]=='mask':mask()
else:pose()
