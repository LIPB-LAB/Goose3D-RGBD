import sys,os,json,csv,hashlib
from pathlib import Path
from multiprocessing import Pool
C=Path(os.environ['C']);sys.path.insert(0,str(C/'scripts'))
import evaluate_surface_consistency_v2 as v
import cv2,numpy as np
root=Path(os.environ['P']);S=Path(os.environ['S'])
read=lambda f:json.loads(f.read_text())
sf=C/'surface_reference'
models={g:read(sf/'face_calibrations'/g/'training_bundle.json')for g in ['morning','afternoon']}
ids={r['Capture_ID']:r['Goose_ID'] for r in csv.DictReader(open(os.environ['O']+'/03_Data/Weight/capture_predictions.csv'))}
def run(row):
 g=row['group'];face=models[g];name=row['capture'];frames={}
 for dev,f in row['frames'].items():
  path=root/'01_Raw_RGBD'/f['depth']; assert hashlib.sha256(path.read_bytes()).hexdigest()==f['depth_sha256']
  depth=cv2.imread(str(path),-1)*.001
  m=cv2.imread(str(S/'masks'/name/dev/'mask.png'),0)
  mask=cv2.resize(m,(640,360),interpolation=cv2.INTER_NEAREST)>0
  k=dict(f['intrinsics']);bk=dict(zip(['fx','fy','cx','cy'],face['intrinsics'][dev][:4]))
  for a in bk:k[a]*=640/k['width'];bk[a]*=1/3 if g=='morning' else 1
  safe=v.safe_surface(depth,mask);pts,uv=v.sample_points(depth,safe,k)
  z=pts[:,2];fp=np.column_stack(((uv[:,0]-bk['cx'])*z/bk['fx'],(uv[:,1]-bk['cy'])*z/bk['fy'],z))
  frames[dev]=dict(pixels=uv,depth=depth,k=k,safe=safe,points=pts,face_points=fp)
 poses={k:{d:np.asarray(row[k][d]) for d in v.DEVICES}for k in ('ba','icp')}
 poses['face']={d:np.linalg.inv(face['T_cam_rig'][d])for d in v.DEVICES}
 dirs,_,caps,*_=v.evaluate_geometry(frames,poses)
 for x in caps:
  x.update(capture=name,bird=ids[name],session=g)
  for key in ['sampled_points','occluded','invalid_or_outside']:x[key]=sum(t[key] for t in dirs if t['support']==x['support'] and t['method']==x['method'])
 return caps
if __name__=='__main__':
 rows=[x for x in read(sf/'input_535.json')['captures']if x['capture']in ids];assert len(rows)==520
 with Pool(4)as pool,open('results/foreground.csv','w')as f:
  for j,a in enumerate(pool.imap(run,rows)):
   if j==0:w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader()
   w.writerows(a)
   if j%50==0:print(j,flush=True)
