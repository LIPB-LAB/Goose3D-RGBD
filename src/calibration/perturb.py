import os,sys,json,csv
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from multiprocessing import Pool
ROOT=Path(os.environ['C'])
from calibration import FaceRigBA
import yaml
def read_json(path): return json.loads(path.read_text())
def tag_corner_world_points(tag_cfg):
    s = tag_cfg["size"]
    T = np.array(tag_cfg["T_world_tag"], dtype=np.float64)
    corners_local = np.array([
        [-s / 2, -s / 2, 0.0, 1.0],
        [ s / 2, -s / 2, 0.0, 1.0],
        [ s / 2,  s / 2, 0.0, 1.0],
        [-s / 2,  s / 2, 0.0, 1.0],
    ]).T
    return (T @ corners_local)[:3].T


def build_world_corners_map(markers):
    m = {}
    for tag_cfg in markers["tags"]:
        tid = tag_cfg["id"]
        m[tid] = {
            "corners": tag_corner_world_points(tag_cfg),
            "T_world_tag": np.array(tag_cfg["T_world_tag"], dtype=np.float64),
            "face": tag_cfg.get("face", "unknown"),
            "size": tag_cfg["size"],
        }
    return m

def source_bundle(bundle_dir, markers):
    report = read_json(bundle_dir / "cube_many_report.json")
    records = [json.loads(l) for l in (bundle_dir / "detections.jsonl").read_text().splitlines() if l.strip()]
    model = build_world_corners_map(yaml.safe_load(markers.read_text()))
    poses = read_json(bundle_dir / "poses_cube_many.json")
    intr = yaml.safe_load((bundle_dir / "intrinsics_1280x720_ba.yaml").read_text())["cameras"]
    return report, records, model, poses, intr

source=ROOT/'work/calibration/cube_1502_1503_joint'
report,records,model,poses,intr=source_bundle(source,ROOT/'config/markers_line1_40cm_cube.yaml')
training=dict(train_captures=[r['name'] for r in report['captures']],
    intrinsics={d:[intr[d][k] for k in ['fx','fy','cx','cy']]+list(intr[d]['distortion']['coeffs'][:2])+[0,0,0] for d in poses if d in ['38','D7','49','RF']},
    T_cam_rig={d:poses[d]['T_cw'] for d in ['38','D7','49','RF']},
    cube_T_rig={r['name']:r['cube_T_rig'] for r in report['captures']})
if len(training['train_captures'])!=2:raise RuntimeError('expected the selected afternoon two captures')
def solve(p):
 return least_squares(p.residual,p.x0,jac=p.jacobian,bounds=p.bounds,x_scale='jac',loss='soft_l1',f_scale=1.5,method='trf',tr_solver='exact',max_nfev=1000)
def rig(p,r):
 t=p.export(r.x,training)['T_cam_rig']
 return [np.linalg.inv(t[d]) for d in ('D7','49','RF')]
p=FaceRigBA(records,model,training);base=solve(p);ref=rig(p,base)
def run(pair):
 sd,i=pair;q=FaceRigBA(records,model,training);rng=np.random.default_rng(251000+i)
 for _,_,_,b in q.frames:b+=rng.normal(0,sd,size=b.shape)
 r=solve(q);rr=rig(q,r);dists=[np.linalg.norm(a[:3,3]-b[:3,3])*1000 for a,b in zip(rr,ref)]
 angles=[np.rad2deg(Rotation.from_matrix(a[:3,:3]@b[:3,:3].T).magnitude()) for a,b in zip(rr,ref)]
 return [sd,i,int(r.success),r.nfev,*dists,*angles,np.median(dists),np.median(angles),np.sqrt(np.sum(r.fun[:2032]**2)/1016)]
if __name__=='__main__':
 with open('results/jacobian.csv','w')as f:
  w=csv.writer(f);w.writerow(['prior','rows','parameters','rank','scaled_condition','min_singular','max_singular'])
  for inc in [0,1]:
   j=p.jacobian(base.x)[:2032+inc*24];j=j/np.linalg.norm(j,axis=0);sv=np.linalg.svd(j,compute_uv=False);w.writerow([inc,*j.shape,np.linalg.matrix_rank(j),sv[0]/sv[-1],sv[-1],sv[0]])
 print(base.nfev,base.success,flush=True)
 with Pool(4)as pool,open('results/perturb.csv','w')as f:
  w=csv.writer(f);w.writerow('noise_px trial converged nfev D7_mm 49_mm RF_mm D7_deg 49_deg RF_deg center_mm rotation_deg radial_rmse_px'.split())
  for x in pool.imap(run,[(s,i)for s in [.25,.5,1.] for i in range(100)]):w.writerow(x);f.flush()
