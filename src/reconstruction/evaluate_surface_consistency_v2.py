"""Immutable-input, mask-gated, paired BA/ICP surface consistency evaluation."""
import argparse
import concurrent.futures as futures
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import signal
import time
import traceback

import cv2
import numpy as np
import yaml
from scipy.spatial import cKDTree
cv2.setNumThreads(1)

DEVICES = ['38', 'D7', '49', 'RF']
PAIRS = list(itertools.combinations(DEVICES, 2))
VERSION = 'surface-535-v2-upright-face'
PARAMS = dict(version=VERSION, voxel_m=.005, min_depth_m=.15, max_depth_m=4.5,
              occlusion_m=.04, discontinuity_m=.04, thresholds_mm=[5, 10, 20, 40],
              edge_pixels=1, slice_thickness_m=.01, min_slice_points=20)


def readj(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def writej(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(p)


def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def read_image(p, flags=cv2.IMREAD_UNCHANGED):
    a = cv2.imdecode(np.fromfile(str(p), np.uint8), flags)
    if a is None: raise ValueError('cannot decode image: ' + str(p))
    return a


def matrix(value):
    a = np.asarray(value, float)
    if a.shape != (4, 4) or not np.isfinite(a).all() or not np.allclose(a[3], [0, 0, 0, 1]):
        raise ValueError('invalid pose matrix')
    if not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(a[:3, :3]), 1, atol=1e-5):
        raise ValueError('non-rigid pose')
    return a


def prepare(args):
    source = readj(args.cohort)
    captures = source['captures']
    names = [r['capture'] for r in captures]
    if len(names) != 535 or len(set(names)) != 535: raise ValueError('expected 535 unique captures')
    project = Path(args.project_root).resolve(); root = Path(args.raw_root).resolve()
    batch = Path(args.cloud_root).resolve()
    groups = readj(args.groups) if args.groups else {
        'split_capture': os.environ['SPLIT_CAPTURE'],
        'morning': 'cube_many', 'afternoon': 'cube_1502_1503_joint'}
    result = []; mask_rows = []
    for name in sorted(names):
        group = 'morning' if name < groups['split_capture'] else 'afternoon'
        calibration = groups[group]; c = project / 'work/calibration' / calibration
        poses_path = c / 'poses_40cm_cube_ba.json'
        intr_path = c / ('intrinsics_640x360_ba.yaml' if group == 'afternoon' else 'intrinsics_1280x720_ba.yaml')
        poses = readj(poses_path); intr = yaml.safe_load(intr_path.read_text())
        folder = batch / name / 'fusion'
        raw_report = folder / 'unfiltered_cloud_report.json'
        icp_report = folder / 'unmasked_icp_report.json'
        icp_poses = folder / 'goose_cube_many_unmasked_icp_poses.json'
        if not icp_poses.exists() and args.icp_supplement:
            supplement = Path(args.icp_supplement) / name / 'fusion'
            if (supplement / 'goose_cube_many_unmasked_icp_poses.json').exists():
                icp_report = supplement / 'unmasked_icp_report.json'
                icp_poses = supplement / 'goose_cube_many_unmasked_icp_poses.json'
        r = dict(capture=name, group=group, calibration=calibration, frames={}, ba={}, icp={},
                 icp_decisions={}, preparation_errors=[], provenance={})
        for p in [poses_path, intr_path, raw_report, icp_report, icp_poses]:
            if p.exists(): r['provenance'][str(p)] = digest(p)
        for p in [raw_report, icp_report]:
            if p.exists():
                report = readj(p)
                for key in ['poses', 'intrinsics']:
                    if report.get(key) and Path(report[key]).parent.name != calibration:
                        r['preparation_errors'].append('time/calibration conflict: ' + str(p))
        final = readj(icp_poses) if icp_poses.exists() else {}
        decisions = {d['device']: d for d in readj(icp_report).get('icp', [])} if icp_report.exists() else {}
        for dev in DEVICES:
            k = intr.get('cameras', {}).get(dev)
            if not k: raise ValueError('missing per-device intrinsics ' + dev)
            r['ba'][dev] = matrix(poses[dev]['T_wc']).tolist()
            r['frames'][dev] = {'intrinsics': {x: k[x] for x in ['fx','fy','cx','cy','width','height']}}
            d = root / name / dev
            for kind, pattern in [('rgb', '*_color.jpg'), ('depth', '*depth*16bit*.png'), ('metadata', 'meta.txt')]:
                matches = sorted(d.glob(pattern))
                if len(matches) != 1:
                    r['preparation_errors'].append(f'{dev}: {kind} expected one input, found {len(matches)}')
                else:
                    r['frames'][dev][kind] = matches[0].relative_to(root).as_posix()
                    r['frames'][dev][kind + '_sha256'] = digest(matches[0])
            decision = decisions.get(dev, {'device': dev, 'accepted': False, 'reason': 'reference_camera' if dev == '38' else 'missing_icp_report'})
            r['icp_decisions'][dev] = decision
            if dev in final:
                t = matrix(final[dev]['T_wc'])
                if not decision.get('accepted') and not np.allclose(t, r['ba'][dev], atol=1e-7):
                    r['preparation_errors'].append(dev + ': rejected ICP pose differs from BA')
                r['icp'][dev] = t.tolist()
            else: r['preparation_errors'].append(dev + ': missing historical final ICP pose')
            mask_rows.append(dict(capture=name, device=dev, path=None, coordinates=None, alignment=None))
        result.append(r)
    counts = {g: sum(r['group'] == g for r in result) for g in ['morning','afternoon']}
    if counts != {'morning':386, 'afternoon':149}: raise ValueError('unexpected time groups: ' + str(counts))
    out = Path(args.output)
    manifest = dict(version=VERSION, groups=groups, counts=counts, captures=result)
    if (out / 'manifest.json').exists() and readj(out / 'manifest.json') != manifest:
        raise ValueError('frozen manifest differs; select a new output directory')
    writej(out / 'manifest.json', manifest)
    template = out / 'masks.template.json'
    if not template.exists(): writej(template, {'masks': mask_rows})
    writej(out / 'parameters.json', PARAMS)
    print('Prepared 535 captures:', counts, flush=True)


def safe_surface(depth, mask):
    valid = mask & np.isfinite(depth) & (depth > PARAMS['min_depth_m']) & (depth < PARAMS['max_depth_m'])
    eroded = cv2.erode(valid.astype(np.uint8), np.ones((3,3),np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    lo = cv2.erode(depth.astype(np.float32), np.ones((3,3),np.uint8))
    hi = cv2.dilate(depth.astype(np.float32), np.ones((3,3),np.uint8))
    return eroded & ((hi - lo) <= PARAMS['discontinuity_m'])


def sample_points(depth, safe, k):
    y, x = np.where(safe); z = depth[y, x]
    p = np.column_stack(((x-k['cx'])*z/k['fx'], (y-k['cy'])*z/k['fy'], z))
    _, ix = np.unique(np.floor(p / PARAMS['voxel_m']).astype(np.int64), axis=0, return_index=True)
    ix = np.sort(ix)
    return p[ix], np.column_stack((x[ix],y[ix]))


def transform(p, t):
    return p @ t[:3,:3].T + t[:3,3]


def candidates(p, source_t, target_t, k, depth, safe):
    q = transform(transform(p, source_t), np.linalg.inv(target_t))
    z = q[:,2]; finite = np.isfinite(q).all(axis=1) & (z > 0)
    uv = np.zeros((len(q),2), np.int64)
    uv[finite] = np.floor(np.column_stack((q[finite,0]/z[finite]*k['fx']+k['cx'], q[finite,1]/z[finite]*k['fy']+k['cy'])) + .5).astype(np.int64)
    h,w = depth.shape
    inside = finite & (uv[:,0]>=0) & (uv[:,0]<w) & (uv[:,1]>=0) & (uv[:,1]<h)
    state = np.full(len(p), 1, np.uint8) # 1: outside/invalid; 2: occluded; 0: candidate
    i = np.flatnonzero(inside); x,y = uv[i].T
    usable = safe[y,x]; i = i[usable]; x,y = uv[i].T
    occluded = z[i] > depth[y,x] + PARAMS['occlusion_m']
    state[i] = np.where(occluded, 2, 0)
    return state


def distances(a, b):
    if len(a) == 0: return np.empty(0)
    if len(b) == 0: return np.full(len(a), np.inf)
    return cKDTree(b).query(a, workers=1)[0] * 1000


def stats(d):
    d = np.asarray(d); finite = d[np.isfinite(d)]
    r = dict(candidates=len(d), finite_correspondences=len(finite), missing_correspondences=int(len(d)-len(finite)),
             median_mm=float(np.median(finite)) if len(finite) else None,
             p95_mm=float(np.percentile(finite,95)) if len(finite) else None)
    for t in PARAMS['thresholds_mm']:
        r[f'fraction_{t}mm'] = float(np.count_nonzero(d <= t)/len(d)) if len(d) else None
    return r


def csvout(path, rows):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r)) or ['capture','status']
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    tmp.replace(path)


def resolve_file(relative, roots):
    for root in roots:
        p = Path(root) / relative
        if p.is_file(): return p
    raise FileNotFoundError(relative)


def load_inputs(row, roots, masks, mask_base, scope="goose"):
    frames = {}; missing=[]; files={}; errors=[]
    for dev in DEVICES:
        f=row['frames'][dev]; local={}
        for kind in ['depth','rgb','metadata']:
            try:
                p=resolve_file(f[kind],roots); h=digest(p);files[str(p)]=h
                if h != f[kind+'_sha256']: raise ValueError('source hash changed: '+str(p))
                local[kind]=p
            except Exception as e: errors.append(f'{dev}: {e}')
        if 'depth' not in local or 'rgb' not in local or 'metadata' not in local:continue
        dep=read_image(local['depth'])
        if dep.ndim!=2 or dep.dtype!=np.uint16:errors.append(dev+': not single-channel uint16 depth');continue
        meta=dict(line.split('=',1) for line in local['metadata'].read_text().splitlines() if '=' in line)
        if 'depth_scale_mm' not in meta:errors.append(dev+': missing depth unit');continue
        scale=float(meta['depth_scale_mm'])/1000
        if not np.isfinite(scale) or scale<=0:errors.append(dev+': invalid depth scale');continue
        rgb=read_image(local['rgb'],cv2.IMREAD_COLOR)
        mask = None
        if scope == 'goose':
            entry=masks.get((row['capture'],dev))
            if not entry or not entry.get('path'):missing.append(dev+': mask not supplied');continue
            p=Path(entry['path']);p=p if p.is_absolute() else mask_base/p
            if not p.is_file():missing.append(dev+': mask missing '+str(p));continue
            files[str(p)]=digest(p);mask=read_image(p)
            if mask.ndim!=2 or not np.isin(mask,[0,1,255]).all():errors.append(dev+': mask must be single-channel binary 0/1/255');continue
            coord=entry.get('coordinates')
            if entry.get('alignment')!='rgb_aligned':errors.append(dev+': alignment must explicitly declare rgb_aligned');continue
            expected=dep.shape if coord=='depth' else rgb.shape[:2] if coord=='rgb' else None
            if expected is None or mask.shape!=expected:errors.append(dev+': mask coordinate/size mismatch');continue
            if not mask.any():errors.append(dev+': empty mask');continue
            if coord=='rgb':mask=cv2.resize(mask,(dep.shape[1],dep.shape[0]),interpolation=cv2.INTER_NEAREST)
        k=dict(f['intrinsics']);sx=dep.shape[1]/k['width'];sy=dep.shape[0]/k['height']
        for key,s in [('fx',sx),('cx',sx),('fy',sy),('cy',sy)]:k[key]*=s
        if not all(np.isfinite(k[key]) for key in ['fx','fy','cx','cy']) or min(k['fx'],k['fy'])<=0:errors.append(dev+': invalid intrinsics');continue
        depth=dep.astype(float)*scale;safe=safe_surface(depth,mask>0 if mask is not None else np.ones(dep.shape,bool));points,pixels=sample_points(depth,safe,k)
        if not len(points):errors.append(dev+': no safe foreground points');continue
        frames[dev]=dict(depth=depth,safe=safe,k=k,points=points,pixels=pixels,rgb=rgb,mask=mask,scope=scope)
    return frames,missing,errors,files


def display_coordinates(points):
    # Camera 38 OpenCV: X right, Y down, Z forward. Display: X right, Z forward, -Y up.
    return np.asarray(points)[:, [0, 2, 1]] * [1, 1, -1]


def plot_capture(folder, frames, clouds, heat, states, labels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    colors=['tab:red','tab:green','tab:blue','tab:orange']
    base=np.concatenate(list(clouds['ba'].values()));center=base.mean(axis=0)
    _,_,axes=np.linalg.svd(base-center,full_matrices=False)
    for v in axes:
        if v[np.argmax(abs(v))]<0:v*=-1
    projected={m:{d:(p-center)@axes.T for d,p in v.items()} for m,v in clouds.items()}
    allp=np.concatenate([p for c in projected.values() for p in c.values()]);lo=allp.min(axis=0);hi=allp.max(axis=0)
    flat=(hi-lo)<.001;lo[flat]-=.005;hi[flat]+=.005
    methods=list(clouds)
    center_rig=np.asarray(frames[DEVICES[0]].get('view_center',np.median(base,axis=0)))
    half=np.asarray(frames[DEVICES[0]].get('view_half_size',[.75,.8,.6]))
    display_center=display_coordinates(center_rig[None])[0]
    display_half=half[[0,2,1]]
    lower=display_center-display_half;upper=display_center+display_half
    base_window=base[(abs(base[:,0]-center_rig[0])<=half[0]) & (abs(base[:,2]-center_rig[2])<=half[2])]
    heights=-base_window[:,1];floor_candidates=heights[(heights<display_center[2]-.15) & (heights>display_center[2]-.9)]
    floor_estimated=len(floor_candidates)>=100
    if floor_estimated:
        bins=np.arange(display_center[2]-.9,display_center[2]-.15+.01,.01)
        counts,edges=np.histogram(floor_candidates,bins);idx=int(np.argmax(counts))
        cluster=floor_candidates[(floor_candidates>=edges[idx]-.025)&(floor_candidates<=edges[idx+1]+.025)]
        ground=float(np.median(cluster))
        lower[2]=ground-.09;upper[2]=ground+1.01
    else:ground=None
    shown={m:{d:display_coordinates(p) for d,p in v.items()} for m,v in clouds.items()}
    fig,axs=plt.subplots(len(methods),3,figsize=(18,4.5*len(methods)),squeeze=False)
    view_counts={}
    for j,m in enumerate(methods):
        view_counts[m]={}
        for d,col in zip(DEVICES,colors):
            original=clouds[m][d]
            qall=shown[m][d]
            keep=np.all((qall>=lower)&(qall<=upper),axis=1)
            q=shown[m][d][keep];view_counts[m][d]=dict(displayed=int(keep.sum()),total=len(keep))
            step=max(1,len(q)//18000);q=q[::step]
            axs[j,0].scatter(q[:,0],q[:,2],s=.7,c=col,label=d)
            axs[j,1].scatter(q[:,1],q[:,2],s=.7,c=col,label=d)
            axs[j,2].scatter(-q[:,1],q[:,2],s=.7,c=col,label=d)
        for k,ax in enumerate(axs[j]):
            xlim=(lower[0],upper[0]) if k==0 else (lower[1],upper[1]) if k==1 else (-upper[1],-lower[1])
            ax.set(xlim=xlim,ylim=(lower[2],upper[2]),ylabel='-Y up (m)',
                xlabel=['X right (m)','Z forward (m)','-Z forward (m)'][k],
                title=m.upper()+' '+['FRONT / camera-38 upright','SIDE from +X / Z right','SIDE from -X / Z left'][k])
            ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.2)
        axs[j,0].legend(markerscale=4,loc='upper left',fontsize=8)
    fig.suptitle(folder.name+'; acquisition-volume view only; all-scene metrics unchanged')
    fig.tight_layout();fig.savefig(folder/'camera_overlay.png',dpi=140);plt.close(fig)
    writej(folder/'render_view.json',dict(frame='camera38 X right, Y down, Z forward',center_rig_m=center_rig.tolist(),half_size_m=half.tolist(),counts=view_counts,only_display_crop=True,metrics_crop=False,display_lower_m=lower.tolist(),display_upper_m=upper.tolist(),ground_height_display_m=ground,ground_estimated=floor_estimated,ground_method='BA shared horizontal-volume lower-height histogram mode'))
    # Retain a full-scene upright 3D and frontal overview, independently of the enlarged side views.
    all_display=np.concatenate([p for v in shown.values() for p in v.values()])
    lo3=all_display.min(axis=0);hi3=all_display.max(axis=0);flat=(hi3-lo3)<.001;lo3[flat]-=.005;hi3[flat]+=.005
    fig=plt.figure(figsize=(18,10))
    for j,m in enumerate(methods):
        ax=fig.add_subplot(2,len(methods),j+1,projection='3d')
        front=fig.add_subplot(2,len(methods),len(methods)+j+1)
        for d,col in zip(DEVICES,colors):
            q=shown[m][d];q=q[::max(1,len(q)//12000)]
            ax.scatter(*q.T,s=.35,c=col,label=d);front.scatter(q[:,0],q[:,2],s=.35,c=col)
        ax.view_init(elev=22,azim=-65,vertical_axis='z');ax.set_box_aspect(hi3-lo3)
        ax.set(xlim=(lo3[0],hi3[0]),ylim=(lo3[1],hi3[1]),zlim=(lo3[2],hi3[2]),xlabel='X right (m)',ylabel='Z forward (m)',zlabel='-Y up (m)',title=m.upper()+' full-scene 3D')
        front.set(xlim=(lo3[0],hi3[0]),ylim=(lo3[2],hi3[2]),xlabel='X right (m)',ylabel='-Y up (m)',title=m.upper()+' full-scene front');front.set_aspect('equal')
    fig.tight_layout();fig.savefig(folder/'camera_overlay_full_scene.png',dpi=120);plt.close(fig)
    fig,axs=plt.subplots(len(methods),3,figsize=(14,4*len(methods)),squeeze=False);levels=np.quantile((base-center)@axes[0], [0,1]);stations=levels[0]+np.array([.25,.5,.75])*np.ptp(levels)
    for i,m in enumerate(methods):
        for j,s in enumerate(stations):
            ax=axs[i,j];count=0
            for d,col in zip(DEVICES,colors):
                p=projected[m][d];p=p[abs(p[:,0]-s)<=.005];count+=len(p)
                ax.scatter(p[:,1],p[:,2],s=2,c=col)
            ax.set(xlim=(lo[1],hi[1]),ylim=(lo[2],hi[2]),title=f'{m}: {int([25,50,75][j])}% n={count}'+(' INSUFFICIENT' if count<20 else ''));ax.set_aspect('equal')
    fig.tight_layout();fig.savefig(folder/'sections.png',dpi=140);plt.close(fig)
    cmap=plt.get_cmap('viridis').with_extremes(over='magenta')
    for m in methods:
        fig,axs=plt.subplots(3,4,figsize=(16,10))
        for ax,(src,dst) in zip(axs.flat,labels):
            f=frames[src];h,w=f['depth'].shape;canvas=np.full((h,w,3),.15)
            px=f['pixels'];st=states[(src,dst)];canvas[px[st==1,1],px[st==1,0]]=[.4,.4,.4];canvas[px[st==2,1],px[st==2,0]]=[1,.5,0]
            ds=heat[(m,src,dst)];idx=np.flatnonzero(st==0)
            if len(idx):
                vals=ds;cols=cmap(Normalize(0,40,clip=False)(np.where(np.isfinite(vals),vals,0)))[:,:3];cols[~np.isfinite(vals)]=[1,0,0]
                canvas[px[idx,1],px[idx,0]]=cols
            ax.imshow(canvas);ax.set_title(src+' -> '+dst);ax.axis('off')
        fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,40),cmap=cmap),ax=list(axs.flat),label='Nearest-neighbor distance (mm); >40 magenta',shrink=.6)
        fig.suptitle('Cross-view nearest-neighbor distance | '+m+'; gray=invalid/outside, orange=occluded, red=no target; dark=unsampled')
        fig.savefig(folder/f'crossview_nn_distance_{m}.png',dpi=140);plt.close(fig)
    fig,axs=plt.subplots(2,4,figsize=(16,8))
    for j,d in enumerate(DEVICES):
        f=frames[d];axs[0,j].imshow(cv2.cvtColor(f['rgb'],cv2.COLOR_BGR2RGB));axs[0,j].set_title(d+' RGB')
        axs[1,j].imshow(f['depth'],cmap='viridis')
        if f['mask'] is not None: axs[1,j].contour(f['mask']>0,levels=[.5],colors='red',linewidths=.4)
        axs[1,j].set_title(d+' depth; '+f.get('scope','goose'))
    for a in axs.flat:a.axis('off')
    fig.tight_layout();fig.savefig(folder/'input_review.png',dpi=120);plt.close(fig)


def evaluate_geometry(frames, poses):
    methods=list(poses)
    clouds={m:{d:transform(frames[d].get('face_points',frames[d]['points']) if m=='face' else frames[d]['points'],poses[m][d]) for d in DEVICES} for m in methods}
    directions=[];pairs=[];capture=[];primary_states={};heat={};labels=[]
    for support in ['ba','icp']:
        states={}
        for a,b in PAIRS:
            for src,dst in [(a,b),(b,a)]:
                f=frames[dst]
                states[(src,dst)]=candidates(frames[src]['points'],poses[support][src],poses[support][dst],f['k'],f['depth'],f['safe'])
        if support=='ba':primary_states=states
        for method in methods:
            combined=[];valid_pairs=0
            for a,b in PAIRS:
                pa=clouds[method][a][states[(a,b)]==0];pb=clouds[method][b][states[(b,a)]==0]
                pair_d=[]
                for src,dst,x,y in [(a,b,pa,pb),(b,a,pb,pa)]:
                    ds=distances(x,y);pair_d.append(ds)
                    directions.append(dict(support=support,method=method,source=src,target=dst,
                        sampled_points=len(states[(src,dst)]),occluded=int(sum(states[(src,dst)]==2)),invalid_or_outside=int(sum(states[(src,dst)]==1)),**stats(ds)))
                    if support=='ba':
                        heat[(method,src,dst)]=ds
                        if method=='ba':labels.append((src,dst))
                ds=np.concatenate(pair_d);s=stats(ds);combined.append(ds)
                if len(pa) and len(pb):valid_pairs+=1
                pairs.append(dict(support=support,method=method,pair=a+'-'+b,**s))
            capture.append(dict(support=support,method=method,valid_pairs=valid_pairs,**stats(np.concatenate(combined))))
    return directions,pairs,capture,clouds,heat,primary_states,labels


def worker(task):
    row,opts,masks=task;name=row['capture'];folder=Path(opts['output'])/'items'/name;folder.mkdir(parents=True,exist_ok=True)
    start=time.time();status=dict(capture=name,group=row['group'],calibration=row['calibration'],status='pending',icp_decisions=row['icp_decisions'])
    try:
        frames,missing,errors,files=load_inputs(row,opts['roots'],masks,Path(opts['mask_base']),opts.get('scope','goose'))
        for dev,f in frames.items():
            if row.get('view_center_rig_m') is not None:f['view_center']=row['view_center_rig_m']
            f['view_half_size']=row.get('view_half_size_m',[.75,.8,.6])
            if 'face_intrinsics' not in row: continue
            k=dict(row['face_intrinsics'][dev]);sx=f['depth'].shape[1]/k['width'];sy=f['depth'].shape[0]/k['height']
            for key,scale in [('fx',sx),('cx',sx),('fy',sy),('cy',sy)]:k[key]*=scale
            if not all(np.isfinite(k[x]) for x in ['fx','fy','cx','cy']) or min(k['fx'],k['fy'])<=0: raise ValueError('invalid face intrinsics')
            uv=f['pixels'];z=f['points'][:,2];f['face_points']=np.column_stack(((uv[:,0]-k['cx'])*z/k['fx'],(uv[:,1]-k['cy'])*z/k['fy'],z))
        errors+=row['preparation_errors'];status.update(missing_masks=missing,input_errors=errors)
        fingerprint=signature(dict(version=VERSION,code=digest(__file__),parameters=PARAMS,row=row,files=files,
            mask_entries={d:masks.get((name,d)) for d in DEVICES},preflight=opts['preflight'],scope=opts.get('scope','goose')))
        old=folder/'result.json'
        if opts['resume'] and old.exists():
            cached=readj(old)
            if cached.get('fingerprint')==fingerprint and cached.get('status')=='complete' and all((folder/p).exists() for p in (['directions.csv','pairs.csv','capture.csv','camera_overlay.png','camera_overlay_full_scene.png','render_view.json','sections.png','crossview_nn_distance_ba.png','crossview_nn_distance_icp.png','input_review.png']+(['crossview_nn_distance_face.png'] if 'face' in row else []))):return cached
        status.update(fingerprint=fingerprint,input_sha256=files,scope=opts.get('scope','goose'))
        if errors:status['status']='pending_inputs'
        elif missing:status['status']='pending_masks'
        elif opts['preflight']:status['status']='ready'
        else:
            poses={m:{d:matrix(row[m][d]) for d in DEVICES} for m in ['ba','icp','face'] if m in row}
            dirs,pairs,cap,clouds,heat,states,labels=evaluate_geometry(frames,poses)
            for rows in [dirs,pairs,cap]:
                for r in rows:r.update(capture=name,group=row['group'],calibration=row['calibration'],face_calibration=row.get('face_calibration'),method_calibration=row.get('face_calibration') if r.get('method')=='face' else row['calibration'])
            csvout(folder/'directions.csv',dirs);csvout(folder/'pairs.csv',pairs);csvout(folder/'capture.csv',cap)
            plot_capture(folder,frames,clouds,heat,states,labels)
            status.update(status='complete',metrics=cap,source_points={d:len(frames[d]['points']) for d in DEVICES},shared_input_points=True,shared_depth_pixels=True,face_calibration=row.get('face_calibration'),face_provenance=row.get('face_provenance',{}))
        status['seconds']=time.time()-start;writej(folder/'result.json',status)
    except Exception as e:
        status.update(status='failed',error=str(e),traceback=traceback.format_exc(),seconds=time.time()-start);writej(folder/'result.json',status)
    (folder/'run.log').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
    return status


def summarize(out,rows):
    csvout(out/'status.csv',[{k:v for k,v in r.items() if k in ['capture','group','calibration','status','seconds','error']}|{'missing_masks':'; '.join(r.get('missing_masks',[])),'input_errors':'; '.join(r.get('input_errors',[]))} for r in rows])
    all_cap=[]
    for table in ['directions','pairs','capture']:
        merged=[]
        for r in rows:
            p=out/'items'/r['capture']/(table+'.csv')
            if r['status']=='complete' and p.exists():
                with p.open(encoding='utf-8-sig') as f:merged.extend(csv.DictReader(f))
        csvout(out/(table+'.csv'),merged)
        if table=='capture':all_cap=merged
    comparisons=[]
    for name in sorted({r['capture'] for r in all_cap}):
        for support in ['ba','icp']:
            match={r['method']:r for r in all_cap if r['capture']==name and r['support']==support}
            if 'ba' not in match:continue
            for method in ['icp','face']:
                if method not in match:continue
                a,b=match['ba'],match[method];r=dict(capture=name,group=a['group'],support=support,method=method)
                for key in ['median_mm','p95_mm','fraction_5mm','fraction_10mm','fraction_20mm','fraction_40mm']:
                    r['delta_'+key]=float(b[key])-float(a[key]) if a[key] and b[key] else None
                comparisons.append(r)
    csvout(out/'comparisons.csv',comparisons)
    groups=[]
    for group in ['ALL','morning','afternoon']:
        for support in ['ba','icp']:
            for method in ['ba','icp','face']:
                subset=[r for r in all_cap if r['method']==method and r['support']==support and (group=='ALL' or r['group']==group)]
                g=dict(group=group,support=support,method=method,captures=len(subset))
                for key in ['median_mm','p95_mm','fraction_5mm','fraction_10mm','fraction_20mm','fraction_40mm']:
                    v=[float(r[key]) for r in subset if r[key]]
                    g[key+'_valid']=len(v);g[key+'_mean']=float(np.mean(v)) if v else None;g[key+'_median']=float(np.median(v)) if v else None
                deltas=[r.get('delta_median_mm') for r in comparisons if r['support']==support and r['method']==method and (group=='ALL' or r['group']==group)];deltas=[v for v in deltas if v is not None]
                g.update(improved=sum(v < -1e-6 for v in deltas),unchanged=sum(abs(v)<=1e-6 for v in deltas),worsened=sum(v>1e-6 for v in deltas));groups.append(g)
    csvout(out/'summary.csv',groups)
    counts={s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows})}
    writej(out/'summary.json',dict(status_counts=counts,processed=len(rows),summary=groups,method_note='BA and ICP share original XYZ; face uses identical depth pixel indices and its paired refined K and poses, so is a calibration-bundle comparison.',render_note='Camera overlay uses enlarged front and both side views, fixed camera-38 X/Z/-Y display; only display is cropped around cube acquisition volume; full-scene view saved separately. PCA is used only for sections.',scope=rows[0].get('scope','goose') if rows else None,parameters=PARAMS))
    examples=[]
    base=[r for r in comparisons if r['support']=='ba' and r['delta_median_mm'] is not None]
    if base:
        ordered=sorted(base,key=lambda r:r['delta_median_mm']);examples += [dict(category='improvement',**r) for r in ordered[:5]]+[dict(category='worsening',**r) for r in ordered[-5:]]
    low=sorted([r for r in all_cap if r['support']=='ba' and r['method']=='ba'],key=lambda r:float(r['fraction_40mm']) if r['fraction_40mm'] else -1)
    examples += [dict(category='low_support',**r) for r in low[:5]]
    csvout(out/'examples.csv',examples)
    csvout(out/'pending.csv',[dict(capture=r['capture'],status=r['status'],missing_masks='; '.join(r.get('missing_masks',[])),input_errors='; '.join(r.get('input_errors',[])),error=r.get('error','')) for r in rows if r['status']!='complete'])
    (out/'report.md').write_text('# 535组跨视角表面一致性评价\n\n评价范围：'+(rows[0].get('scope','goose') if rows else 'unknown')+'。full_scene包含地面、栏杆和背景；截面为全场景PCA截面，不是鹅体截面。\n\n'+json.dumps(counts,ensure_ascii=False)+'\n\n已处理状态数：'+str(len(rows))+'。complete才进入科学统计；pending不是成功。\n\n距离未按40mm截断；比例分母为全部候选点；空目标为不匹配；BA和ICP共用相机坐标采样点。主表support=ba，support=icp为可见区域敏感性检查。跨组均值等权，P95汇总为各采集P95的汇总而非全局P95。仅为跨视角一致性，不是绝对真值。\n\n逐组图在items；summary.csv为分时汇总，comparisons.csv为ICP减BA差值，examples.csv包括改善、恶化及低支持案例。用户mask未齐时不生成替代mask。\n',encoding='utf-8')


def run(args):
    if args.workers < 1: raise ValueError('workers must be positive')
    def interrupted(signum, frame):
        raise KeyboardInterrupt('cancelled by signal ' + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    lock=out/'run.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError('run.lock exists; verify old process before removing stale lock')
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        manifest=readj(args.manifest);rows=manifest['captures']
        if args.pilot:
            selected=[]
            for g in ['morning','afternoon']:
                sub=[r for r in rows if r['group']==g]
                selected += [sub[i] for i in np.linspace(0,len(sub)-1,6,dtype=int)]
            rows=selected
        if args.limit:rows=rows[:args.limit]
        maskpath=Path(args.masks).resolve() if args.masks else out/'masks.template.json'
        entries=readj(maskpath).get('masks',[]) if maskpath.exists() else []
        masks={}
        for e in entries:
            key=(e['capture'],e['device'])
            if key in masks:raise ValueError('duplicate mask entry '+str(key))
            masks[key]=e
        roots=[str(Path(p).resolve()) for p in args.raw_roots]
        available=os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
        meminfo=Path('/proc/meminfo')
        if meminfo.exists():
            available=next((int(line.split()[1])*1024 for line in meminfo.read_text().splitlines() if line.startswith('MemAvailable:')),available)
        workers=min(args.workers,8,max(1,int(available/(4*1024**3))))
        opts=dict(output=str(out.resolve()),roots=roots,mask_base=str(maskpath.parent),preflight=args.preflight,resume=args.resume,scope=args.scope)
        writej(out/'execution.json',dict(workers=workers,host=os.uname().nodename,manifest_sha256=digest(args.manifest),mask_manifest=str(maskpath),raw_roots=roots,scope=args.scope,parameters=PARAMS))
        results=[];start=time.time()
        with futures.ProcessPoolExecutor(max_workers=workers) as pool:
            tasks=[pool.submit(worker,(r,opts,masks)) for r in rows]
            try:
                for f in futures.as_completed(tasks):
                    r=f.result();results.append(r)
                    writej(out/'progress.json',dict(processed=len(results),total=len(rows),last_capture=r['capture'],last_status=r['status'],seconds=time.time()-start))
                    print(len(results), '/',len(rows),r['capture'],r['status'],flush=True)
            except KeyboardInterrupt:
                for f in tasks:f.cancel()
                for p in pool._processes.values():p.terminate()
                summarize(out,results);raise
        summarize(out,sorted(results,key=lambda r:r['capture']))
    finally:lock.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--cohort',required=True);a.add_argument('--project-root',required=True);a.add_argument('--raw-root',required=True);a.add_argument('--cloud-root',required=True);a.add_argument('--icp-supplement');a.add_argument('--groups');a.add_argument('--output',required=True)
    a=sub.add_parser('run');a.add_argument('--manifest',required=True);a.add_argument('--masks');a.add_argument('--scope',choices=['goose','full_scene'],default='goose');a.add_argument('--raw-roots',nargs='+',required=True);a.add_argument('--output',required=True);a.add_argument('--workers',type=int,default=8);a.add_argument('--resume',action='store_true');a.add_argument('--preflight',action='store_true');a.add_argument('--pilot',action='store_true');a.add_argument('--limit',type=int)
    args=p.parse_args()
    if args.command=='prepare':prepare(args)
    else:run(args)

if __name__=='__main__':main()
