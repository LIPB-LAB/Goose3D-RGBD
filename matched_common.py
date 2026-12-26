from pathlib import Path
import sys,os,time,tempfile,json,hashlib
import numpy as np,torch
from PIL import Image,ImageOps
root=Path.home()/'baselines';m=sys.argv[1];sys.path.insert(0,str(root/m/'repo'))
if m=='mast3r':
 from mast3r.model import AsymmetricMASt3R
 from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
 from mast3r.image_pairs import make_pairs
 import mast3r.utils.path_to_dust3r
 from dust3r.utils.image import load_images
 model=AsymmetricMASt3R.from_pretrained(str(root/m/'checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth')).cuda().eval()
else:
 from vggt.models.vggt import VGGT
 from vggt.utils.pose_enc import pose_encoding_to_extri_intri
 model=VGGT();model.load_state_dict(torch.load(root/m/'checkpoints/model.pt',map_location='cpu',weights_only=True));model=model.eval().cuda()
dst=Path(m);dst.mkdir(exist_ok=True)
for name in Path('caps').read_text().splitlines():
 target=dst/(name+'.json')
 if target.exists():continue
 np.random.seed(42);torch.manual_seed(42)
 with tempfile.TemporaryDirectory(dir='.')as tmp:
  frames=[];paths=[];torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
  for d in ['38','49','D7','RF']:
   im=ImageOps.fit(Image.open(next((root/'data'/name/d).glob('*_color.jpg'))).convert('RGB'),(448,224),method=Image.Resampling.LANCZOS)
   frames.append(np.asarray(im));paths.append(str(Path(tmp)/(d+'.png')))
  if m=='mast3r':
   for p,i in zip(paths,frames):Image.fromarray(i).save(p)
   imgs=load_images(paths,size=448,verbose=False)
   assert list(imgs[0]['img'].shape[-2:])==[224,448]
   pairs=make_pairs(imgs,scene_graph='complete',prefilter=None,symmetrize=True)
   scene=sparse_global_alignment(paths,pairs,tmp+'/cache',model,lr1=.07,niter1=300,lr2=.01,niter2=300,device='cuda',opt_depth=True,shared_intrinsics=False,matching_conf_thr=5.)
   ext=np.linalg.inv(scene.get_im_poses().detach().cpu().numpy())[:,:3];del scene,pairs,imgs
  else:
   x=torch.tensor(np.stack(frames),device='cuda').permute(0,3,1,2).float()/255
   with torch.no_grad():
    with torch.autocast('cuda',dtype=torch.bfloat16):tokens,idx=model.aggregator(x[None])
    ext=pose_encoding_to_extri_intri(model.camera_head(tokens)[-1],x.shape[-2:])[0][0].cpu().numpy();del tokens
  torch.cuda.synchronize();elapsed=time.perf_counter()-t
  assert ext.shape==(4,3,4) and np.isfinite(ext).all()
  target.write_text(json.dumps(dict(seconds=elapsed,peak=torch.cuda.max_memory_allocated(),pixels=hashlib.sha256(np.stack(frames).tobytes()).hexdigest(),poses=ext.tolist())))
  print(name,elapsed,flush=True)
