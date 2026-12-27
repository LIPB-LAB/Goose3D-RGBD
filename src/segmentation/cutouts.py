"""Portable entry point for the archived exporter and optional RF-DETR inference."""
from pathlib import Path
import argparse,csv,json,sys,hashlib
from types import SimpleNamespace
from PIL import Image
import numpy as np
here=Path(__import__('os').environ['MASK_ROOT'])
from export_grouped_goose_cutouts import export_one
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--private',type=Path,required=True)
 p.add_argument('--out',type=Path,required=True)
 p.add_argument('--capture')
 p.add_argument('--device',choices=['38','D7','49','RF'])
 p.add_argument('--all-captures',action='store_true',help='Include 16 unweighed captures')
 p.add_argument('--infer',choices=['cpu','cuda'],help='Use trusted local checkpoint instead of saved masks')
 args=p.parse_args()
 views=[a for a in csv.DictReader((here/'views.csv').open()) if (args.all_captures or a['Retention']=='Retained') and (not args.capture or a['Capture_ID']==args.capture) and (not args.device or a['Device']==args.device)]
 if not views:p.error('No matching views')
 if args.out.exists():p.error('Choose a new output directory')
 if args.infer:
  from rfdetr import RFDETRSegLarge
  from trial_goose_mask_models import infer_rf
  wt=args.private/'model/checkpoint_best_total.pth'
  if sha(wt)!=json.loads((here/'export_provenance.json').read_text())['weight_sha256']:raise ValueError('Unexpected checkpoint')
  model=RFDETRSegLarge.from_checkpoint(str(wt),trust_checkpoint=True,device=args.infer,resolution=504)
 args.out.mkdir(parents=True)
 with (args.out/'results.jsonl').open('w') as f:
  for a in views:
   rel=Path(a['Capture_ID'])/a['Device'];source=args.private/'rgbd'/rel
   rgb,=source.glob('*_color.jpg');dest=args.out/rel;dest.mkdir(parents=True)
   mask=here/'masks'/rel/'mask.png'
   if sha(rgb)!=a['RGB_SHA256'] or sha(mask)!=a['Mask_SHA256']:raise ValueError(str(rel))
   if args.infer:
    depth,=source.glob('*depth_16bit*.png')
    if sha(depth)!=a['Depth_SHA256']:raise ValueError(str(depth))
    task=dict(input_paths=dict(rgb=str(rgb),depth=str(depth),metadata=str(source/'meta.txt')),out=str(dest))
    infer_rf(model,[0],task,SimpleNamespace(confidence=.15))
    mask=dest/'rf_detr.png'
   r=export_one(dict(source_mask=str(mask),source_rgb=str(rgb),work_folder=str(dest),relative_folder=str(rel),rgb_sha256=a['RGB_SHA256'],mask_sha256=sha(mask),pixels=int(np.count_nonzero(np.asarray(Image.open(mask)))) if args.infer else int(a['Pixels'])))
   r['matches_archived_bytes']=sha(mask)==a['Mask_SHA256']
   f.write(json.dumps(r)+'\n')
 print('Exported',len(views),'views')
if __name__=='__main__':main()
