from pathlib import Path
import torch,cv2,numpy as np,json,hashlib,time
from PIL import Image
from rfdetr import RFDETRSegLarge
torch.set_num_threads(2)
w=Path('training/checkpoint_best_total.pth')
assert hashlib.sha256(w.read_bytes()).hexdigest()==json.load(open('training/training_summary.json'))['sha256']
model=RFDETRSegLarge.from_checkpoint(str(w),trust_checkpoint=True,device='cuda',resolution=504)
out=Path('pred');out.mkdir(exist_ok=True)
for a in json.load(open('accepted_labels.json')):
 if a['split']!='test':continue
 f=Path('dataset/test')/a['file'];im=Image.open(f).convert('RGB');p=model.predict(im,threshold=.15)
 best=np.zeros((im.height,im.width),np.uint8);score=0.
 if p.mask is not None:
  for m,c,v in zip(p.mask,p.class_id,p.confidence):
   if c!=0:continue
   m=cv2.resize((m>.5).astype(np.uint8),im.size,interpolation=cv2.INTER_NEAREST)
   s=float(v)*np.sqrt(m.sum())
   if s>score:best=m;score=s
 cv2.imwrite(str(out/(f.stem+'.png')),best*255)
print('done',len(list(out.glob('*.png'))))
