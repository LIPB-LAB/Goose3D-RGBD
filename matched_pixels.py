from pathlib import Path
from PIL import Image,ImageOps
import numpy as np
dst=Path('inputs');dst.mkdir(exist_ok=True)
for n in Path('caps').read_text().splitlines():
 a=[np.asarray(ImageOps.fit(Image.open(next((Path.home()/'baselines/data'/n/d).glob('*_color.jpg'))).convert('RGB'),(448,224),method=Image.Resampling.LANCZOS)) for d in ['38','49','D7','RF']]
 np.save(dst/(n+'.npy'),np.stack(a))
