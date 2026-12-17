import numpy as np,hashlib,io
from PIL import Image
def features(b):
 a=Image.open(io.BytesIO(b)).convert('RGB')
 g=np.asarray(a.resize((9,8)).convert('L'))
 h=int.from_bytes(np.packbits(g[:,1:]>g[:,:-1]).tobytes(),'big')
 im=a.resize((96,96)); x=np.asarray(im.convert('HSV'))
 c=np.concatenate([np.bincount((q.ravel()//8),minlength=32) for q in x.transpose(2,0,1)])/9216
 g=np.asarray(im.convert('L'),float); y=g[1:-1,1:-1]
 lb=np.zeros_like(y,dtype=np.uint8)
 for i,(u,v) in enumerate([(0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0)]):lb|=(g[u:u+94,v:v+94]>=y).astype('uint8')<<i
 t=np.bincount(lb.ravel(),minlength=256)/lb.size
 return h,np.r_[c,t],hashlib.sha256(a.tobytes()).hexdigest()
