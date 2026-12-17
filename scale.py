from embed import *
from model import Model
import numpy as np
torch.set_num_threads(2);d=pd.read_csv('split.csv');d=d[d.split=='test'];im=Pics(d.path.tolist(),'../TomatoDataset.zip')
b=backbone();m=Model();m.load_state_dict(torch.load('split42.pth'));m.eval()
with torch.inference_mode():
 m(b(im[0][None]));rows=[]
 for j in range(3):
  for i,ix in enumerate(np.random.default_rng(42+j).permutation(len(d))[:64]):
   start=time.perf_counter();m(b(im[ix][None]));rows.append([j,i,ix,1000*(time.perf_counter()-start)])
  pd.DataFrame(rows,columns=['run','position','index','ms']).to_csv('scale.csv',index=False)
