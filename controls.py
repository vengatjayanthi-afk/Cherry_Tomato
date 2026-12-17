from model import *
import pandas as pd,numpy as np
from sklearn.metrics import f1_score,cohen_kappa_score,confusion_matrix
torch.set_num_threads(2)
d=pd.read_csv('severity.csv');x=torch.load('severity.pt');y=torch.tensor(d.y.values)
tr,va,te=[torch.tensor(np.where(d.split==s)[0]) for s in ('train','valid','test')]
target=(y[:,None]>torch.arange(2)).float();rows=[]
for mode in ['wide','nominal']:
 for seed in [42,123,2024,2025,2026]:
  torch.manual_seed(seed);m=Model()
  if mode=='wide':m.beta.data.copy_(torch.tensor([-1.5,math.log(math.exp(3)-1)]))
  else:m.out[-1]=nn.Linear(256,3)
  opt=torch.optim.AdamW(m.parameters(),lr=.0002,weight_decay=1e-5)
  best=-1
  def pred(a):
   with torch.no_grad():
    out=m(x[a]);return (out[2] if mode=='wide' else out[0].softmax(1)).numpy()
  for ep in range(1,9):
   opt.param_groups[0]['lr']=2e-4*ep/5 if ep<=5 else 1e-6+0.5*1.99e-4*(1+math.cos(math.pi*(ep-5)/3))
   m.train()
   for idx in tr[torch.randperm(len(tr))].split(16):
    a,b,_=m(x[idx]);loss=F.binary_cross_entropy_with_logits(b,target[idx]) if mode=='wide' else F.cross_entropy(a,y[idx])
    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
   m.eval();v=f1_score(y[va],pred(va).argmax(1),average='macro')
   if v>best:best=v;epoch=ep;state={k:v.clone() for k,v in m.state_dict().items()}
  m.load_state_dict(state);m.eval();p=pred(te);b=p.argmax(1);a=y[te].numpy()
  np.save(mode+str(seed)+'.npy',p)
  rows.append([mode,seed,epoch,best,(a==b).mean(),f1_score(a,b,average='macro'),abs(a-b).mean(),cohen_kappa_score(a,b,weights='quadratic'),(b[a==1]==1).mean()])
  pd.DataFrame(rows,columns=['mode','seed','epoch','valid','acc','f1','mae','qwk','middle']).to_csv('controls.csv',index=False)
  print(rows[-1],flush=True)
