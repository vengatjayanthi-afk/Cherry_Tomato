from model import *
import pandas as pd,numpy as np,sys,time,os
from sklearn.metrics import f1_score
torch.set_num_threads(2)
name=sys.argv[1];sev=name=='severity'
d=pd.read_csv(name+'.csv');x=torch.load(name+'.pt');y=torch.tensor(d.y.values)
tr,va,te=[torch.tensor(np.where(d.split==s)[0]) for s in ('train','valid','test')]
wt=1/torch.bincount(y[tr]).float();target=(y[:,None]>torch.arange(2)).float()
for seed in [42,123,2024,2025,2026]:
 torch.manual_seed(seed);m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.0002,weight_decay=1e-5)
 best=-1;start=time.time();log=[]
 def pred(a):
  with torch.no_grad():
   out=m(x[a]);return (out[2] if sev else out[0].softmax(1)).numpy()
 for ep in range(1,9):
  rate=2e-4*ep/5 if ep<=5 else 1e-6+0.5*1.99e-4*(1+math.cos(math.pi*(ep-5)/3))
  opt.param_groups[0]['lr']=rate;m.train()
  for idx in tr[torch.randperm(len(tr))].split(16):
   a,b,_=m(x[idx]);loss=F.binary_cross_entropy_with_logits(b,target[idx]) if sev else F.cross_entropy(a,y[idx],weight=wt)
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
  m.eval();v=f1_score(y[va],pred(va).argmax(1),average='macro');log.append([ep,rate,v])
  if v>best:best=v;epoch=ep;state={k:v.clone() for k,v in m.state_dict().items()}
  print(name,seed,ep,round(v,4),round(time.time()-start,2),flush=True)
 m.load_state_dict(state);m.eval();p=pred(te)
 np.savez(name+str(seed)+'.npz',p=p,epoch=epoch,val=best,log=log,seconds=time.time()-start)
 if seed==42:torch.save(state,name+'42.pth')
