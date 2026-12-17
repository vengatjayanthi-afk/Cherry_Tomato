from model import *
import pandas as pd,numpy as np,time
from embed import backbone,Pics
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
torch.set_num_threads(2)
d=pd.read_csv('split.csv');x=torch.load('split.pt')
tr,va,te=[torch.tensor(np.where(d.split==s)[0]) for s in ('train','valid','test')]
xmean=x.mean((1,2)).numpy()
lr=LogisticRegression(max_iter=1500,class_weight='balanced').fit(xmean[tr],d.y.values[tr])
np.save('linear.npy',lr.predict_proba(xmean[te]))
m=Model();m.load_state_dict(torch.load('split42.pth'));m.eval()
images=Pics(d.path.values[te],'../TomatoDataset.zip')
b=backbone();maps=[];scores=[];tim=[];torch.manual_seed(42)
with torch.no_grad():
 for size in [1,2,4,8,16,32]:
  z=x[te[:size]];m(z);ts=[]
  for _ in range(30):
   start=time.perf_counter();m(z);ts.append(1000*(time.perf_counter()-start))
  tim.append([size,np.median(ts),np.percentile(ts,95),1000*size/np.mean(ts)])
 pd.DataFrame(tim,columns=['batch','median','p95','rate']).to_csv('headtime.csv',index=False)
 b(images[0][None])
 for i in range(32):
  start=time.perf_counter();img=images[i];m(b(img[None]));scores.append(1000*(time.perf_counter()-start))
 np.savetxt('pipeline.txt',scores)
# Grad-CAM over frozen Swin final spatial map. Mask top ten cells in original resized input.
scores=[]
for i in range(0,len(te),8):
 z=x[te[i:i+8]].requires_grad_();log=m(z)[0];cl=log.argmax(1);k=torch.arange(len(z));log[k,cl].sum().backward()
 heat=(z.detach()*z.grad.mean((1,2),keepdim=True)).sum(3).relu().flatten(1);maps.extend(heat.numpy())
 with torch.no_grad():
  imgs=torch.stack([images[j] for j in range(i,i+len(z))]);res=[log.softmax(1)[k,cl].detach().numpy()]
  for vals in [heat,torch.rand_like(heat)]:
   mask=torch.zeros_like(vals).scatter_(1,vals.topk(10).indices,1).view(-1,1,7,7)
   inp=imgs*(1-F.interpolate(mask,size=224));res.append(m(b(inp))[0].softmax(1)[k,cl].numpy())
  scores.extend(np.stack(res,1))
np.save('cam.npy',maps);np.savetxt('delete.csv',np.array(scores),delimiter=',',header='original,ranked,random',comments='')
