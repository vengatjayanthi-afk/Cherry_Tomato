from model import *
import pandas as pd,numpy as np,zipfile
torch.set_num_threads(2);a=zipfile.ZipFile('prog.zip')
m=Model();m.load_state_dict(torch.load('severity42.pth'));m.eval()
d=pd.read_csv('severity.csv');ii=d.index[d.split=='test'];x=torch.load('severity.pt')[ii].requires_grad_()
p=m(x)[2];cl=p.argmax(1);p[torch.arange(len(p)),cl].sum().backward()
cam=(x.detach()*x.grad.mean((1,2),keepdim=True)).sum(-1).relu().flatten(1).numpy()
z=[];u,v=np.meshgrid((np.arange(7)+.5)/7,(np.arange(7)+.5)/7)
for i,path in enumerate(d.path[ii]):
 mask=np.zeros((7,7),bool)
 for line in a.read(path.replace('/images/','/labels/')[:-4]+'.txt').decode().splitlines():
  c,cx,cy,w,h=map(float,line.split());mask|=(abs(u-cx)<=w/2)&(abs(v-cy)<=h/2)
 z.append([path,cam[i].max(),int(mask.flatten()[cam[i].argmax()] and cam[i].max()>0),mask.mean()])
pd.DataFrame(z,columns=['path','peak','hit','chance']).to_csv('point.csv',index=False)
m.load_state_dict(torch.load('split42.pth'));m.eval()
with torch.no_grad():np.save('external.npy',m(x)[0].softmax(1).numpy())
