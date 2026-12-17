import torch, torchvision,sys,pandas as pd,zipfile,io,time
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms as T
class Pics(Dataset):
 def __init__(self,paths,file):
  self.paths=paths;self.file=file;self.z=None
  self.proc=T.Compose([T.Resize((224,224)),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
 def __len__(self):return len(self.paths)
 def __getitem__(self,i):
  if self.z is None:self.z=zipfile.ZipFile(self.file)
  return self.proc(Image.open(io.BytesIO(self.z.read(self.paths[i]))).convert('RGB'))
def backbone():
 m=torchvision.models.swin_t();m.load_state_dict(torch.load('swin.pth',map_location='cpu'));return torch.nn.Sequential(m.features,m.norm).eval()
if __name__=='__main__':
 name=sys.argv[1];m=backbone();d=pd.read_csv(name+'.csv')
 loader=DataLoader(Pics(d.path.tolist(),'../TomatoDataset.zip' if name=='split' else "prog.zip"),batch_size=12,num_workers=0)
 l=[];t=time.time()
 with torch.inference_mode():
  for i,x in enumerate(loader):
   l.append(m(x))
   if i%10==0:print(i,len(loader),time.time()-t,flush=True)
 torch.save(torch.cat(l),name+'.pt')
