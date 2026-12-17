import torch,math
from torch import nn
import torch.nn.functional as F
class Model(nn.Module):
 def __init__(self,grid=2):
  super().__init__();self.grid=grid
  self.project=nn.Linear(768,256);self.cls=nn.Parameter(torch.randn(1,1,256)*.02);self.pos=nn.Parameter(torch.randn(1,grid*grid+2,256)*.02)
  self.sensor=nn.ModuleList(nn.Linear(3,256) for i in range(3))
  self.att=nn.MultiheadAttention(256,8,batch_first=True);self.gate=nn.Linear(512,256)
  self.enc=nn.Sequential(*[nn.TransformerEncoderLayer(256,8,1024,.1,'gelu',batch_first=True,norm_first=True) for i in range(6)],nn.LayerNorm(256))
  self.out=nn.Sequential(nn.Dropout(.2),nn.Linear(256,5))
  self.ordinal=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,1))
  self.beta=nn.Parameter(torch.tensor([-.5,.54]))
  self.temporal=nn.MultiheadAttention(256,8,batch_first=True);self.elapsed=nn.Linear(1,256)
 def grade(self,h):
  b=self.beta;th=torch.stack([b[0],b[0]+F.softplus(b[1])+1e-6])
  logits=self.ordinal(h)-th;q=logits.sigmoid()
  return logits,torch.stack([1-q[...,0],q[...,0]-q[...,1],q[...,1]],-1)
 def sequence(self,h,days):
  x=h+self.elapsed(days.unsqueeze(-1));m=torch.ones(x.size(1),x.size(1),device=x.device,dtype=torch.bool).triu(1)
  return self.grade(self.temporal(x,x,x,attn_mask=m,need_weights=False)[0])
 def forward(self,x,sensors=None,reliability=None,local=None):
  # x is a channels-last feature map. Local features are optional 768-D pooled regions.
  z=self.project(F.adaptive_avg_pool2d(x.permute(0,3,1,2),self.grid).flatten(2).transpose(1,2))
  l=torch.zeros_like(z[:,:1]) if local is None else F.linear(local,self.project.weight)[:,None]
  z=torch.cat([self.cls.expand(len(z),-1,-1),z,l],1)+self.pos
  if sensors is not None:
   r=reliability;ok=r.gt(0).any(1)
   if ok.any():
    e=torch.stack([m(sensors[ok,k]) for k,m in enumerate(self.sensor)],1)
    w=r[ok];bias=w.log()[:,None,:].expand(-1,z.size(1),-1).repeat_interleave(8,0)
    c=self.att(z[ok],e,e*w.unsqueeze(-1),attn_mask=bias,need_weights=False)[0]
    v=z.clone();v[ok]=z[ok]+self.gate(torch.cat([z[ok],c],-1)).sigmoid()*c;z=v
  h=self.enc(z)[:,0];return self.out(h),*self.grade(h)
