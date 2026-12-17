"""Optional paths. Require domain-specific checkpoints; never infer labels from unrelated records."""
import torch,torch.nn.functional as F
from torchvision.ops import roi_align
def fuse_inputs(value,available,age,limit,decay,mu,sd):
 ok=available.bool() & (age>=0) & (age<=limit) & torch.isfinite(value)
 e=torch.where(ok,(value-mu)/sd.clamp_min(1e-6),0.)
 return torch.stack([e,ok.float(),torch.where(ok,age/limit,0.)],-1),torch.where(ok,torch.exp(-age/decay),0.)
def region_path(images,segmenter,detector,backbone,head,background,sensors=None,reliability=None):
 # Input RGB in [0,1]; segmenter returns Bx1xHxW leaf probabilities.
 # detector returns one tensor per frame, [x1,y1,x2,y2,confidence] in pixel coordinates.
 mask=segmenter(images);masked=images*mask+(1-mask)*background
 boxes=detector(masked)
 x=backbone((masked-images.new_tensor([.485,.456,.406])[None,:,None,None])/images.new_tensor([.229,.224,.225])[None,:,None,None])
 loc=[]
 for i,box in enumerate(boxes):
  if len(box)==0:loc.append(x.new_zeros(768));continue
  vec=roi_align(x[i:i+1].permute(0,3,1,2),[box[:,:4]],3,spatial_scale=x.size(2)/images.size(3),aligned=True).mean((2,3))
  loc.append((vec*box[:,4:5]).sum(0)/box[:,4].sum().clamp_min(1e-6))
 return head(x,sensors,reliability,torch.stack(loc))
def temporal_loss(p,grades,days,valid):
 expected=p[...,1]+2*p[...,2]+1
 dt=days.diff();ok=valid[:,1:]&valid[:,:-1]&(dt>0)
 if not ok.any():return expected.sum()*0
 return F.huber_loss(expected.diff()[ok]/dt[ok],grades.float().diff()[ok]/dt[ok])
