from model import *
from options import *
from embed import backbone
torch.manual_seed(42);m=Model().eval();x=torch.randn(2,7,7,768)
with torch.no_grad():
 ones=torch.ones(2,3)
 e,r=fuse_inputs(ones,ones*0,ones,ones,ones,ones,ones)
 assert torch.equal(m(x)[0],m(x,e,r)[0])
 assert torch.isfinite(m(x,e,ones)[0]).all()
 h=torch.randn(2,5,256);d=torch.arange(5.).repeat(2,1);p=m.sequence(h,d)[1];h[:,3:]+=3
 assert torch.allclose(m.sequence(h,d)[1][:,:3],p[:,:3],atol=1e-6)
 assert (p>=0).all() and torch.allclose(p.sum(-1),torch.ones(2,5))
 print('Checks passed. Sensor bypass, causal masking, ordered probabilities. Synthetic unit tests only.')
 print('parameters',sum(a.numel() for a in backbone().parameters()),sum(a.numel() for a in m.parameters()))
print('Torch',torch.__version__)
