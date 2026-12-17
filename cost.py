from model import *
from embed import backbone
torch.set_num_threads(2);m=Model().eval();b=backbone();x=torch.zeros(1,3,224,224)
with torch.no_grad(),torch.backends.mha.flags(enabled=False) if hasattr(torch.backends.mha,'flags') else torch.no_grad():
 torch.backends.mha.set_fastpath_enabled(False)
 with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as pr:
  m(b(x))
 for ev in pr.key_averages():
  if ev.flops:print(ev.key,ev.flops)
