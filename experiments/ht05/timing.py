import time,numpy as np
from scipy.sparse import bmat
from scipy.sparse.linalg import splu
from run import Model,mesh,write
class Fresh:
 def __init__(self,A):self.A=A
 def solve(self,b):return splu(self.A).solve(b)
rows=[]
for n in [4,8,12]:
 m=Model(*mesh([3,2,1],n));U=m.p[:,0]**2+m.p[:,1];Ut=np.ones(len(U));f,g=m.data(.1);A=bmat([[m.Bmat,m.E.T],[m.E,None]],format='csc');cache=m.fluxfac;out={}
 for name,fac in [('cached',cache),('fresh',Fresh(A))]:
  m.fluxfac=fac;times=[];v=[]
  for i in range(7):
   t=time.perf_counter();v.append(m.eta(U,Ut,f,g));times.append((time.perf_counter()-t)*1000)
  out[name]=(np.median(times),v[-1])
 rows.append(dict(n=n,dof=len(U),cached_ms=out['cached'][0],fresh_ms=out['fresh'][0],speedup=out['fresh'][0]/out['cached'][0],difference=abs(out['cached'][1]-out['fresh'][1])))
write('timing.csv',rows)
