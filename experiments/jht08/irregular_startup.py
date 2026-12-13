import numpy as np,pandas as pd,time
from scipy.sparse.linalg import splu
from run import Model,mesh,lookup,N,W as qw,norm
from thermal_fem import assemble,geometry
from retained import embedding
from audit import bracket
from experiment import update,direct,twogrid,controls
from pathlib import Path
OUT=Path(__file__).parent
class Ref:
 def __init__(self,h,n):
  self.p,self.C=mesh(h,n);self.X=self.p[self.C];self.vol,self.G=geometry(self.p,self.C);self.Q=np.einsum('qi,eid->eqd',N,self.X);self.M,self.K,*_=assemble(self.p,self.C,robin=lambda x:np.ones(len(x)));self.mass=splu(self.M.tocsc())
 def load(self,v):return np.bincount(self.C.ravel(),weights=(self.vol[:,None]*np.einsum('q,eq,qi->ei',qw,v,N)).ravel(),minlength=len(self.p))
 def eval(self,u):return u[self.C]@N.T

def ext(old,u,new,n,j):
 v=(1 if j==1 else .6)*(1+.1*new.Q[...,0]);mask=new.Q[...,0]>=0
 if old is None:return .2+.03*new.Q[...,0],np.zeros(len(new.C),dtype=bool)
 oldlookup=lookup(old.p,n);ids=np.array([oldlookup.get(tuple(np.rint(x*n).astype(int)),-1) for x in new.p]);oldset={tuple(sorted(tuple(np.rint(x*n).astype(int)) for x in z)) for z in old.X};mask=np.array([tuple(sorted(tuple(np.rint(x*n).astype(int)) for x in z)) in oldset for z in new.X]);v[mask]=u[ids[new.C[mask]]]@N.T;return v,mask

def lift(c,f,n):return embedding(c,f,n)
def zero(m):m.data=lambda t:(np.zeros(m.Q.shape[:2]),np.zeros(m.FQ.shape[:2]))
def run(name,seq,n,dt):
 old=oldf=oldr=olds=None; t=0.;plain=np.zeros(8);rad=np.zeros(8);rows=[]
 for j,h in enumerate(seq):
  m=Model(*mesh(h,n));fine=Model(*mesh(h,2*n));r=Ref(h,4*n);s=Ref(h,2*n);zero(m);zero(fine);lam=max(m.lam,bracket(h)[0]-1e-12);m.lam=fine.lam=lam
  vu,mask=ext(old,None if old is None else U,m,n,j);U=m.mass.solve(m.load(vu));du=vu-m.eval(U)
  if old is None:plain[:]=m.l2(du)
  else:
   do=m.l2(du*mask[:,None]);dd=m.l2(du*(~mask)[:,None]);plain=np.hypot(plain+do,dd)
  vw,_=ext(oldf,None if oldf is None else W,fine,2*n,j);W=fine.mass.solve(fine.load(vw));rad+=fine.l2(vw-fine.eval(W))
  vr,_=ext(oldr,None if oldr is None else R,r,4*n,j);R=r.mass.solve(r.load(vr));vs,_=ext(olds,None if olds is None else S,s,2*n,j);S=s.mass.solve(s.load(vs))
  P=lift(m,fine,n);Pr=lift(fine,r,2*n)@P;Q=lift(s,r,2*n);Pwr=lift(fine,r,2*n)
  A=(fine.M+.5*dt*fine.K).tocsr();Ac=splu((P.T@A@P).tocsc());fac=splu((m.M+dt*m.K).tocsc());fr=splu((r.M+dt/8*r.K).tocsc());fs=splu((s.M+dt/4*s.K).tocsc())
  for step in range(round(.1/dt)):
   V=fac.solve(m.M@U);eta=direct(m,controls(m,U,V,t,dt));plain=update(plain,eta,dt,lam)
   if step==0:
    Z=W.copy()
    for hh in range(2):
     Y=twogrid(A,P,Ac,fine.M@Z,Z+.5*P@(V-U),3);a=update(rad,direct(fine,controls(fine,Z,Y,t+hh*dt/2,dt/2)),dt/2,lam);rad=a;Z=Y
   else:
    Z=twogrid(A,P,Ac,(fine.M-.5*dt*fine.K)@W,W+P@(V-U),3);C=-.5*dt*fine.mass.solve(fine.K@(Z-W));a=update(rad,direct(fine,controls(fine,W,Z,t,dt)),dt,lam);b=update(rad,direct(fine,controls(fine,W,Z,t,dt,C)),dt,lam);rad=np.minimum(a,b)
   q=norm(Z-P@V,fine.M);upper=min(plain.min(),q+rad.min());lower=max(0,q-rad.min())
   for k in range(4):
    if step==0 and k==0:
     for _ in range(2):R=fr.solve(r.M@R)
    else:R=fr.solve((r.M-dt/8*r.K)@R)
   for k in range(2):
    if step==0 and k==0:
     for _ in range(2):S=fs.solve(s.M@S)
    else:S=fs.solve((s.M-dt/4*s.K)@S)
   err=norm(R-Pr@V,r.M);err2=norm(S-P@V,s.M);refgap=norm(R-Q@S,r.M);corr=norm(R-Pwr@Z,r.M);rows.append(dict(case=name,n=n,dt=dt,event=j,step=step,t=t+dt,reference_error=err,reference_error_2x=err2,reference_gap=refgap,corrected_reference_error=corr,scalar=plain.min(),retained=upper,lower=lower,remainder=rad.min(),reference_dof=len(r.p),primary_dof=len(m.p)));U=V;W=Z;t+=dt
  old=m;oldf=fine;oldr=r;olds=s
 return rows
if __name__=='__main__':
 seqs={'L':[[1,1],[2,1],[3,1]],'stair':[[1,1,1],[2,1,1],[3,2,1]],'U':[[1,1,1],[2,1,2],[3,1,3]]};rows=[]
 for name,seq in seqs.items():
  for n in [4,8]:
   for dt in [.025,.0125]:
    rows+=run(name,seq,n,dt);print(name,n,dt,flush=True)
 df=pd.DataFrame(rows);df.to_csv(OUT/'irregular_startup.csv',index=False);print('rows',len(df),'checks',sum(df.retained>=df.reference_error),'lower checks',sum(df.lower<=df.reference_error),'rem checks',sum(df.remainder>=df.corrected_reference_error));print(df[['scalar','retained']].div(df.reference_error,axis=0).agg(['median','max']));print('reduction',(1-df.retained/df.scalar).median(),'refgap relative', (df.reference_gap/df.reference_error).median(),'max', (df.reference_gap/df.reference_error).max(),'fine corrected error ratio', (df.reference_error/df.corrected_reference_error).median());print('improved',sum(df.retained<df.scalar-1e-12))
