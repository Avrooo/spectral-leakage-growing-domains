"""Integrated retained correction, continuum residual fallback. No eigenvalue gap needed."""
import numpy as np,time
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh,splu
from run import Model,mesh,lookup,exact,norm,write
from audit import bracket

def embedding(coarse,fine,n):
 ids=lookup(coarse.p,n);rr=[];cc=[];vv=[]
 for i,p in enumerate(fine.p):
  a=np.rint(2*n*p).astype(int);lo=a//2;hi=(a+1)//2
  if np.all(lo==hi):rr.append(i);cc.append(ids[tuple(lo)]);vv.append(1.)
  else:
   for q in [lo,hi]:rr.append(i);cc.append(ids[tuple(q)]);vv.append(.5)
 return coo_matrix((vv,(rr,cc)),shape=(len(fine.p),len(coarse.p))).tocsr()
def extended(old,U,new,t,n):
 oldlookup=lookup(old.p,n);ids=np.array([oldlookup.get(tuple(np.rint(x*n).astype(int)),-1) for x in new.p]);oldset={tuple(sorted(tuple(np.rint(x*n).astype(int)) for x in z)) for z in old.X};mask=np.array([tuple(sorted(tuple(np.rint(x*n).astype(int)) for x in z)) in oldset for z in new.X]);v=exact(new.Q,t);from run import N;v[mask]=U[ids[new.C[mask]]]@N.T;return v

def residual_step(m,U,V,t,dt,bound):
 f0,g0=m.data(t);f1,g1=m.data(t+dt);fm,gm=m.data(t+dt/2);Ut=(V-U)/dt
 a=m.eta(U,Ut,f0,g0);b=m.eta(V,Ut,f1,g1);c=m.eta((U+V)/2,Ut,2*fm-(f0+f1)/2,2*gm-(g0+g1)/2)
 decay=np.exp(-m.lam*dt);weight=-np.expm1(-m.lam*dt)/m.lam
 integ=min(weight*max(a,b,c)**2,dt/3*(a*a+b*b+c*c))
 return np.sqrt(decay*bound**2+integ)

def run(name,seq,n,rank,dt=.025):
 rows=[];t=0;old=None;start=time.perf_counter()
 for j,h in enumerate(seq):
  m=Model(*mesh(h,n));fine=Model(*mesh(h,2*n));lam=max(m.lam,bracket(h)[0]-1e-12);m.lam=fine.lam=lam;P=embedding(m,fine,n)
  rho,Q=eigsh(fine.K,k=rank,M=fine.M,sigma=0,which='LM');i=np.argsort(rho);rho=rho[i];Q=Q[:,i]
  if old is None:
   U=m.mass.solve(m.load(exact(m.Q,t)));v=exact(fine.Q,t);plain=m.l2(exact(m.Q,t)-m.eval(U))
  else:
   v0=extended(old,U,m,t,n);U=m.mass.solve(m.load(v0));plain+=m.l2(v0-m.eval(U));v=extended(oldf,W,fine,t,2*n)
  alpha=Q.T@fine.load(v-fine.eval(P@U));W=P@U+Q@alpha
  jump=fine.l2(v-fine.eval(W));rem=jump if j==0 else rem+jump
  fac=splu((m.M+dt*m.K).tocsc());E=Q.T@fine.M@P;H=Q.T@fine.K@P
  for step in range(round(.1/dt)):
   f1,g1=m.data(t+dt);V=fac.solve(m.M@U+dt*m.load(f1,g1))
   ff0,gg0=fine.data(t);ff1,gg1=fine.data(t+dt)
   rhs=.5*(Q.T@fine.load(ff0,gg0)+Q.T@fine.load(ff1,gg1))-E@(V-U)/dt-H@((U+V)/2)
   beta=((1-dt*rho/2)*alpha+dt*rhs)/(1+dt*rho/2);Z=P@V+Q@beta
   rem=residual_step(fine,W,Z,t,dt,rem);plain=residual_step(m,U,V,t,dt,plain)
   err=m.l2(exact(m.Q,t+dt)-m.eval(V));candidate=np.linalg.norm(beta)+rem;rows.append(dict(case=name,n=n,rank=rank,event=j,t=t+dt,error=err,scalar=plain,retained=candidate,bound=min(candidate,plain),corrected_error=fine.l2(exact(fine.Q,t+dt)-fine.eval(Z)),remainder=rem,elapsed_ms=(time.perf_counter()-start)*1000))
   U=V;W=Z;alpha=beta;t+=dt
  old=m;oldf=fine
 return rows
if __name__=='__main__':
 seqs={'L':[[1,1],[2,1],[3,1]],'stair':[[1,1,1],[2,1,1],[3,2,1]],'U':[[1,1,1],[2,1,2],[3,1,3]]};rows=[]
 for name,seq in seqs.items():
  for n in [4,8]:
   for rank in [4,12]:rows+=run(name,seq,n,rank)
  print(name,flush=True)
 write('retained.csv',rows)
