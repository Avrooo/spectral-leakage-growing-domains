import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np, csv, time
from pathlib import Path
from scipy.sparse import coo_matrix,bmat,diags
from scipy.sparse.linalg import splu,eigsh
from scipy.linalg import eigh
from numpy.polynomial.legendre import leggauss
from thermal_fem import box_mesh,active_mesh,assemble,geometry,scatter
OUT=Path(__file__).parent
r,w=leggauss(5); r=(r+1)/2; w=w/2
x,y=np.meshgrid(r,r,indexing='ij'); N=np.stack([(1-x)*(1-y),x,(1-x)*y],axis=-1).reshape(-1,3); W=(2*np.outer(w,w)*(1-x)).ravel(); B=np.stack([1-r,r],axis=1)

def exact(x,t):return (1+t+t*t)*(1+x[...,0]**2+.5*x[...,1]**2)
def grad(x,t):return (1+t+t*t)*x*np.array([2.,1.])
def source(x,t):return (1+2*t)*exact(x,0)-3*(1+t+t*t)
def norm(v,M):return np.sqrt(max(0,v@(M@v)))
class Model:
 def __init__(self,p,C):
  self.p,self.C=p,C;self.X=p[C]; self.vol,self.G=geometry(p,C); self.Q=np.einsum('qi,eid->eqd',N,self.X)
  self.M,self.K,*_=assemble(p,C,robin=lambda x:np.ones(len(x)))
  self.mass=splu(self.M.tocsc()); self.H=p[:,1].max();self.lam=1/(self.H+self.H**2/2)
  self.diam=np.max(np.linalg.norm(self.X[:,:,None,:]-self.X[:,None,:,:],axis=-1),axis=(1,2))
  es=np.sort(np.stack([C[:,[1,2]],C[:,[0,2]],C[:,[0,1]]],axis=1),axis=2)
  self.edges,idx,count=np.unique(es.reshape(-1,2),axis=0,return_inverse=True,return_counts=True);self.idx=idx.reshape(-1,3);self.bd=np.flatnonzero(count==1)
  sign=-np.ones(idx.size);_,first=np.unique(idx,return_index=True);sign[first]=1;self.sign=sign.reshape(-1,3)
  self.basis=(self.Q[:,:,None,:]-self.X[:,None,:,:])/(2*self.vol[:,None,None,None])*self.sign[:,None,:,None]
  loc=np.einsum('q,eqid,eqjd,e->eij',W,self.basis,self.basis,self.vol)
  self.length=np.linalg.norm(p[self.edges[:,0]]-p[self.edges[:,1]],axis=1)
  bd_diag=np.zeros(len(self.edges));bd_diag[self.bd]=1/self.length[self.bd]
  self.Bmat=scatter(self.idx,loc,len(self.edges))+diags(bd_diag)
  self.E=coo_matrix((self.sign.ravel(),(np.repeat(np.arange(len(C)),3),idx)),shape=(len(C),len(self.edges))).tocsr()
  self.fluxfac=splu(bmat([[self.Bmat,self.E.T],[self.E,None]],format='csc'))
  self.F=self.edges[self.bd];self.L=self.length[self.bd];self.FQ=np.einsum('qi,eid->eqd',B,p[self.F]);mid=p[self.F].mean(axis=1)
  tang=p[self.F[:,1]]-p[self.F[:,0]];normal=np.stack([tang[:,1],-tang[:,0]],axis=1)/self.L[:,None]; adj=first[self.bd]//3; flip=np.sum(normal*(mid-self.X[adj].mean(axis=1)),axis=1)<0;normal[flip]*=-1;self.normal=normal
 def load(self,vals,bvals=None):
  b=np.bincount(self.C.ravel(),weights=(self.vol[:,None]*np.einsum('q,eq,qi->ei',W,vals,N)).ravel(),minlength=len(self.p))
  if bvals is not None:b+=np.bincount(self.F.ravel(),weights=(self.L[:,None]*np.einsum('q,eq,qi->ei',w,bvals,B)).ravel(),minlength=len(self.p))
  return b
 def data(self,t):return source(self.Q,t), exact(self.FQ,t)+np.einsum('eqd,ed->eq',grad(self.FQ,t),self.normal)
 def l2(self,vals):return np.sqrt(np.sum(self.vol*((vals*vals)@W)))
 def eval(self,U):return U[self.C]@N.T
 def eta(self,U,Ut,f,g):
  R=f-self.eval(Ut);mean=R@W; G=np.einsum('ei,eid->ed',U[self.C],self.G); J=g-U[self.F]@B.T
  l=np.einsum('q,eqid,ed,e->ei',W,self.basis,G,self.vol)
  rhs=np.bincount(self.idx.ravel(),weights=l.ravel(),minlength=len(self.edges));rhs[self.bd]+=J@w
  sol=self.fluxfac.solve(np.r_[rhs,-self.vol*mean]);q=sol[:len(self.edges)]
  sigma=np.einsum('ei,eqid->eqd',q[self.idx],self.basis)
  a=np.sum(self.vol*(np.sum((sigma-G[:,None,:])**2,axis=2)@W)); b=np.sum(self.L*((J-q[self.bd,None]/self.L[:,None])**2@w))
  osc=np.sqrt(np.sum(self.vol*(self.diam/np.pi)**2*((R-mean[:,None])**2@W)))
  eq=np.sqrt(np.sum((self.E@q+self.vol*mean)**2/self.vol)/self.lam)
  return np.sqrt(a+b)+osc+eq

def mesh(heights,n):
 p,C=box_mesh((len(heights)*n,max(heights)*n),(len(heights),max(heights)));mid=p[C].mean(axis=1);return active_mesh(p,C,mid[:,1]<np.array(heights)[mid[:,0].astype(int)])[:2]
def lookup(p,n):return {tuple(np.rint(x*n).astype(int)):i for i,x in enumerate(p)}
def transfer(old,U,new,t,n):
 oldlookup=lookup(old.p,n); ids=np.array([oldlookup.get(tuple(np.rint(x*n).astype(int)),-1) for x in new.p]); # only elements in old domain, not just old vertices
 oldset={tuple(sorted(tuple(np.rint(x*n).astype(int)) for x in z)) for z in old.X}
 mask=np.array([tuple(sorted(tuple(np.rint(x*n).astype(int)) for x in z)) in oldset for z in new.X]); v=exact(new.Q,t);v[mask]=U[ids[new.C[mask]]]@N.T
 out=new.mass.solve(new.load(v));d=v-new.eval(out);return out,new.l2(d),d

def run_sequence(name,seq,n,dt):
 t=0.;bound=0.;rows=[];old=None
 for j,heights in enumerate(seq):
  p,C=mesh(heights,n);m=Model(p,C)
  if j==0:U=m.mass.solve(m.load(exact(m.Q,0)));delta=m.l2(exact(m.Q,0)-m.eval(U));bound=delta
  else:U,delta,_=transfer(old,U,m,t,n);bound+=delta
  fac=splu((m.M+dt*m.K).tocsc());Nstep=round(.1/dt);tstart=time.perf_counter()
  for step in range(Nstep):
   f0,g0=m.data(t);f1,g1=m.data(t+dt);V=fac.solve(m.M@U+dt*m.load(f1,g1));Ut=(V-U)/dt
   eta0=m.eta(U,Ut,f0,g0);eta1=m.eta(V,Ut,f1,g1);fm,gm=m.data(t+dt/2);etam=m.eta((U+V)/2,Ut,2*fm-(f0+f1)/2,2*gm-(g0+g1)/2)
   # exact integral upper bound using max endpoint of convex residual norm
   weight=-np.expm1(-m.lam*dt)/m.lam; bound=np.sqrt(np.exp(-m.lam*dt)*bound**2+weight*max(eta0,eta1,etam)**2)
   err=m.l2(exact(m.Q,t+dt)-m.eval(V));rows.append(dict(case=name,n=n,dt=dt,event=j,step=step,t=t+dt,dof=len(p),error=err,bound=bound,eta0=eta0,eta1=eta1,etam=etam,activation=delta if step==0 else 0,lambda_lower=m.lam));U=V;t+=dt
  old=m
 return rows

# spectral projector check on unit-cell union with Neumann bracketing, and gap-free reduced evolution.
def spectral(name,heights,n):
 p,C=mesh(heights,n);m=Model(p,C);r=sum(heights);cut=np.pi**2
 vals,V=eigsh(m.K,k=r,M=m.M,sigma=0,which='LM');i=np.argsort(vals);vals=vals[i];V=V[:,i];z=np.zeros(len(p));zg=np.zeros((len(m.F),len(w)))
 et=np.array([m.eta(V[:,i],z,vals[i]*m.eval(V[:,i]),zg) for i in range(r)])
 eps=np.sqrt(np.sum((np.sqrt(cut)/(cut-vals)*et)**2)) if vals.max()<cut else np.nan
 # exact continuum initial datum piecewise constant hot top region; projection to reduced modes
 d=(m.Q[...,1]>1).astype(float)-.3; b=m.load(d);alpha=V.T@b; delta=m.l2(d);rem=np.sqrt(max(0,delta**2-alpha@alpha))
 # residual of q(t)=sum alpha_i exp(-rho_i t) V_i; dual norm bounded by sum of modal residuals.
 # use e^2 energy inequality, integrate analytic exponential pair products.
 rows=[]
 for t in [.01,.05,.2,1.]:
  q=V@(alpha*np.exp(-vals*t));coeff=abs(alpha)*et; s=vals[:,None]+vals[None,:]-m.lam
  integ=np.exp(-m.lam*t)*np.sum(coeff[:,None]*coeff[None,:]*(-np.expm1(-s*t))/s)
  remainder=np.sqrt(np.exp(-m.lam*t)*rem**2+integ);base=delta*np.exp(-m.lam*t);ub=min(base,norm(q,m.M)+remainder)
  rows.append(dict(case=name,n=n,r=r,rho_max=vals.max(),cut=cut,projector_bound=eps,t=t,delta=delta,initial_tail=rem,base=base,gapfree_bound=ub,raw_gapfree=norm(q,m.M)+remainder))
 return rows

def write(name,rows):
 with open(OUT/name,'w') as f:wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
if __name__=='__main__':
 seqs={'L':[[1,1],[2,1],[3,1]],'stair':[[1,1,1],[2,1,1],[3,2,1]],'U':[[1,1,1],[2,1,2],[3,1,3]]};rows=[];sr=[];start=time.perf_counter()
 for name,seq in seqs.items():
  for n in [4,8,12]:
   for dt in [.025,.0125]:rows+=run_sequence(name,seq,n,dt)
   sr+=spectral(name,seq[-1],n)
   print(name,n,'done',flush=True)
 write('full_error.csv',rows);write('spectral.csv',sr);print('seconds',time.perf_counter()-start)
