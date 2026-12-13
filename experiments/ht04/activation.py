import numpy as np, csv, time
from pathlib import Path
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull
from numpy.polynomial.legendre import leggauss
from thermal_fem import *
OUT=Path(__file__).parent; rows=[]
def report(test,**k):
 rows.append(dict(test=test,**k)); print(test,k,flush=True)
r,w=leggauss(4);r=(r+1)/2;w=w/2
x,y=np.meshgrid(r,r,indexing='ij');N=np.stack([(1-x)*(1-y),x,(1-x)*y],axis=-1).reshape(-1,3);W=(2*np.outer(w,w)*(1-x)).ravel()
def acc(C,v,n):return np.bincount(C.ravel(),weights=v.ravel(),minlength=n)
def robin(X):return np.where(np.isclose(X[:,1],0),2.,.35)
def rhs(p,C,c,w):
 vol,_=geometry(p,C);return vol,acc(C,(vol*c)[:,None]/12*(w+w.sum(axis=1)[:,None]),len(p))
def proj(x,m,H,L,U):
 a=np.min(x-U);b=np.max(x-L)
 for _ in range(44):
  q=(a+b)/2;v=np.clip(x-q,L,U)
  if m@v>H:a=q
  else:b=q
 return np.clip(x-(a+b)/2,L,U)
def projections(p,C,M,c,w):
 vol,b=rhs(p,C,c,w);m=np.asarray(M.sum(axis=1)).ravel();H=b.sum();out={};times={}
 t=time.perf_counter();out['consistent']=spsolve(M,b);times['consistent']=time.perf_counter()-t
 t=time.perf_counter();out['lumped']=b/m;times['lumped']=time.perf_counter()-t
 lo=np.full(len(p),np.inf);hi=np.full(len(p),-np.inf);np.minimum.at(lo,C.ravel(),np.repeat(w.min(axis=1),3));np.maximum.at(hi,C.ravel(),np.repeat(w.max(axis=1),3))
 for name,L,U in [('global_qp',np.full(len(p),w.min()),np.full(len(p),w.max())),('local_qp',lo,hi)]:
  t=time.perf_counter();v=b/m
  for it in range(250):
   z=proj(v-(M@v-b)/m,m,H,L,U)
   if np.max(abs(z-v))<2e-12:v=z;break
   v=z
  assert abs(m@v-H)<1e-10 and np.max(abs(proj(v-(M@v-b)/m,m,H,L,U)-v))<1e-10
  out[name]=v;times[name]=time.perf_counter()-t
 return out,times,vol,b

def patches(p,C,vol):
 area=acc(C,np.broadcast_to(vol[:,None],C.shape),len(p));js=[[] for _ in p]
 for j,ids in enumerate(C):
  for i in ids:js[i].append(j)
 diam=np.empty(len(p))
 for i,j in enumerate(js):
  a=p[np.unique(C[j])];assert abs(ConvexHull(a).volume-area[i])<1e-10
  diam[i]=np.max(np.linalg.norm(a[:,None]-a[None,:],axis=2))
 return area,diam

def cert(p,C,c,k,d,vol,lam,area,diam):
 dq=d@N.T;g=c[:,None,None]*dq[:,:,None]*N[None,:,:];ri=acc(C,vol[:,None]*np.einsum('q,eqi->ei',W,g),len(p));mean=ri/area
 var=acc(C,vol[:,None]*np.einsum('q,eqi->ei',W,(g-mean[C][:,None,:])**2),len(p));loc=np.sqrt(3*np.sum((diam/np.pi)**2*var)/k)
 rem=mean[C].sum(axis=1);rm=vol@rem/vol.sum();fl=np.sqrt(vol@((rem-rm)**2));D=np.linalg.norm(np.ptp(p,axis=0));glob=min(D/np.pi/np.sqrt(k),1/np.sqrt(lam*min(c)))*fl+abs(rm)*np.sqrt(vol.sum()/(lam*min(c)))
 delta=np.sqrt((vol*c)@((dq*dq)@W));return delta,min(delta/np.sqrt(lam),loc+glob),loc,glob

def fine_lower(p,C,d,c,k,n,ref=2,return_system=False):
 P,F=box_mesh((n*ref,n*ref));cent=P[F].mean(axis=1);ij=np.minimum((cent*n).astype(int),n-1);rel=cent*n-ij;ids=(ij[:,0]*n+ij[:,1])*2+(rel[:,1]>rel[:,0]);X=p[C[ids]];J=X[:,1:]-X[:,:1];q=np.einsum('evi,eij->evj',P[F]-X[:,:1],np.linalg.inv(J));B=np.concatenate([1-q.sum(axis=2,keepdims=True),q],axis=2);assert B.min()>-1e-9
 vals=np.einsum('evi,ei->ev',B,d[ids]);M,K,*_=assemble(P,F,c=c[ids],k=k[ids],robin=robin);_,b=rhs(P,F,c[ids],vals);return (M,K,b) if return_system else np.sqrt(max(0,b@spsolve(K,b)))
