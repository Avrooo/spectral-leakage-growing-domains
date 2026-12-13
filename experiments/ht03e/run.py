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
for case in ['step','hetero']:
 for n in [8,16,32,64] if case=='step' else [8,16,32]:
  p,C=box_mesh((n,n));X=p[C];old=X.mean(axis=1)[:,1]<.5;w=np.where(old[:,None],0. if case=='step' else .15+.2*X[:,:,0]+.1*X[:,:,1],1. if case=='step' else 1+.1*X[:,:,0]);w=np.broadcast_to(w,C.shape).copy();c=np.where(old,1.,3.) if case=='hetero' else np.ones(len(C));k=np.where(old,1.,2.) if case=='hetero' else np.ones(len(C));M,K,*_=assemble(p,C,c=c,k=k,robin=robin);lam=1/(max(c)*(.5+.5/min(k)));out,times,vol,b=projections(p,C,M,c,w);area,diam=patches(p,C,vol)
  for method,u in out.items():
   d=w-u[C];delta,upper,loc,rem=cert(p,C,c,min(k),d,vol,lam,area,diam);lower=fine_lower(p,C,d,c,k,n) if n<=32 else None
   if lower is not None:assert lower<=upper+1e-10
   report('single',case=case,n=n,method=method,delta=delta,negative_upper=upper,negative_lower=lower,ratio_to_naive=upper*np.sqrt(lam)/delta,lag_ratio=min(1,upper/(np.sqrt(2*np.e*.02)*delta*np.exp(-lam*.02))),local=loc,remainder=rem,heat=abs(np.ones(len(p))@M@u-b.sum()),overshoot=max(0,u.max()-w.max(),w.min()-u.min()),ms=times[method]*1000)
# Positive-time propagation of the isolated activation defect in a finer space.
# Exact-in-time semidiscrete spectral propagation, independent of the coarse time integrator.
from scipy.linalg import eigh
for n in [8,16]:
 p,C=box_mesh((n,n));old=p[C].mean(axis=1)[:,1]<.5;w=np.broadcast_to(np.where(old[:,None],0.,1.),C.shape).copy();c=k=np.ones(len(C));M,K,*_=assemble(p,C,robin=robin);out,_,vol,b=projections(p,C,M,c,w);area,diam=patches(p,C,vol)
 for ref in [2,3]:
  for method in ['consistent','global_qp']:
   d=w-out[method][C];delta,upper,*_=cert(p,C,c,1.,d,vol,1.,area,diam);Mf,Kf,bf=fine_lower(p,C,d,c,k,n,ref,True);ev,V=eigh(Kf.toarray(),Mf.toarray(),check_finite=False);coeff=V.T@bf
   for tau in [.002,.02,.1]:
    actual=np.linalg.norm(coeff*np.exp(-ev*tau));naive=delta*np.exp(-tau);mu=max(1.,1/(2*tau));bound=min(naive,upper*np.sqrt(mu)*np.exp(-mu*tau));assert actual<=bound+1e-10
    report('propagation',n=n,ref=ref,method=method,tau=tau,reference=actual,naive=naive,bound=bound,effectivity=bound/actual,reduction=naive/bound)
p,C=box_mesh((20,20));cy=p[C].mean(axis=1)[:,1]
for method in ['consistent','lumped','global_qp','local_qp']:
 old_full=np.zeros(len(p));he=[];bal=[];en=[];top=[];per=[];ov=[];de=[]
 for j in range(1,17):
  h=.2+j*.05;sel=cy<h;P,T,ids=active_mesh(p,C,sel);orig=C[sel];old=cy[sel]<h-.05-1e-9;c=np.ones(len(T));w=np.where(old[:,None],old_full[orig],1+.15*np.sin(2*np.pi*P[T][:,:,0]));M,K,faces,measure,vol=assemble(P,T,c=c,robin=robin);out,_,_,b=projections(P,T,M,c,w);v=out[method];d=w-v[T];de.append(np.sqrt(vol@((d@N.T)**2@W)));he.append(abs(np.ones(len(P))@M@v-b.sum()));ov.append(max(0,v.max()-w.max(),w.min()-v.min()));top.append(abs(measure[np.isclose(P[faces].mean(axis=1)[:,1],h)].sum()-1));per.append(abs(measure.sum()-2*(1+h)));s=ThetaSolver(M,K)
  for _ in range(2):
   dt=.0025;un=s.step(v,dt);diff=un-v;bal.append(abs(np.ones(len(P))@(M@diff+dt*K@un)));en.append(abs(.5*(un@M@un-v@M@v+diff@M@diff)+dt*un@K@un));v=un
  old_full[ids]=v
 report('repeated',method=method,events=16,heat=max(he),balance=max(bal),energy=max(en),top=max(top),perimeter=max(per),overshoot=max(ov),sum_defect=sum(de),final_heat=np.ones(len(P))@M@v)
fields=list(dict.fromkeys(k for row in rows for k in row))
with open(OUT/'results.csv','w') as f:
 wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rows)
