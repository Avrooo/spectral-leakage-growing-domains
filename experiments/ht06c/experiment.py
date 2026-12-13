"""Eigen-free retained-error correction, manufactured growing-domain test."""
import numpy as np,time,sys
from scipy.sparse.linalg import splu
from numpy.polynomial.legendre import leggauss
from run import Model,mesh,exact,transfer,norm,write,W as qw
from retained import embedding,extended
from audit import bracket
EPS=np.array([.25,.5,.75,1,1.25,1.5,1.75,2.]); z,w=leggauss(3);s=(np.arange(32)[:,None]+(z+1)/2)/32;wb=np.broadcast_to(w/64,s.shape);B=np.stack([(1-s)**2,2*s*(1-s),s*s],-1)
def controls(m,U,V,t,dt,C=None):
 f0,g0=m.data(t);f1,g1=m.data(t+dt);fm,gm=m.data(t+dt/2);D=(V-U)/dt
 if C is None:C=np.zeros_like(U)
 return [(U,D-C/dt,f0,g0),((U+V-C)/2,D,2*fm-(f0+f1)/2,2*gm-(g0+g1)/2),(V,D+C/dt,f1,g1)]
def update(old,eta,dt,lam):
 rates=(2-EPS)*lam;env=(B@eta)**2
 I=dt*np.sum(wb[None,:,:]*np.exp(-rates[:,None,None]*dt*(1-(np.arange(32)+1)[None,:,None]/32))*env[None,:,:],axis=(1,2))
 return np.sqrt(np.exp(-rates*dt)*old**2+I/EPS)
def direct(m,cs):return np.array([m.eta(*c) for c in cs])
def twogrid(A,P,fac,b,x,k):
 D=A.diagonal()
 for _ in range(k):
  x=x+.65*(b-A@x)/D;x=x+P@fac.solve(P.T@(b-A@x));x=x+.65*(b-A@x)/D
 return x
def completion(m,P,Kc,cs,eta):
 lo=[];hi=[]
 for j,(U,Ut,f,g) in enumerate(cs):
  r=m.load(f,g)-m.M@Ut-m.K@U;y=twogrid(m.K,P,Kc,r,np.zeros_like(r),1);L=2*r@y-y@(m.K@y);rem=m.eta(U+y,Ut,f,g);up=L+rem**2
  assert up>=-1e-11
  lo.append(np.sqrt(max(0,L)));hi.append(min(eta[j],np.sqrt(max(0,up))))
 return np.array(lo),np.array(hi)
def run(name,seq,n,dt,cycles=0,quad=False,comp=False):
 t=0.;old=None;rows=[];plain=np.zeros(8);coupled=np.zeros(8);rad=np.zeros(8);times=dict(setup=0.,primary=0.,scalar_cert=0.,correction=0.,correction_cert=0.,completion_time=0.)
 for j,h in enumerate(seq):
  tic=time.perf_counter();m=Model(*mesh(h,n));lam=max(m.lam,bracket(h)[0]-1e-12);m.lam=lam;fac=splu((m.M+dt*m.K).tocsc());times['setup']+=time.perf_counter()-tic;tic=time.perf_counter()
  if old is None:U=m.mass.solve(m.load(exact(m.Q,0)));delta=m.l2(exact(m.Q,0)-m.eval(U))
  else:U,delta,_=transfer(old,U,m,t,n)
  plain+=delta;coupled+=delta;times['primary']+=time.perf_counter()-tic;cross_gain=0.
  if cycles:
   tic=time.perf_counter();fine=Model(*mesh(h,2*n));fine.lam=lam;P=embedding(m,fine,n);A=(fine.M+.5*dt*fine.K).tocsr();Ac=splu((P.T@A@P).tocsc());Kc=splu((P.T@fine.K@P).tocsc()) if comp else None;times['setup']+=time.perf_counter()-tic;tic=time.perf_counter()
   w0=exact(fine.Q,0) if old is None else extended(oldf,W,fine,t,2*n);W=fine.mass.solve(fine.load(w0));rad+=fine.l2(w0-fine.eval(W))
   if old is not None:
    oldq=oldW-oldP@oldU;Jq=extended(oldf,oldq,fine,t,2*n)-extended(oldf,np.zeros_like(oldq),fine,t,2*n);d=extended(oldf,oldP@oldU,fine,t,2*n)-fine.eval(P@U);cross=np.sum(fine.vol*((Jq*d)@qw));dd=fine.l2(d);signed=np.sqrt(max(0,oldbest**2+2*cross+2*oldrad*dd+dd**2));prev=coupled.min();coupled=np.minimum(coupled,signed);cross_gain=max(0,prev-coupled.min())
   times['correction']+=time.perf_counter()-tic
  for step in range(round(.1/dt)):
   tic=time.perf_counter();f1,g1=m.data(t+dt);V=fac.solve(m.M@U+dt*m.load(f1,g1));times['primary']+=time.perf_counter()-tic;tic=time.perf_counter();eta=direct(m,controls(m,U,V,t,dt));plain=update(plain,eta,dt,lam);coupled=update(coupled,eta,dt,lam);times['scalar_cert']+=time.perf_counter()-tic
   err=m.l2(exact(m.Q,t+dt)-m.eval(V));base=plain.min();out=dict(case=name,n=n,dt=dt,event=j,step=step,t=t+dt,dof=len(m.p),cycles=cycles,quadratic=quad,completion=comp,error=err,base=base,corrected_error=np.nan,correction_norm=np.nan,remainder=np.nan,candidate=base,bound=base,lower=0.,cross_gain=cross_gain if step==0 else 0.,completion_ratio=np.nan,completion_lower_ratio=np.nan,quadratic_selected=False)
   if cycles:
    tic=time.perf_counter();ff0,gg0=fine.data(t);ff1,gg1=fine.data(t+dt);F0=fine.load(ff0,gg0);F1=fine.load(ff1,gg1);rhs=(fine.M-.5*dt*fine.K)@W+.5*dt*(F0+F1);Z=twogrid(A,P,Ac,rhs,W+P@(V-U),cycles);C=.5*dt*fine.mass.solve(F1-F0-fine.K@(Z-W)) if quad else None;times['correction']+=time.perf_counter()-tic
    tic=time.perf_counter();csuse=controls(fine,W,Z,t,dt);euse=direct(fine,csuse);ra=update(rad,euse,dt,lam);chosen=ra;usequad=False
    if quad:
     csq=controls(fine,W,Z,t,dt,C);eq=direct(fine,csq);rq=update(rad,eq,dt,lam);chosen=np.minimum(ra,rq)
     if rq.min()<ra.min():csuse=csq;euse=eq;usequad=True
    times['correction_cert']+=time.perf_counter()-tic;ratio=loratio=np.nan
    if comp:
     tic=time.perf_counter();lo,hi=completion(fine,P,Kc,csuse,euse);chosen=np.minimum(chosen,update(rad,hi,dt,lam));ratio=np.linalg.norm(hi)/np.linalg.norm(euse);loratio=np.linalg.norm(lo)/np.linalg.norm(hi);times['completion_time']+=time.perf_counter()-tic
    rad=chosen;qnorm=norm(Z-P@V,fine.M);radius=rad.min();candidate=qnorm+radius;best=min(base,candidate,coupled.min());coupled=np.minimum(coupled,best);ce=fine.l2(exact(fine.Q,t+dt)-fine.eval(Z));out.update(corrected_error=ce,correction_norm=qnorm,remainder=radius,candidate=candidate,bound=best,lower=max(0.,qnorm-radius),completion_ratio=ratio,completion_lower_ratio=loratio,quadratic_selected=usequad)
    assert ce<=radius+1e-10 and err<=best+1e-10 and err+1e-10>=out['lower'],out
    oldrad=radius;oldbest=best;W=Z
   assert err<=base+1e-10,out
   rows.append(out);U=V;t+=dt
  old=m
  if cycles:oldf=fine;oldW=W.copy();oldP=P;oldU=U.copy()
 return rows,dict(case=name,n=n,dt=dt,cycles=cycles,quadratic=quad,completion=comp,**times,total=sum(times.values()))
if __name__=='__main__':
 seqs={'L':[[1,1],[2,1],[3,1]],'stair':[[1,1,1],[2,1,1],[3,2,1]],'U':[[1,1,1],[2,1,2],[3,1,3]]};rows=[];tim=[];modes=[(0,False,False),(1,False,False),(3,True,False),(3,True,True)];ns=[4] if '--quick' in sys.argv else [4,8,12];ds=[.025] if '--quick' in sys.argv else [.025,.0125]
 for name,seq in seqs.items():
  for n in ns:
   for dt in ds:
    for k,q,c in modes:
     r,s=run(name,seq,n,dt,k,q,c);rows+=r;tim.append(s);print(name,n,dt,k,q,c,'time',round(s['total'],3),'final effectivity',round(r[-1]['bound']/r[-1]['error'],3),flush=True)
 write('results.csv',rows);write('timing.csv',tim)
