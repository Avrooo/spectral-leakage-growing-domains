"""HT05 controlled ablation, common primary solver and exact manufactured truth.
Fine-grid dual norm is a diagnostic LOWER approximation, not a continuum certificate.
"""
import numpy as np
from scipy.sparse.linalg import splu
from numpy.polynomial.legendre import leggauss
from run import Model,mesh,exact,transfer,write
from retained import embedding
from audit import bracket
xx,ww=leggauss(12);s=(xx+1)/2;ww=ww/2;bern=np.stack([(1-s)**2,2*s*(1-s),s*s],1)

def run(name,seq,n,dt):
 t=0.;old=None;rows=[];bounds={k:0. for k in ['original','integrated','bracket','optimized','dual_diagnostic']};opts=np.array([.25,.5,.75,1.,1.25,1.5,1.75,2.]);opt=np.zeros(len(opts))
 for j,h in enumerate(seq):
  m=Model(*mesh(h,n));fine=Model(*mesh(h,2*n));P=embedding(m,fine,n);Kf=splu(fine.K.tocsc());lam=m.lam;lam2=max(lam,bracket(h)[0]-1e-12)
  if old is None:U=m.mass.solve(m.load(exact(m.Q,0)));delta=m.l2(exact(m.Q,0)-m.eval(U))
  else:U,delta,_=transfer(old,U,m,t,n)
  for k in bounds:bounds[k]+=delta
  opt+=delta
  fac=splu((m.M+dt*m.K).tocsc())
  for step in range(round(.1/dt)):
   start_error=m.l2(exact(m.Q,t)-m.eval(U));f0,g0=m.data(t);f1,g1=m.data(t+dt);fm,gm=m.data(t+dt/2);V=fac.solve(m.M@U+dt*m.load(f1,g1));Ut=(V-U)/dt
   cs=[(U,f0,g0),((U+V)/2,2*fm-(f0+f1)/2,2*gm-(g0+g1)/2),(V,f1,g1)]
   m.lam=lam;eta=np.array([m.eta(v,Ut,f,g) for v,f,g in cs]);m.lam=lam2;eta2=np.array([m.eta(v,Ut,f,g) for v,f,g in cs]);m.lam=lam
   ff0,gg0=fine.data(t);ff1,gg1=fine.data(t+dt);ffm,ggm=fine.data(t+dt/2);VV=[P@U,P@((U+V)/2),P@V];ff=[ff0,2*ffm-(ff0+ff1)/2,ff1];gg=[gg0,2*ggm-(gg0+gg1)/2,gg1];r=np.stack([fine.load(f,g)-fine.M@(P@Ut)-fine.K@v for v,f,g in zip(VV,ff,gg)],1);Q=r.T@Kf.solve(r);dn=np.sqrt(np.maximum(0,np.einsum('qi,ij,qj->q',bern,Q,bern)));env=bern@eta;env2=bern@eta2
   # integrated polynomial upper envelope; exponential weight bounded above using monotone right-end bins (32 bins, Gauss 3 exactly integrates quartic).
   zz,zw=leggauss(3);q=(np.arange(32)[:,None]+(zz+1)/2)/32;wb=np.broadcast_to(zw/64,q.shape);b=np.stack([(1-q)**2,2*q*(1-q),q*q],-1)
   def safe_int(values,rate):return dt*np.sum(wb*np.exp(-rate*dt*(1-(np.arange(32)+1)[:,None]/32))*(b@values)**2)
   def update(B,rate,I):return np.sqrt(np.exp(-rate*dt)*B*B+I)
   weight=-np.expm1(-lam*dt)/lam
   bounds['original']=update(bounds['original'],lam,weight*max(eta)**2)
   bounds['integrated']=update(bounds['integrated'],lam,safe_int(eta,lam))
   bounds['bracket']=update(bounds['bracket'],lam2,safe_int(eta2,lam2))
   for k,eps in enumerate(opts):
    rate=(2-eps)*lam2;opt[k]=update(opt[k],rate,safe_int(eta2,rate)/eps)
   bounds['optimized']=min(opt.min(),bounds['bracket'])
   # fine-space dual norm deliberately not a certificate
   Id=dt*np.sum(ww*np.exp(-lam2*dt*(1-s))*dn**2)
   bounds['dual_diagnostic']=update(bounds['dual_diagnostic'],lam2,Id)
   oracle=update(start_error,lam2,Id)
   err=m.l2(exact(m.Q,t+dt)-m.eval(V));rows.append(dict(case=name,n=n,dt=dt,event=j,step=step,t=t+dt,error=err,**bounds,oracle_fine_dual=oracle,flux_to_fine_dual=np.sqrt(np.sum(ww*env2**2)/np.sum(ww*dn**2)),lam=lam,lam2=lam2,eps=opts[np.argmin(opt)]));U=V;t+=dt
  old=m
 return rows
if __name__=='__main__':
 seqs={'L':[[1,1],[2,1],[3,1]],'stair':[[1,1,1],[2,1,1],[3,2,1]],'U':[[1,1,1],[2,1,2],[3,1,3]]};rows=[]
 for name,seq in seqs.items():
  for n in [4,8,12]:
   for dt in [.025,.0125]:rows+=run(name,seq,n,dt)
  print(name,flush=True)
 write('ablation.csv',rows)
