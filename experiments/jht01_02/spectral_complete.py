"""Resolved complete-error certificate on transformed 1D benchmark.
Exact analytic modes, exact low-mode residual evolution. Unknown inherited
error contracts globally; new unresolved contributions stay in high modes.
Bounds mathematical in exact arithmetic, ordinary double precision here.
"""
from heterogeneous import *

def jump_norm(x,u,xnew,v,b,oldax,q):
 p=len(x); M0,_=matrices(x); Md,_=matrices(xnew[p-1:]); do=u-v[:p]; dd=b-v[p-1:]; val=do@M0@do+dd@Md@dd
 return max(0,val+q@q+2*q@coeff(x,do,oldax,len(q)))

def run_s(c,n,dt,m,N=96):
 lens=np.array([.5,.25,.25])*np.array(c); old=None; rad=0.; hist=0.; tail=np.zeros(len(EPS)); t=0.; rows=[]
 for j in range(3):
  x=mesh(lens[:j+1],n); M,K=matrices(x); ax=eig(x[-1],N); ev=ax[0][:m]**2; cut=ax[0][m]**2-1e-12; lam=ev[0]-1e-12
  if old is None:
   u=np.full(len(x),.2); q=np.zeros(m); a=const(0,x[-1],.2,ax,N); initial=.2*np.sqrt(x[-1])
  else:
   b=[0.,1.,.6][j]; un,do,dd=transfer(old,u,x,b)
   # project zero-extended known error + exact numerical activation defect
   cross=overlap(oldax,ax,old[-1],m); d=coeff(old,u,ax,m)+const(old[-1],x[-1],b,ax,m)-coeff(x,un,ax,m)
   total=jump_norm(old,u,x,un,b,oldax,q); qn=q@cross+d
   hist+=tail.min();tail[:]=np.sqrt(max(0,total-qn@qn));q=qn;u=un
   a=oldcoeff@overlap(oldax,ax,old[-1],N)+const(old[-1],x[-1],b,ax,N);initial=np.linalg.norm(oldcoeff)+abs(b)*np.sqrt(x[-1]-old[-1])
  for step in range(round(.04/dt)):
   v=solve(M+dt*K,M@u,assume_a='pos'); ut=(v-u)/dt; cu=coeff(x,u,ax,m);cv=coeff(x,v,ax,m);cd=(cv-cu)/dt
   # high-frequency residual norms: exact dual residual norm from equilibrated flux minus known modal moments.
   e0=eta(x,u,ut);e1=eta(x,v,ut);r0=-cd-ev*cu;r1=-cd-ev*cv
   es=np.sqrt(np.maximum(0,np.array([e0**2-np.sum(r0**2/ev),e1**2-np.sum(r1**2/ev)])))
   q=np.exp(-ev*dt)*(q+cu)-cv
   tail=update(tail,es,dt,cut);hist*=np.exp(-lam*dt)
   # known and new unresolved components are orthogonal; inherited uncertainty may leak into either
   bound=np.hypot(np.linalg.norm(q),tail.min())+hist
   lower=max(0,np.linalg.norm(q)-hist)
   a=a*np.exp(-ax[0][:N]**2*dt);rad+=initial*np.exp(-ax[0][N]**2*dt) if step==0 else 0.;cf=coeff(x,v,ax,N);err=np.sqrt(max(0,v@M@v+a@a-2*cf@a));t+=dt
   assert err+rad<=bound+1e-8,(c,n,dt,m,j,step,err,bound)
   assert lower<=err-rad+1e-8
   rows.append(dict(capacity=str(c),n=n,dt=dt,modes=m,event=j,step=step,t=t,error=err,bound=bound,lower=lower,inherited=hist,high_tail=tail.min(),known=np.linalg.norm(q)))
   u=v
  old=x;oldax=ax;oldcoeff=a
 return rows
if __name__=='__main__':
 import pandas as pd
 rows=[]
 for c in [(1,1,1),(1,3,.5)]:
  for n in [4,8,16]:
   for dt in [.01,.005,.0025]:
    for m in [4,8,16,32]:rows+=run_s(c,n,dt,m)
 df=pd.DataFrame(rows);df.to_csv(OUT/'spectral_complete.csv',index=False); print('rows',len(df));print(df.assign(eff=df.bound/df.error).groupby('modes').eff.agg(['median','max']));print('end',df.groupby(['capacity','n','dt','modes']).tail(1).assign(eff=lambda x:x.bound/x.error).groupby('modes').eff.agg(['median','max']));print('lower high', ((df.lower>0)).sum())
