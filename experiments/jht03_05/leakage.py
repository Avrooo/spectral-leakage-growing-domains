"""One-event spectral leakage bound; exact-arithmetic theorem, float tests."""
from heterogeneous import *
import pandas as pd
from scipy.linalg import eigvalsh

def leakage_gram(oldax,ax,L,m):
 a,p,n=ax; a=a[:m,None];p=p[:m,None];n=n[:m,None]
 def I(q,phase):return L*np.sinc(q*L/(2*np.pi))*np.cos(q*L/2-phase)
 G=.5*(I(a-a.T,p-p.T)+I(a+a.T,p+p.T))/(n*n.T)
 C=overlap(oldax,ax,L,m)
 return (G-C.T@C+ (G-C.T@C).T)/2

def beta(G,ev,cut,t):
 # ||S J Q||^2 <= exp(-2cut t) + lambda_max(D G D)
 # D_i^2=exp(-2 lambda_i t)-exp(-2cut t)
 tail=np.exp(-2*cut*t); d=np.sqrt(np.maximum(0,np.exp(-2*ev*t)-tail));
 return np.sqrt(max(0,tail+eigvalsh(d[:,None]*G*d[None,:])[-1]))

def run(c,n,dt,m,N=96):
 from spectral_complete import jump_norm
 lens=np.array([.5,.25,.25])*np.array(c);old=None;rad=0.;hist=0.;tail=np.zeros(len(EPS));hist0=0.;incoming=0.;t=0.;rows=[]; G=None
 for j in range(3):
  x=mesh(lens[:j+1],n);M,K=matrices(x);ax=eig(x[-1],N);ev=ax[0][:m]**2;cut=ax[0][m]**2;lam=ev[0]
  if old is None:
   u=np.full(len(x),.2);q=np.zeros(m);a=const(0,x[-1],.2,ax,N);initial=.2*np.sqrt(x[-1]);old_hist=0.;incoming=0.
  else:
   b=[0.,1.,.6][j];un,do,dd=transfer(old,u,x,b);cross=overlap(oldax,ax,old[-1],m);d=coeff(old,u,ax,m)+const(old[-1],x[-1],b,ax,m)-coeff(x,un,ax,m)
   total=jump_norm(old,u,x,un,b,oldax,q);qn=q@cross+d;G=leakage_gram(oldax,ax,old[-1],m);old_hist=hist;incoming=tail.min();hist0+=incoming;tail[:]=np.sqrt(max(0,total-qn@qn));q=qn;u=un
   a=oldcoeff@overlap(oldax,ax,old[-1],N)+const(old[-1],x[-1],b,ax,N);initial=np.linalg.norm(oldcoeff)+abs(b)*np.sqrt(x[-1]-old[-1])
  for step in range(round(.04/dt)):
   v=solve(M+dt*K,M@u,assume_a='pos');ut=(v-u)/dt;cu=coeff(x,u,ax,m);cv=coeff(x,v,ax,m);cd=(cv-cu)/dt;r0=-cd-ev*cu;r1=-cd-ev*cv
   es=np.sqrt(np.maximum(0,np.array([eta(x,u,ut)**2-np.sum(r0**2/ev),eta(x,v,ut)**2-np.sum(r1**2/ev)])))
   q=np.exp(-ev*dt)*(q+cu)-cv;tail=update(tail,es,dt,cut);hist0*=np.exp(-lam*dt);elapsed=(step+1)*dt
   slow=np.exp(-lam*elapsed);fac=min(slow,beta(G,ev,cut,elapsed)) if G is not None else slow
   hist=old_hist*slow+incoming*fac;known=np.hypot(np.linalg.norm(q),tail.min());bound=known+hist;baseline=known+hist0
   a=a*np.exp(-ax[0][:N]**2*dt);rad+=initial*np.exp(-ax[0][N]**2*dt) if step==0 else 0.;cf=coeff(x,v,ax,N);err=np.sqrt(max(0,v@M@v+a@a-2*cf@a));t+=dt
   assert err+rad<=bound+1e-8,(c,n,dt,m,j,step,err,bound)
   rows.append(dict(capacity=str(c),n=n,dt=dt,modes=m,event=j,step=step,error=err,reference_radius=rad,bound=bound,baseline=baseline,history=hist,history_baseline=hist0,contraction=fac,scalar_contraction=slow));u=v
  old=x;oldax=ax;oldcoeff=a
 return rows
if __name__=='__main__':
 rows=[]
 for c in [(1,1,1),(1,3,.5)]:
  for n in [4,8,16]:
   for dt in [.01,.005,.0025]:
    for m in [4,8,16,32]:rows+=run(c,n,dt,m)
 df=pd.DataFrame(rows);df.to_csv(OUT/'leakage.csv',index=False);g=df[df.event>0].copy();g['reduction']=1-g.bound/g.baseline;g['eff']=g.bound/g.error;g['old_eff']=g.baseline/g.error
 print(g.groupby('modes')[['reduction','eff','old_eff']].median());print('max reduction',g.reduction.max(),'improved',sum(g.reduction>1e-10),'checks',len(df))
