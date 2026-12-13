"""Independent 1D P1 / analytical Robin-Neumann modal benchmark.
Physical c=a, k=1/a, y=int c dx transforms PDE to unit heat equation.
All tests ordinary floating point, not interval arithmetic.
"""
import numpy as np, csv
from scipy.linalg import solve
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss
from pathlib import Path
OUT=Path(__file__).parent
z,w=leggauss(5); z=(z+1)/2; w=w/2
EPS=np.array([.25,.5,1.,1.5,2.])
def eig(L,N):
 q=np.array([brentq(lambda v:v*L-i*np.pi-np.arctan(1/v), max(1e-12,i*np.pi/L),(i+.5)*np.pi/L,xtol=1e-13) for i in range(N+1)])
 p=np.arctan(1/q); norm=np.sqrt(L/2+(np.sin(2*(q*L-p))+np.sin(2*p))/(4*q)); return q,p,norm
# exact integrals of normalized cos modes times linear FE shapes
# F0 integral cos, F1 integral y*cos

def coeff(x,u,ax,N):
 q,p,n=ax; q=q[:N];p=p[:N];n=n[:N];a=x[:-1,None];b=x[1:,None];h=b-a
 sa=np.sin(a*q-p);sb=np.sin(b*q-p);ca=np.cos(a*q-p);cb=np.cos(b*q-p)
 I=(sb-sa)/q; J=h*sb/q+(cb-ca)/q**2
 return ((u[:-1,None]*I+(u[1:]-u[:-1])[:,None]*J/h).sum(0))/n

def const(a,b,value,ax,N):
 q,p,n=ax;return value*(np.sin(b*q[:N]-p[:N])-np.sin(a*q[:N]-p[:N]))/(q[:N]*n[:N])
def overlap(old,new,L,N):
 a,p,n=old; b,r,m=new; a=a[:N,None];p=p[:N,None];n=n[:N,None];b=b[None,:N];r=r[None,:N];m=m[None,:N]
 def I(q,phase):return L*np.sinc(q*L/(2*np.pi))*np.cos(q*L/2-phase)
 return .5*(I(a-b,p-r)+I(a+b,p+r))/(n*m)
def mesh(lens,n):return np.concatenate([[0.],np.cumsum(np.concatenate([np.full(n,L/n) for L in lens]))])
def matrices(x):
 h=np.diff(x);N=len(x); M=np.zeros((N,N));K=M.copy()
 for i,H in enumerate(h):
  M[i:i+2,i:i+2]+=H*np.array([[2,1],[1,2]])/6;K[i:i+2,i:i+2]+=np.array([[1,-1],[-1,1]])/H
 K[0,0]+=1;return M,K

def transfer(x,u,xnew,b):
 M,_=matrices(xnew);p=len(x);r=np.zeros(len(xnew));r[:p]=matrices(x)[0]@u;h=np.diff(xnew)[p-1:];r[p-1:-1]+=h*b/2;r[p:]+=h*b/2
 v=solve(M,r,assume_a='pos');do=u-v[:p];dd=b-v[p-1:];a=do@matrices(x)[0]@do;d=dd@matrices(xnew[p-1:])[0]@dd;return v,np.sqrt(max(0,a)),np.sqrt(max(0,d))
def eta(x,u,ut):
 h=np.diff(x);h0=h[:,None];v=ut[:-1,None];d=np.diff(ut)[:,None];integ=h*(ut[:-1]+ut[1:])/2;future=np.cumsum(integ[::-1])[::-1]-integ
 # sigma' = ut, sigma(L)=0, so sigma(y)=-integral_y^L ut.
 sig=-future[:,None]-h0*(v*(1-z)+d*(1-z*z)/2);grad=np.diff(u)/h
 return np.sqrt(np.sum(h*((sig-grad[:,None])**2@w))+(sig[0,0] - u[0] - h[0]*(ut[0]*z[0]+(ut[1]-ut[0])*z[0]**2/2))**2)
def update(B,es,dt,lam):
 # eta bound convex interpolation in time; simple upper weight bins with exact integration of square affine envelope.
 ss=np.arange(16)[:,None]/16+z/16;env=((1-ss)*es[0]+ss*es[1])**2;rate=(2-EPS)*lam
 I=dt*np.sum(np.exp(-rate[:,None,None]*dt*(1-(np.arange(16)+1)[None,:,None]/16))*env[None,:,:]*w[None,None,:]/16,axis=(1,2));return np.sqrt(np.exp(-rate*dt)*B**2+I/EPS)
def run(c,n,dt,N=96):
 lens=np.array([.5,.25,.25])*np.array(c); B=np.zeros(len(EPS)); Bs=B.copy(); prev=None; t=0.; rows=[]; rad=0.; oldax=None
 for j in range(3):
  x=mesh(lens[:j+1],n);M,K=matrices(x);ax=eig(x[-1],N);lam=ax[0][0]**2-1e-12
  if prev is None: u=np.full(len(x),.2);a=const(0,x[-1],.2,ax,N);initial_norm=.2*np.sqrt(x[-1]);delta=0.
  else:
   b=[0.,1.,.6][j];u,do,dd=transfer(prev,u,x,b);B+=np.hypot(do,dd);Bs=np.hypot(Bs+do,dd);a=oldcoeff@overlap(oldax,ax,prev[-1],N)+const(prev[-1],x[-1],b,ax,N);initial_norm=np.linalg.norm(oldcoeff)+abs(b)*np.sqrt(x[-1]-prev[-1]);delta=np.hypot(do,dd)
  for step in range(round(.04/dt)):
   v=solve(M+dt*K,M@u,assume_a='pos');ut=(v-u)/dt;es=[eta(x,u,ut),eta(x,v,ut)]; B=update(B,es,dt,lam);Bs=update(Bs,es,dt,lam)
   a=a*np.exp(-ax[0][:N]**2*dt); rad+=initial_norm*np.exp(-ax[0][N]**2*dt) if step==0 else 0.; cf=coeff(x,v,ax,N);err=np.sqrt(max(0,v@M@v+a@a-2*cf@a)); t+=dt
   rows.append(dict(capacity=str(c),n=n,dt=dt,event=j,step=step,t=t,reference_modes=N,error=err,reference_tail_bound=rad,scalar=B.min(),support=Bs.min(),delta=delta if step==0 else 0.));u=v
  prev=x;oldcoeff=a;oldax=ax
 return rows
if __name__=='__main__':
 rows=[]
 for c in [(1,1,1),(1,3,.5)]:
  for n in [4,8,16]:
   for dt in [.01,.005,.0025]:
    r=run(c,n,dt);rr=run(c,n,dt,128)
    for a,b in zip(r,rr):
     a['reference_check']=abs(a['error']-b['error']);assert a['error']+a['reference_tail_bound']<=a['support']+1e-9,a
    rows+=r
 with open(OUT/'heterogeneous.csv','w') as f:
  wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
 import pandas as pd
 df=pd.DataFrame(rows); print('rows',len(df),'max ref diff',df.reference_check.max(),'max tail',df.reference_tail_bound.max()); print('effectivity scalar and support', (df.scalar/df.error).median(),(df.support/df.error).median(),'max',(df.support/df.error).max());print('positive bound tightening',sum(df.scalar>df.support+1e-12),'median reduction at activation after growth', (1-df.support/df.scalar)[df.event>0].median()); print(df.groupby(['capacity','n','dt']).tail(1)[['capacity','n','dt','error','scalar','support']].to_string(index=False))
