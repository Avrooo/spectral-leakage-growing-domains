"""Independent tensor Q1 2D hot deposition, transformed anisotropic coefficients.
Exact arithmetic analytical modal reference and equilibrated polynomial flux.
"""
from heterogeneous import *
from scipy.linalg import eigh
import pandas as pd
from semigroup import conv
from time import perf_counter

def mx(x):
 M,K=matrices(x);K[0,0]-=1;return M,K

def modes_x(x,N):
 # matrix of exact integrals of piecewise linear hats against normalized cosines
 C=np.empty((len(x),N)); M,_=mx(x);C[:,0]=M@np.ones(len(x));q=np.arange(1,N)*np.pi;ax=(q,np.zeros(N-1),np.full(N-1,1/np.sqrt(2)))
 for i in range(len(x)): C[i,1:]=coeff(x,np.eye(len(x))[i],ax,N-1)
 return C

def quad(x):
 h=np.diff(x);t=(x[:-1,None]+h[:,None]*z).ravel();wt=(h[:,None]*w).ravel();n=len(x);E=np.zeros((len(t),n));D=E.copy();I=E.copy()
 for i in range(n-1):
  sl=slice(i*len(z),(i+1)*len(z));E[sl,i]=1-z;E[sl,i+1]=z;D[sl,i]=-1/h[i];D[sl,i+1]=1/h[i]
  I[sl,i]=h[i]*(1-z)**2/2; I[sl,i+1]=h[i]*(1-z*z)/2
  for j in range(i+1,n-1):I[sl,j:j+2]+=h[j]/2
 return E,D,I,wt

def eta2(x,y,U,Ut,Qx,Qy):
 Ex,Dx,Ix,wx=Qx;Ey,Dy,Iy,wy=Qy
 # recovered sigma_x nodal: mean adjacent gradients, zero boundary normal
 sx=np.zeros_like(U);sx[:,1:-1]=(U[:,2:]-U[:,:-2])/(x[2:]-x[:-2]);
 sigx=Ey@sx@Ex.T;gx=Ey@U@Dx.T;gy=Dy@U@Ex.T
 # div sigma = Ut; top sigma_y=0. sig_y integrated in y exactly
 sy=-Iy@Ut@Ex.T+Iy@sx@Dx.T
 Mz,_=matrices(y); iz=np.ones(len(y))@Mz
 bot=-iz@Ut@Ex.T+iz@sx@Dx.T
 residual=bot-U[0]@Ex.T
 return np.sqrt(np.sum(wy[:,None]*wx[None,:]*((sigx-gx)**2+(sy-gy)**2))+np.sum(wx*residual**2))

def norms(U,Mz,Mx):return np.sum(U*(Mz@U@Mx))
def cm(y,U,ax,m,Cx):
 return np.vstack([coeff(y,U[:,j],ax,m) for j in range(U.shape[1])]).T@Cx

def run(c,n,dt,m,Nz=96,Nx=48):
 lens=np.array([.5,.25,.25])*np.array(c); x=np.linspace(0,1,n+1);Mx,Kx=mx(x);Qx=quad(x);CX=modes_x(x,Nx);Cxm=CX[:,:m];ex=(np.arange(m)*np.pi)**2;exN=(np.arange(Nx)*np.pi)**2; mu,X=eigh(Kx,Mx);old=None;hist=0.;tail=np.zeros(len(EPS));scalar=tail.copy();sg=0.;rad=0.;rows=[]
 for j in range(3):
  y=mesh(lens[:j+1],n);Mz,Kz=matrices(y);Qy=quad(y);ax=eig(y[-1],Nz);ev=ax[0][:m,None]**2+ex;cut=min(ax[0][m]**2,ax[0][0]**2+(m*np.pi)**2);lam=ax[0][0]**2;evN=ax[0][:Nz,None]**2+exN;cutN=min(ax[0][Nz]**2,ax[0][0]**2+(Nx*np.pi)**2);nu,Z=eigh(Kz,Mz)
  if old is None:
   U=np.tile(.2+.1*x,(len(y),1));a=cm(y,U,ax,Nz,CX);q=np.zeros((m,m));initial=np.sqrt(norms(U,Mz,Mx))
  else:
   b=[0.,1.,.6][j]*(1+.3*x);p=len(old);Md,_=matrices(y[p-1:]);dU=np.tile(b,(len(y)-p+1,1));Mold,_=matrices(old);rhs=np.zeros((len(y),len(x)));rhs[:p]=Mold@U;rhs[p-1:]+=Md@dU;V=solve(Mz,rhs,assume_a='pos');do=U-V[:p];dd=dU-V[p-1:];do2=norms(do,Mold,Mx);dd2=norms(dd,Md,Mx);scalar=np.hypot(scalar+np.sqrt(do2),np.sqrt(dd2));sg=np.hypot(sg+np.sqrt(do2),np.sqrt(dd2));
   d=cm(old,U,ax,m,Cxm)+const(old[-1],y[-1],1.,ax,m)[:,None]*(b@Cxm)[None,:]-cm(y,V,ax,m,Cxm);qn=overlap(oldax,ax,old[-1],m).T@q+d
   total=do2+dd2+np.sum(q*q)+2*np.sum(q*cm(old,do,oldax,m,Cxm));hist+=tail.min();tail[:]=np.sqrt(max(0,total-np.sum(qn*qn)));q=qn;U=V
   a=overlap(oldax,ax,old[-1],Nz).T@a+const(old[-1],y[-1],1.,ax,Nz)[:,None]*(b@CX)[None,:];initial=np.linalg.norm(a)+np.sqrt(norms(dU,Md,Mx)) # overbound initial norm? a projection + deposited is not assured old norm; use explicit old coeff norm below
   initial=oldnorm+np.sqrt(norms(dU,Md,Mx))
  for step in range(round(.04/dt)):
   V=Z@((Z.T@Mz@U@Mx@X)/(1+dt*(nu[:,None]+mu)))@X.T;ut=(V-U)/dt;cu=cm(y,U,ax,m,Cxm);cv=cm(y,V,ax,m,Cxm);cd=(cv-cu)/dt;r0=-cd-ev*cu;r1=-cd-ev*cv;e0=eta2(x,y,U,ut,Qx,Qy);e1=eta2(x,y,V,ut,Qx,Qy);eta=np.array([e0,e1]);es=np.sqrt(np.maximum(0,eta**2-np.array([np.sum(r0*r0/ev),np.sum(r1*r1/ev)])));q=np.exp(-ev*dt)*(q+cu)-cv;tail=update(tail,es,dt,cut);scalar=update(scalar,eta,dt,lam);sg=conv(sg,eta,dt,lam);hist*=np.exp(-lam*dt);bound=np.hypot(np.linalg.norm(q),tail.min())+hist;lower=max(0,np.linalg.norm(q)-hist)
   a*=np.exp(-evN*dt);rad+=initial*np.exp(-cutN*dt) if step==0 else 0.;cf=cm(y,V,ax,Nz,CX);err=np.sqrt(max(0,norms(V,Mz,Mx)+np.sum(a*a)-2*np.sum(a*cf)))
   assert err+rad<=bound+1e-8,(c,n,dt,m,j,step,err,bound,rad);assert lower<=err-rad+1e-8;assert err+rad<=sg+1e-8
   rows.append(dict(capacity=str(c),n=n,dt=dt,modes_per_axis=m,event=j,step=step,error=err,reference_radius=rad,bound=bound,lower=lower,scalar=scalar.min(),semigroup=sg,dofs=V.size));U=V
  old=y;oldax=ax;oldnorm=np.linalg.norm(a)
 return rows
if __name__=='__main__':
 rows=[]
 for c in [(1,1,1),(1,3,.5)]:
  for n in [4,8,16]:
   for dt in [.01,.005,.0025]:
    for m in [4,8,16]:rows+=run(c,n,dt,m)
 df=pd.DataFrame(rows);df.to_csv(OUT/'tensor2d.csv',index=False);print(df.assign(eff=df.bound/df.error,scalar_eff=df.scalar/df.error).groupby('modes_per_axis')[['eff','scalar_eff']].agg(['median','max']));print('checks',len(df),'maxref',df.reference_radius.max());print(df.groupby(['capacity','n','dt','modes_per_axis']).tail(1).query('modes_per_axis==16')[['capacity','n','dt','error','bound','scalar']].to_string(index=False))
