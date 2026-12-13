"""Smooth fixed-domain tensor-Q1 spatial and BE temporal convergence controls."""
from tensor2d import *
rows=[]
T=.04; a=eig(1.,2);lam=a[0][0]**2+np.pi**2; exact=np.exp(-lam*T)
for n in [4,8,16,32,64]:
 x=np.linspace(0,1,n+1);y=x; Mx,Kx=mx(x); Mz,Kz=matrices(y); mu,X=eigh(Kx,Mx);nu,Z=eigh(Kz,Mz); cz=cm(y,np.eye(n+1),a,1,np.eye(n+1)).ravel();cx=modes_x(x,2)[:,1];U=solve(Mz,cz,assume_a='pos')[:,None]*solve(Mx,cx,assume_a='pos')[None,:];co=Z.T@Mz@U@Mx@X;rates=nu[:,None]+mu;V=Z@(co*np.exp(-rates*T))@X.T;err=np.sqrt(max(0,norms(V,Mz,Mx)+exact**2-2*exact*cz@V@cx));rows.append(dict(test='space',n=n,dt=0,error=err))
 if n==32:
  for steps in [4,8,16,32,64]:
   dt=T/steps;W=Z@(co*(1+dt*rates)**(-steps))@X.T;errt=np.sqrt(norms(W-V,Mz,Mx));rows.append(dict(test='time',n=n,dt=dt,error=errt))
df=pd.DataFrame(rows);df['order']=df.groupby('test').error.transform(lambda x:np.log2(x.shift()/x));df.to_csv(OUT/'convergence.csv',index=False);print(df.to_string(index=False))
