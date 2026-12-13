import numpy as np
from scipy.linalg import eigh
from scipy.sparse import diags
from scipy.sparse.linalg import factorized
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss
import csv, pathlib
OUT=pathlib.Path(__file__).parent
rows=[]
def record(test, **kw): rows.append(dict(test=test,**kw)); print(test,kw)
def root(n,bi): return brentq(lambda z:z*np.tan(z)-bi,n*np.pi+1e-12,n*np.pi+np.pi/2-1e-12,xtol=1e-14)
def matrices(n,L,h=1,c=1,k=1):
    dx=L/n
    m=np.full(n+1,2*dx*c/3);m[[0,-1]]=dx*c/3
    a=np.full(n+1,2*k/dx);a[[0,-1]]=k/dx;a[0]+=h
    return diags([np.full(n,dx*c/6),m,np.full(n,dx*c/6)],[-1,0,1],format='csc'),diags([np.full(n,-k/dx),a,np.full(n,-k/dx)],[-1,0,1],format='csc')
def qpoints(n,L):
    g,w=leggauss(8); r=(g+1)/2; dx=L/n; x=(np.arange(n)[:,None]+r)*dx
    return x,r,w*dx/2

def project(n,L,fn):
    M,K=matrices(n,L);x,r,w=qpoints(n,L);v=fn(x);b=np.zeros(n+1);b[:-1]+=np.sum(v*(1-r)*w,axis=1);b[1:]+=np.sum(v*r*w,axis=1)
    return factorized(M)(b)
def error(u,L,fn):
    x,r,w=qpoints(len(u)-1,L);p=u[:-1,None]*(1-r)+u[1:,None]*r
    return np.sqrt(np.sum((p-fn(x))**2*w))
def stepper(M,K,u,dt,n,method):
    u=u.copy(); H0=np.ones(len(u))@M@u; flux=0.; diss=0.; maxinc=0.; e0=u@M@u/2
    steps=[(dt,1 if method=='BE' else .5)]*n
    if method=='RAN':steps=[(dt/2,1)]*2+steps[1:]
    fac={}
    for d,th in steps:
        key=(d,th)
        if key not in fac:fac[key]=factorized(M+th*d*K)
        v=fac[key]((M-(1-th)*d*K)@u); mid=th*v+(1-th)*u
        flux+=d*mid[0]; diss+=d*(mid@K@mid)+(th-.5)*((v-u)@M@(v-u));maxinc=max(maxinc,(v@M@v-u@M@u)/2);u=v
    return u,abs(np.ones(len(u))@M@u-H0+flux),abs(u@M@u/2-e0+diss),maxinc

def activate(u,L,newn,b=1):
    oldn=len(u)-1; dx=L/oldn; Lnew=dx*newn; M0,_=matrices(oldn,L);M,K=matrices(newn,Lnew)
    rhs=np.zeros(newn+1);rhs[:oldn+1]=M0@u;rhs[oldn]+=b*dx/2;rhs[oldn+1:newn]+=b*dx;rhs[newn]+=b*dx/2
    v=factorized(M)(rhs);normext=u@M0@u+b*b*(Lnew-L)
    # direct defect integral on the two regions, rather than difference of squares
    w=v[:oldn+1]-u; delta2=w@M0@w;Madd,_=matrices(newn-oldn,Lnew-L);w=v[oldn:]-b;delta2+=w@Madd@w
    return v,abs(np.ones(newn+1)@M@v-np.ones(oldn+1)@M0@u-b*(Lnew-L)),abs(normext-v@M@v-delta2),np.sqrt(delta2)
# dimensional HT02 cross-check
for mm in [1,5,10,20,50]:
    H=mm/1000;k=.13;c=2.2e6;hb=100;lam=k/c*(root(0,hb*H/k)/H)**2;low=1/(c*(H/hb+H*H/(2*k)))
    record('coercivity',height_mm=mm,lower=low,exact=lam,ratio=low/lam)
# independent dimensionless parameter sweep of analytical lower bound
rat=[]
for bi in np.logspace(-6,6,241):
    z=root(0,bi);rat.append(1/((1/bi+.5)*z*z))
record('coercivity_sweep',cases=len(rat),violations=sum(r>1+1e-9 for r in rat),min_ratio=min(rat),max_ratio=max(rat))
# smooth continuum eigenmode: negligible temporal error via exact semidiscrete propagation
mu=root(0,1); t=.2; fn=lambda x:np.cos(mu*(1-x));exact=lambda x:np.exp(-mu**2*t)*fn(x)
prev=None
for n in [16,32,64,128]:
    M,K=matrices(n,1);ev,V=eigh(K.toarray(),M.toarray());u=project(n,1,fn);v=V@(np.exp(-ev*t)*(V.T@(M@u)));e=error(v,1,exact)
    record('space',elements=n,error=e,rate='' if prev is None else np.log2(prev/e));prev=e
# temporal convergence isolate spatial error using exact discrete slow eigenmode
M,K=matrices(64,1);ev,V=eigh(K.toarray(),M.toarray());u=V[:,0];vex=np.exp(-ev[0])*u
for method in ['BE','CN','RAN']:
    prev=None
    for n in [10,20,40,80]:
        v,*_=stepper(M,K,u,1/n,n,method);d=v-vex;e=np.sqrt(d@M@d);record('time',method=method,steps=n,error=e,rate='' if prev is None else np.log2(prev/e));prev=e
# sudden activation from 0 on [0,0.5] to 1 on (0.5,1], exact continuum Fourier series
roots=np.array([root(i,1) for i in range(100)])
coef=np.sin(roots*.5)/roots/(.5+np.sin(2*roots)/(4*roots));t=.01
exact=lambda x: np.sum((coef*np.exp(-roots**2*t))*np.cos((1-x[...,None])*roots),axis=-1)
for n in [32,64,128,256]:
    u,heat,energy,defect=activate(np.zeros(n//2+1),.5,n);M,K=matrices(n,1)
    ev,V=eigh(K.toarray(),M.toarray());v=V@(np.exp(-ev*t)*(V.T@(M@u)))
    record('activation_space',elements=n,error=error(v,1,exact),heat_defect=heat,projection_identity_defect=energy,activation_defect=defect,minimum=u.min(),maximum=u.max())
# stiff time stepping after activation, vs exact semidiscrete solution
n=256;u,*_=activate(np.zeros(n//2+1),.5,n);M,K=matrices(n,1);ev,V=eigh(K.toarray(),M.toarray());vex=V@(np.exp(-ev*t)*(V.T@(M@u)))
for method in ['BE','CN','RAN']:
    for steps in [5,10,20,40,80]:
        v,heat,energy,inc=stepper(M,K,u,t/steps,steps,method);d=v-vex;record('activation_time',method=method,steps=steps,error=np.sqrt(d@M@d),heat_defect=heat,energy_defect=energy)
# repeated activation and evolution, 10 events, fixed mesh pitch 0.025
u=np.zeros(21); L=.5;maxheat=maxproj=maxinterval=maxenergy=maxinc=0.
for j in range(10):
    newn=len(u)-1+4;u,heat,proj,_=activate(u,L,newn);L+=.1;M,K=matrices(newn,L);u,heat2,energy,inc=stepper(M,K,u,.002,10,'BE');maxheat=max(maxheat,heat);maxproj=max(maxproj,proj);maxinterval=max(maxinterval,heat2);maxenergy=max(maxenergy,energy);maxinc=max(maxinc,inc)
record('repeated_activation',events=10,max_activation_heat_defect=maxheat,max_projection_identity_defect=maxproj,max_interval_heat_defect=maxinterval,max_interval_energy_defect=maxenergy,max_positive_energy_increment=maxinc)
keys=list(dict.fromkeys(k for r in rows for k in r));
with open(OUT/'results.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
