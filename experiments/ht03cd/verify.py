import csv,json,time,platform
import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.sparse import lil_matrix
from scipy.linalg import eigh
from numpy.polynomial.legendre import leggauss
from thermal_fem import *
from pathlib import Path
OUT=Path(__file__).parent
rows=[]
def report(test,**kw):
    rows.append(dict(test=test,**kw)); print(test,kw,flush=True)
def bottom(x): return np.isclose(x[:,-1],0).astype(float)
mu=brentq(lambda a:a*np.tan(a)-1,1e-8,np.pi/2-1e-8)
lam=np.pi**2+mu**2

def exact(p,t): return np.cos(np.pi*p[...,0])*np.cos(mu*(1-p[...,-1]))*np.exp(-lam*t)
def l2err(p,tri,u,t):
    r,w=leggauss(6); r=(r+1)/2; w=w/2
    a,b=np.meshgrid(r,r,indexing='ij'); W=np.outer(w,w)*(1-a)
    N=np.stack([1-a-(1-a)*b,a,(1-a)*b],axis=-1).reshape(-1,3)
    X=np.einsum('qi,eid->eqd',N,p[tri]); uh=u[tri]@N.T
    vol,_=geometry(p,tri)
    return np.sqrt(np.sum((uh-exact(X,t))**2*W.ravel()[None,:]*2*vol[:,None]))

# Independent element-loop assembly: affine basis from Vandermonde, no shared geometry/scatter.
def reference(p,tri):
    M=lil_matrix((len(p),len(p))); K=M.copy(); edges={}
    for ids in tri:
        X=p[ids]; C=np.linalg.inv(np.column_stack([np.ones(3),X])); grad=C[1:,:]
        area=abs(np.linalg.det(np.column_stack([np.ones(3),X])))/2
        for i,I in enumerate(ids):
            for j,J in enumerate(ids):
                M[I,J]+=area*(1+(i==j))/12; K[I,J]+=area*np.dot(grad[:,i],grad[:,j])
        for i,j in [(0,1),(1,2),(2,0)]:
            key=tuple(sorted((ids[i],ids[j]))); edges[key]=edges.get(key,0)+1
    for (I,J),count in edges.items():
        if count==1 and np.allclose(p[[I,J],1],0):
            length=np.linalg.norm(p[I]-p[J]); K[I,I]+=length/3; K[J,J]+=length/3; K[I,J]+=length/6; K[J,I]+=length/6
    return M.tocsr(),K.tocsr()

def maxabs(A): return float(np.max(np.abs(A.data),initial=0))
# Exact eigenmode: CN with dt proportional to h^2 to suppress temporal error.
prev=None
for n in [8,16,32,64]:
    p,tri=box_mesh((n,n)); M,K,faces,measure,vol=assemble(p,tri,robin=bottom)
    T=.05; steps=n*n//2; s=ThetaSolver(M,K); u=s.advance(exact(p,0),T/steps,steps)
    err=l2err(p,tri,u,T); report('space',n=n,dofs=len(p),steps=steps,error=err,order=None if prev is None else np.log2(prev/err));prev=err
# Independent assembled matrices and reference time evolution.
p,tri=box_mesh((9,7)); M,K,faces,measure,vol=assemble(p,tri,robin=bottom); Mr,Kr=reference(p,tri)
u0=exact(p,0); u=ThetaSolver(M,K).advance(u0,.002,25); ur=ThetaSolver(Mr,Kr).advance(u0,.002,25)
report('independent',mass=maxabs(M-Mr),stiffness=maxabs(K-Kr),max_temperature=float(np.max(abs(u-ur))))
# Affine stationary exact patch with mixed BC: bottom Robin h=1, other facets Neumann.
# u=2+x+3y, outward derivative bottom=-3, top=3, left=-1, right=1.
def flux(X):
    mid=X.mean(axis=1); q=np.zeros(X.shape[:2]);
    for axis,sgn,grad in [(0,0,1),(0,1,1),(1,0,3),(1,1,3)]:
        mask=np.isclose(mid[:,axis],sgn); q[mask]=(2*sgn-1)*grad
        if axis==1 and sgn==0: q[mask]+=2+X[mask,:,0]
    return q
F=load(p,tri,vol,faces,measure,flux=flux); aff=2+p[:,0]+3*p[:,1]; un=ThetaSolver(M,K).advance(aff,.01,10,F=F)
report('patch',residual=float(np.linalg.norm(K@aff-F)),max_temperature=float(np.max(abs(un-aff))))
# Time convergence exact discrete eigenmode.
vals,vecs=eigh(K.toarray(),M.toarray()); u0=vecs[:,4]; ev=vals[4]; T=.04
for method in ['BE','CN','RAN']:
    prev=None
    for n in [10,20,40,80]:
        u=ThetaSolver(M,K).advance(u0,T/n,n,method); e=u-u0*np.exp(-ev*T); err=np.sqrt(e@M@e)
        report('time',method=method,steps=n,error=err,order=None if prev is None else np.log2(prev/err));prev=err
# Physical and quadratic balance with nonzero forcing; constant test with Neumann.
u0=exact(p,0); theta=.5;dt=.001; F=np.asarray(M@np.ones(len(p)))*.3
u=ThetaSolver(M,K).step(u0,dt,theta,F); mid=(u+u0)/2
report('balance',heat=abs(np.ones(len(p))@(M@(u-u0)+dt*(K@mid-F))),energy=abs(.5*(u@M@u-u0@M@u0)+dt*(mid@K@mid-mid@F)))
# 2D/3D active topology and constant state smoke checks (no temperature transfer).
for d in [2,3]:
    p,cells=box_mesh((4,)*d); mask=p[cells].mean(axis=1)[:,-1]<.5
    for label,sel in [('half',mask),('full',np.ones(len(cells),bool))]:
        P,C,ids=active_mesh(p,cells,sel); M,K,faces,measure,vol=assemble(P,C); one=np.ones(len(P)); un=ThetaSolver(M,K).advance(one,.01,5)
        top=np.isclose(P[faces].mean(axis=1)[:,-1],.5 if label=='half' else 1)
        report('topology',dimension=d,state=label,dofs=len(P),elements=len(C),volume=float(vol.sum()),boundary_measure=float(measure.sum()),top_measure=float(measure[top].sum()),constant_error=float(np.max(abs(un-one))))
# Heterogeneous layered patch: k=1 below y=.5, 3 above; continuous flux k*u_y=1.
p,tri=box_mesh((8,8)); lower=p[tri].mean(axis=1)[:,1]<.5
M,K,faces,measure,vol=assemble(p,tri,c=np.where(lower,2.,5.),k=np.where(lower,1.,3.),robin=bottom)
y=p[:,1]; aff=2+np.minimum(y,.5)+np.maximum(y-.5,0)/3
# bottom g=h*u-1=1, top inward prescribed flux=1, lateral flux=0.
def layerflux(X):
    y=X.mean(axis=1)[:,1]; return (np.isclose(y,0)|np.isclose(y,1))[:,None]*np.ones(X.shape[:2])
F=load(p,tri,vol,faces,measure,flux=layerflux); un=ThetaSolver(M,K).advance(aff,.01,10,F=F)
report('heterogeneous_patch',capacity=float(M.sum()),residual=float(np.linalg.norm(K@aff-F)),max_temperature=float(np.max(abs(un-aff))))
# 3D tensor-conductivity affine patch with all exterior fluxes, plus bottom Robin.
p,cells=box_mesh((3,4,5)); tensor=np.array([[2.,.2,.1],[.2,3.,.3],[.1,.3,4.]])
M,K,faces,measure,vol=assemble(p,cells,c=2.,k=tensor,robin=bottom)
grad=np.array([1.,2.,3.]); aff=2+p@grad; kg=tensor@grad
def tensorflux(X):
    mid=X.mean(axis=1); q=np.zeros(X.shape[:2]);
    for axis in range(3):
        for sgn in [0,1]:
            mask=np.isclose(mid[:,axis],sgn); q[mask]=(2*sgn-1)*kg[axis]
            if axis==2 and sgn==0: q[mask]+=2+X[mask]@grad
    return q
F=load(p,cells,vol,faces,measure,flux=tensorflux); un=ThetaSolver(M,K).advance(aff,.01,5,F=F)
report('3d_tensor_patch',dofs=len(p),elements=len(cells),residual=float(np.linalg.norm(K@aff-F)),max_temperature=float(np.max(abs(un-aff))))
# Fair same-method timing comparison: assembly vectorization vs element loop, and factor caching.
p,tri=box_mesh((48,48)); times=[]
for fn in [lambda:assemble(p,tri,robin=bottom)[:2],lambda:reference(p,tri)]:
    t=[]
    for _ in range(3):
        start=time.perf_counter(); A,B=fn();t.append(time.perf_counter()-start)
    times.append(np.median(t))
report('assembly_benchmark',dofs=len(p),elements=len(tri),vectorized_s=times[0],loop_s=times[1],speedup=times[1]/times[0])
M,K,_,_,_=assemble(p,tri,robin=bottom); init=exact(p,0); tt=[]; us=[]
for cache in [False,True]:
    t=[]
    for _ in range(5):
        start=time.perf_counter(); s=ThetaSolver(M,K,cache); u=s.advance(init,.0005,100);t.append(time.perf_counter()-start)
    tt.append(np.median(t));us.append(u); report('factor_timing',cache=cache,seconds=tt[-1],factorizations=s.factorizations)
report('factor_comparison',speedup=tt[0]/tt[1],max_temperature=float(np.max(abs(us[0]-us[1]))))
with open(OUT/'results.csv','w') as f:
    fields=list(dict.fromkeys(k for r in rows for k in r)); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
(OUT/'results.json').write_text(json.dumps(rows,indent=2))
(OUT/'environment.txt').write_text(f'Python {platform.python_version()}\nNumPy {np.__version__}\nSciPy {scipy.__version__}\n{platform.platform()}\nOPENBLAS_NUM_THREADS=1\n')
