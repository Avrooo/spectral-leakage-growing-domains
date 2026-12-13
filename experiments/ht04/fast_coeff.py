"""Tensor-factorized modal integration for the aligned rectangular triangle meshes.
Not a generic unstructured-mesh algorithm. Compares against elementwise quadrature.
"""
import numpy as np, time, csv
from pathlib import Path
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss
from thermal_fem import box_mesh,assemble,geometry
from activation import projections,robin
from spectral_core import setup,quad,modes,coeff

def tensor_coeff(p,C,d,vol,ax,ay,r,order=8):
    xx=np.unique(p[:,0]);yy=np.unique(p[:,1]);nx=len(xx)-1;ny=len(yy)-1
    assert len(C)==2*nx*ny
    # ensure expected grid connectivity, ordered x then y, with 2 local triangles
    X=p[C].reshape(nx,ny,2,3,2); x0=xx[:-1,None];y0=yy[None,:-1];dx=np.diff(xx);dy=np.diff(yy)
    N,W=quad(order);dd=d.reshape(nx,ny,2,3);VV=vol.reshape(nx,ny,2)
    result=np.zeros((r,r));offsets=np.array([[[0,0],[1,0],[1,1]],[[0,0],[0,1],[1,1]]]);
    assert np.allclose(X[:,:,:,:,0],x0[:,:,None,None]+dx[:,None,None,None]*offsets[None,None,:,:,0])
    assert np.allclose(X[:,:,:,:,1],y0[:,:,None,None]+dy[None,:,None,None]*offsets[None,None,:,:,1])
    for k in range(2):
        offsetsq=N@offsets[k];fx=modes(xx[:-1,None]+dx[:,None]*offsetsq[:,0],ax,r);fy=modes(yy[:-1,None]+dy[:,None]*offsetsq[:,1],ay,r)
        v=np.einsum('ijm,qm->qij',dd[:,:,k,:],N)*VV[None,:,:,k]*W[:,None,None]
        result+=np.sum(np.swapaxes(fx,0,1).transpose(0,2,1)@v@np.swapaxes(fy,0,1),axis=0)
    return result

if __name__=='__main__':
 rows=[]
 for nx,ny,H in [(8,8,1),(16,16,1),(32,32,1),(64,64,1),(20,10,.5),(20,20,1)]:
  p,C=box_mesh((nx,ny),(1,H));X=p[C];old=X.mean(axis=1)[:,1]<H/2;w=np.broadcast_to(np.where(old[:,None],0.,1.),C.shape).copy();M,K,*_=assemble(p,C,robin=robin);out,_,vol,_=projections(p,C,M,np.ones(len(C)),w);d=w-out['consistent'][C]
  for r in [8,16,24,32]:
   ax,ay,L,cut=setup(H,r);order=16 if r>=24 else 12
   results=[]
   for method in [coeff,tensor_coeff]:
    vals=[]
    for _ in range(3):
     t=time.perf_counter();v=method(p,C,d,vol,ax,ay,r,order);vals.append((time.perf_counter()-t)*1000)
    results.append((v,np.median(vals)))
   error=np.linalg.norm(results[0][0]-results[1][0]);assert error<1e-10
   rows.append(dict(nx=nx,ny=ny,H=H,r=r,order=order,direct_ms=results[0][1],tensor_ms=results[1][1],speedup=results[0][1]/results[1][1],difference=error))
 with open(Path(__file__).parent/'timing.csv','w') as f:
  wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
