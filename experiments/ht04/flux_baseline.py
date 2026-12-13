"""RT0 equilibrated flux negative-norm majorant with cellwise data oscillation.
Assumes unit k,c, positive facetwise Robin h, triangular meshes.
Analytical majorant with numerical integration/linear solves in ordinary floats.
"""
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix,bmat,diags
from scipy.sparse.linalg import spsolve
from pathlib import Path
from thermal_fem import box_mesh,assemble,geometry,scatter
from activation import projections,robin,patches,cert
import time

def equilibrated(p,C,d,vol):
    # outward unit-flux local RT0 basis opposite vertex i
    es=np.sort(np.stack([C[:,[1,2]],C[:,[0,2]],C[:,[0,1]]],axis=1),axis=2)
    edges,idx,count=np.unique(es.reshape(-1,2),axis=0,return_inverse=True,return_counts=True);idx=idx.reshape(-1,3)
    sign=np.ones(idx.size);_,first=np.unique(idx.ravel(),return_index=True);sign[:]=-1;sign[first]=1;sign=sign.reshape(-1,3)
    # quadratic integrals via exact symmetric three-point degree-2 rule
    N=(np.ones((3,3))+3*np.eye(3))/6
    X=p[C];Q=np.einsum('qi,eid->eqd',N,X);basis=(Q[:,:,None,:]-X[:,None,:,:])/(2*vol[:,None,None,None]);basis*=sign[:,None,:,None]
    loc=np.einsum('eqid,eqjd,e->eij',basis,basis,vol/3)
    B=scatter(idx,loc,len(edges));bd=count==1;length=np.linalg.norm(p[edges[:,0]]-p[edges[:,1]],axis=1);h=robin(p[edges].mean(axis=1));B=B+diags(np.where(bd,1/(h*length),0))
    E=coo_matrix((sign.ravel(),(np.repeat(np.arange(len(C)),3),idx.ravel())),shape=(len(C),len(edges))).tocsr()
    mean=d.mean(axis=1);target=vol*mean
    sol=spsolve(bmat([[B,E.T],[E,None]],format='csc'),np.r_[np.zeros(len(edges)),target]);q=sol[:len(edges)]
    flux=np.sqrt(q@(B@q));assert np.max(np.abs(E@q-target))<1e-10
    d0=d-mean[:,None];diam=np.max(np.linalg.norm(X[:,:,None,:]-X[:,None,:,:],axis=-1),axis=(1,2));osc=np.sqrt(np.sum(vol/12*np.sum(d0*d0,axis=1)*(diam/np.pi)**2))
    return flux+osc,flux,osc

rows=[]
for n in [8,16,32]:
 p,C=box_mesh((n,n));X=p[C];old=X.mean(axis=1)[:,1]<.5;ones=np.ones(len(C));M,K,*_=assemble(p,C,robin=robin);area,diam=patches(p,C,geometry(p,C)[0]);
 for case in ['step','varying']:
  w=np.where(old[:,None],0. if case=='step' else .15+.2*X[:,:,0]+.1*X[:,:,1],1. if case=='step' else 1+.1*X[:,:,0]);w=np.broadcast_to(w,C.shape).copy();out,_,vol,_=projections(p,C,M,ones,w)
  for method,u in out.items():
   d=w-u[C];delta,eta,*_=cert(p,C,ones,1.,d,vol,1.,area,diam);t0=time.perf_counter();neg,flux,osc=equilibrated(p,C,d,vol);ms=(time.perf_counter()-t0)*1000
   rows.append(dict(n=n,case=case,method=method,flux_neg=neg,flux=flux,osc=osc,flux_ms=ms))
pd.DataFrame(rows).to_csv(Path(__file__).parent/'flux_results.csv',index=False)
