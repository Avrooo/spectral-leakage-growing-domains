"""P1 simplicial heat FEM, shared 2D/3D assembly and theta integration.
Dimensionless or consistent SI inputs. Positive symmetric element conductivity;
capacity per volume; Robin and inward flux on boundary facets. No remeshing yet.
"""
from itertools import permutations
from math import factorial
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def box_mesh(n, lengths=None):
    n=tuple(n); d=len(n); lengths=np.ones(d) if lengths is None else np.asarray(lengths)
    axes=[np.linspace(0,L,k+1) for k,L in zip(n,lengths)]
    p=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,d)
    shape=tuple(k+1 for k in n); cells=[]
    for origin in np.ndindex(*n):
        for perm in permutations(range(d)):
            v=np.array(origin); ids=[np.ravel_multi_index(tuple(v),shape)]
            for axis in perm:
                v=v.copy(); v[axis]+=1; ids.append(np.ravel_multi_index(tuple(v),shape))
            cells.append(ids)
    return p,np.asarray(cells)


def active_mesh(p,cells,mask):
    selected=cells[np.asarray(mask,dtype=bool)]; ids=np.unique(selected)
    return p[ids], np.searchsorted(ids,selected), ids


def boundary(cells):
    m=cells.shape[1]
    f=np.sort(np.concatenate([np.delete(cells,i,axis=1) for i in range(m)]),axis=1)
    faces,counts=np.unique(f,axis=0,return_counts=True)
    if np.any(counts>2): raise ValueError('nonmanifold mesh')
    return faces[counts==1]


def scatter(conn,local,N):
    m=conn.shape[1]
    return coo_matrix((local.ravel(),(np.repeat(conn,m,axis=1).ravel(),np.tile(conn,(1,m)).ravel())),shape=(N,N)).tocsr()


def geometry(p,cells):
    d=p.shape[1]; X=p[cells]; J=X[:,1:]-X[:,:1]
    vol=np.abs(np.linalg.det(J))/factorial(d)
    if np.any(vol<=0): raise ValueError('degenerate simplex')
    inv=np.linalg.inv(J)  # rows of J are physical edges; columns of inverse are gradients
    g=np.concatenate([-inv.sum(axis=2,keepdims=True),inv],axis=2).transpose(0,2,1)
    return vol,g


def assemble(p,cells,c=1.,k=1.,robin=None):
    N,d=p.shape; m=d+1; vol,g=geometry(p,cells)
    cap=np.broadcast_to(c,(len(cells),)); kval=np.asarray(k)
    if kval.ndim<=1:
        Kloc=np.einsum('eia,eja,e->eij',g,g,vol*np.broadcast_to(kval,(len(cells),)))
    else:
        tensor=np.broadcast_to(kval,(len(cells),d,d))
        Kloc=np.einsum('eia,eab,ejb,e->eij',g,tensor,g,vol)
    Mloc=(vol*cap/(m*(m+1)))[:,None,None]*(np.ones((m,m))+np.eye(m))
    M=scatter(cells,Mloc,N); K=scatter(cells,Kloc,N)
    faces=boundary(cells); X=p[faces]; J=X[:,1:]-X[:,:1]
    measure=np.sqrt(np.maximum(0,np.linalg.det(J@J.transpose(0,2,1))))/factorial(d-1)
    if robin is not None:
        h=np.broadcast_to(robin(X.mean(axis=1)),(len(faces),))
        R=(measure*h/(d*(d+1)))[:,None,None]*(np.ones((d,d))+np.eye(d))
        K=K+scatter(faces,R,N)
    return M,K.tocsr(),faces,measure,vol


def load(p,cells,vol,faces,measure,source=None,flux=None):
    """Elementwise constant source; facetwise nodal linear inward flux.
    flux callable receives (nfaces,d,d) face vertices, returns (nfaces,d).
    """
    d=p.shape[1]; F=np.zeros(len(p))
    if source is not None:
        vals=np.broadcast_to(source(p[cells].mean(axis=1)),(len(cells),))
        np.add.at(F,cells.ravel(),np.repeat(vals*vol/(d+1),d+1))
    if flux is not None:
        vals=np.broadcast_to(flux(p[faces]),faces.shape)
        loc=measure[:,None]/(d*(d+1))*(vals+vals.sum(axis=1,keepdims=True))
        np.add.at(F,faces.ravel(),loc.ravel())
    return F


class ThetaSolver:
    def __init__(self,M,K,cache=True):
        self.M=M.tocsr(); self.K=K.tocsr(); self.cache=cache; self.factors={}; self.factorizations=0
    def step(self,u,dt,theta=1.,F=None):
        key=(float(dt),float(theta))
        fac=self.factors.get(key)
        if fac is None:
            fac=splu((self.M+theta*dt*self.K).tocsc()); self.factorizations+=1
            if self.cache: self.factors[key]=fac
        rhs=self.M@u-(1-theta)*dt*(self.K@u)
        if F is not None: rhs+=dt*F
        return fac.solve(rhs)
    def advance(self,u,dt,n,method='CN',F=None):
        for i in range(n):
            if method=='RAN' and i==0:
                u=self.step(u,dt/2,1.,F); u=self.step(u,dt/2,1.,F)
            else: u=self.step(u,dt,1. if method=='BE' else .5,F)
        return u
