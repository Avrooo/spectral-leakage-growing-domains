import numpy as np, time,csv
from scipy.sparse.linalg import spsolve,spsolve_triangular
from scipy.sparse import triu,bmat,diags
from thermal_fem import box_mesh,active_mesh,assemble,geometry,boundary
from run import Model,N,W
from numpy.polynomial.legendre import leggauss
from pathlib import Path
OUT=Path(__file__).parent

def exact(x,case):
 X,Y=x[...,0],x[...,1]
 if case=='L':
  z=X+1j*Y; th=np.mod(np.angle(z),2*np.pi);return abs(z)**(2/3)*np.sin(2*th/3)
 return X*(1-X)*Y*(1-Y)
def grad(x,case):
 X,Y=x[...,0],x[...,1]
 if case=='L':
  z=X+1j*Y;th=np.mod(np.angle(z),2*np.pi);a=(2/3)*abs(z)**(-1/3);return np.stack([a*np.sin(-th/3),a*np.cos(-th/3)],-1)
 return np.stack([(1-2*X)*Y*(1-Y),X*(1-X)*(1-2*Y)],-1)
def source(x,case):
 X,Y=x[...,0],x[...,1];return np.zeros_like(X) if case=='L' else 2*(X*(1-X)+Y*(1-Y))
def initial(case,n):
 p,C=box_mesh((n,n),(2,2) if case=='L' else (1,1));
 if case=='L':
  p=p-1;m=p[C].mean(1);p,C,_=active_mesh(p,C,~((m[:,0]>0)&(m[:,1]<0)))
 return p,C

def refine(p,C,selected=None):
 if selected is None: edges={tuple(sorted((a,b))) for c in C for a,b in zip(c,np.roll(c,-1))}
 else:
  edges=set()
  for c in C[selected]:
   pairs=np.stack([c,np.roll(c,-1)],1);i=np.argmax(np.linalg.norm(p[pairs[:,0]]-p[pairs[:,1]],axis=1));edges.add(tuple(sorted(pairs[i])))
 edges=sorted(edges);mid={e:len(p)+i for i,e in enumerate(edges)};p2=np.vstack([p,(p[np.array(edges)[:,0]]+p[np.array(edges)[:,1]])/2]);out=[];parent=[]
 for i,c in enumerate(C):
  a,b,d=c;es=[tuple(sorted(e)) for e in [(a,b),(b,d),(d,a)]]
  if all(e in mid for e in es):
   x,y,z=[mid[e] for e in es];local=[[a,x,z],[x,b,y],[z,y,d],[x,y,z]]
  else:
   local=[list(c)]
   for e in es:
    if e not in mid:continue
    a,b=e
    for k,t in enumerate(local):
     if a in t and b in t:
      d=next(v for v in t if v not in e);local[k]=[a,mid[e],d];local.append([mid[e],b,d]);break
  out+=local;parent += [i]*len(local)
 return p2,np.array(out),np.array(edges),np.array(parent)

def model(p,C,case):
 M,A,F,L,vol=assemble(p,C);_,G=geometry(p,C);Q=np.einsum('qi,eid->eqd',N,p[C]);f=source(Q,case);b=np.bincount(C.ravel(),weights=(vol[:,None]*np.einsum('q,eq,qi->ei',W,f,N)).ravel(),minlength=len(p));bd=np.unique(F);free=np.setdiff1d(np.arange(len(p)),bd);return A,b,bd,free,vol,G,Q,f

def solve(A,b,bd,free,u):
 u=u.copy();u[free]=0;u[free]=spsolve(A[free][:,free],b[free]-(A@u)[free]);return u

def error(p,C,u,case,order=24):
 C=C.copy();i=np.argmin(np.linalg.norm(p[C],axis=-1),axis=1);C=np.take_along_axis(C,(i[:,None]+np.arange(3))%3,axis=1);vol,G=geometry(p,C);x,w=leggauss(order);x=(x+1)/2;w=w/2;a,b=np.meshgrid(x,x,indexing='ij');n=np.stack([1-a,a*(1-b),a*b],-1).reshape(-1,3);w=(2*np.outer(w,w)*a).ravel();s=0
 for start in range(0,len(C),256):
  sl=slice(start,start+256);Q=np.einsum('qi,eid->eqd',n,p[C[sl]]);g=np.einsum('ei,eid->ed',u[C[sl]],G[sl]);s+=np.sum(vol[sl]*(np.sum((grad(Q,case)-g[:,None,:])**2,axis=2)@w))
 return np.sqrt(s)

def flux(p,C,U,case):
 # RT0 global minimum flux mismatch, free boundary flux, divergence=-cell mean f
 m=Model(p,C);f=source(m.Q,case);mean=f@W;g=np.einsum('ei,eid->ed',U[C],m.G);bd_diag=np.zeros(len(m.edges));bd_diag[m.bd]=1/m.length[m.bd];B=m.Bmat-diags(bd_diag);rhs=np.bincount(m.idx.ravel(),weights=np.einsum('q,eqid,ed,e->ei',W,m.basis,g,m.vol).ravel(),minlength=len(m.edges));q=spsolve(bmat([[B,m.E.T],[m.E,None]],format='csc'),np.r_[rhs,-m.vol*mean])[:len(m.edges)];sigma=np.einsum('ei,eqid->eqd',q[m.idx],m.basis);mis=np.sqrt(np.sum(m.vol*(np.sum((sigma-g[:,None,:])**2,2)@W)));osc=np.sqrt(np.sum(m.vol*(m.diam/np.pi)**2*((f-mean[:,None])**2@W)));eq=np.sqrt(np.sum((m.E@q+m.vol*mean)**2/m.vol));return mis+osc+eq,eq

def residual(p,C,U,vol,G,f):
 X=p[C];g=np.einsum('ei,eid->ed',U[C],G);es=np.sort(np.stack([C[:,[1,2]],C[:,[0,2]],C[:,[0,1]]],1),2);ed,idx,cnt=np.unique(es.reshape(-1,2),axis=0,return_inverse=True,return_counts=True);t=p[ed[:,1]]-p[ed[:,0]];l=np.linalg.norm(t,axis=1);n=np.stack([t[:,1],-t[:,0]],1)/l[:,None];gn=np.sum(np.repeat(g,3,axis=0)*n[idx],1);sgn=np.sign(np.sum((X.reshape(-1,2)-p[ed[idx]].mean(1))*n[idx],1));jump=np.bincount(idx,weights=sgn*gn,minlength=len(ed));diam=np.max(np.linalg.norm(X[:,:,None,:]-X[:,None,:,:],axis=-1),axis=(1,2));return np.sqrt(np.sum(vol*diam**2*((f*f)@W))+np.sum((l[cnt==2]*jump[cnt==2])**2))

def evaluate(p,C,case,method,it):
 A,b,bd,free,vol,G,Q,f=model(p,C,case);u=solve(A,b,bd,free,exact(p,case));err=error(p,C,u,case);err2=error(p,C,u,case,40)
 start=time.perf_counter();p2,C2,edges,par=refine(p,C);Af,bf,bdf,ff,*_=model(p2,C2,case);up=np.r_[u,u[edges].mean(1)];rr=bf-Af@up;r=rr[ff];a=Af[ff][:,ff];setup=time.perf_counter()-start
 start=time.perf_counter();D=a.diagonal();j=r/D;ej=np.sqrt(r@j);tj=time.perf_counter()-start
 start=time.perf_counter();gs=spsolve_triangular(triu(a,format='csr'),r,lower=False);eg=np.sqrt(gs@(a@gs));tg=time.perf_counter()-start
 start=time.perf_counter();dif=spsolve(a,r);en=np.sqrt(r@dif);ts=time.perf_counter()-start
 start=time.perf_counter();ef,eq=flux(p,C,u,case);tf=time.perf_counter()-start
 res=residual(p,C,u,vol,G,f);s=np.zeros(len(p2));s[ff]=r*j;counts=np.bincount(C2.ravel(),minlength=len(p2));loc=np.bincount(par,weights=np.sum((s/counts)[C2],axis=1),minlength=len(C)); assert abs(loc.sum()-ej**2)<1e-9
 rr[bdf]=0;orth=np.max(np.abs(rr[:len(p)][free]+np.bincount(edges.ravel(),weights=np.repeat(rr[len(p):]/2,2),minlength=len(p))[free])) if len(free) else 0
 row=dict(case=case,method=method,it=it,elements=len(C),dof=len(free),error=err2,quadrature_diff=abs(err-err2),jacobi=ej,gs=eg,hier=en,residual=res,flux=ef,flux_equilibrium=eq,coarse_orth=orth,setup_s=setup,jacobi_s=tj,gs_s=tg,hier_s=ts,flux_s=tf)
 return row,loc
if __name__=='__main__':
 rows=[]
 for case in ['L','square']:
  for mode in ['uniform','adaptive'] if case=='L' else ['uniform']:
   p,C=initial(case,4)
   for it in range(4 if mode=='uniform' else 25):
    row,loc=evaluate(p,C,case,mode,it);rows.append(row);print(case,mode,it,len(C),row['error'],row['jacobi']/row['error'],flush=True)
    if mode=='adaptive':
     ids=np.argsort(-loc);k=np.searchsorted(np.cumsum(loc[ids]),.25*loc.sum())+1;p,C,*_=refine(p,C,ids[:k])
    else:p,C,*_=refine(p,C)
 with open(OUT/'elliptic.csv','w') as f:wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
