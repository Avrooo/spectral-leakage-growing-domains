import numpy as np,pandas as pd
from scipy.sparse.linalg import eigsh
from scipy.linalg import eigvalsh
from run import Model,mesh,lookup
from retained import embedding
from audit import bracket
from irregular import Ref
from approx import encl
from pathlib import Path
OUT=Path(__file__).parent

def eigs(m,k):
 r,V=eigsh(m.K,k=k,M=m.M,sigma=0,which='LM');i=np.argsort(r);return r[i],V[:,i]
def gram(o,n,Vo,V,nres):
 ids=lookup(n.p,nres);u=V[[ids[tuple(np.rint(x*nres).astype(int))] for x in o.p]];C=Vo.T@o.M@u;G=u.T@o.M@u-C.T@C;return (G+G.T)/2

def run():
 seqs={'L':[[1,1],[2,1],[3,1]],'stair':[[1,1,1],[2,1,1],[3,2,1]],'U':[[1,1,1],[2,1,2],[3,1,3]]};rows=[]
 for name,seq in seqs.items():
  for event in [1,2]:
   h0,h=seq[event-1],seq[event];low=bracket(h,15)
   for n in [4,8,12]:
    old=Model(*mesh(h0,n));m=Model(*mesh(h,n));m.lam=max(m.lam,low[0]-1e-12);_,Vo=eigs(old,4);rho,V=eigs(m,12);z=np.zeros(len(m.p));g=np.zeros(m.FQ.shape[:2]);es=np.array([m.eta(v,z,a*m.eval(v),g) for a,v in zip(rho,V.T)]);G=gram(old,m,Vo,V,n)
    of=Ref(h0,2*n);nf=Ref(h,2*n);Vof=embedding(old,of,n)@Vo;rf,Vf=eigs(nf,49);Gf=gram(of,nf,Vof,Vf[:,:48],2*n)
    for t in [.01,.05,.2,1.]:
     w=np.exp(-rf[:48]*t);tail=np.exp(-2*rf[48]*t);d=np.sqrt(np.maximum(0,w*w-tail));rlo=max(0,eigvalsh(w[:,None]*Gf*w[None,:])[-1]);rhi=tail+max(0,eigvalsh(d[:,None]*Gf*d[None,:])[-1]);lb=0;ub=np.exp(-2*m.lam*t)
     for rank in [1,2,3,4,6,8,12]:
      cut=low[rank]-1e-12;lo,hi,delta,err=encl(G[:rank,:rank],rho[:rank],es[:rank],cut,m.lam,t);lb=max(lb,lo);ub=min(ub,hi);rows.append(dict(case=name,event=event,n=n,t=t,rank=rank,certified_gap=rho[rank-1]<cut,projector=delta,lower=np.sqrt(lo),upper=np.sqrt(hi),bestlo=np.sqrt(lb),besthi=np.sqrt(ub),global_bound=np.exp(-m.lam*t),fine_lower=np.sqrt(rlo),fine_upper=np.sqrt(rhi)))
    print(name,event,n,flush=True)
 df=pd.DataFrame(rows);df.to_csv(OUT/'irregular_leakage.csv',index=False);print('rows',len(df),'certified gap',sum(df.certified_gap),'nontrivial',sum(df.upper<df.global_bound*(1-1e-9)),'positive lower',sum(df.lower>0));g=df[df['rank']==12];print('cases',len(g),'improvement',sum(g.besthi<g.global_bound*(1-1e-9)),'max reduction',(1-g.besthi/g.global_bound).max(),'ref disjoint',sum((g.besthi+1e-8<g.fine_lower)|(g.bestlo>g.fine_upper+1e-8)))
if __name__=='__main__':run()
