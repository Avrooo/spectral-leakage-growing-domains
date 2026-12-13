import numpy as np,pandas as pd
from scipy.linalg import eigh,eigvalsh
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from heterogeneous import eig,coeff,matrices,eta,mesh
from pathlib import Path
OUT=Path(__file__).parent

def ritz(x,m):
 M,K=matrices(x);rho,V=eigsh(csr_matrix(K),k=m,M=csr_matrix(M),sigma=0,which='LM');ii=np.argsort(rho);rho=rho[ii];V=V[:,ii];es=np.array([eta(x,v,-a*v) for a,v in zip(rho,V.T)]);return M,rho,V,es

def gram_ref(xo,Vo,ax,m):
 a,ph,n=ax;a=a[:m,None];ph=ph[:m,None];n=n[:m,None];L=xo[-1]
 def I(q,p):return L*np.sinc(q*L/(2*np.pi))*np.cos(q*L/2-p)
 G=.5*(I(a-a.T,ph-ph.T)+I(a+a.T,ph+ph.T))/(n*n.T)
 C=np.array([coeff(xo,v,ax,m) for v in Vo.T]);G-=C.T@C
 return (G+G.T)/2

def encl(G,rho,es,cut,lam,t):
 if max(rho)>=cut:return 0.,np.exp(-2*lam*t),1.,np.nan
 # spectral leakage projector certificate by expansion in exact eigenbasis
 delta=min(1.,np.linalg.norm(np.sqrt(cut)*es/(cut-rho)))
 tail=np.exp(-2*cut*t); fmax=np.exp(-2*lam*t)-tail
 # clipped spectral functional F, divided difference estimate weighted by sqrt(lambda)
 b=2*t*np.sqrt(cut)*np.exp(-2*t*lam)
 err=fmax*delta+b*np.linalg.norm(es)
 d=np.sqrt(np.maximum(0,np.exp(-2*rho*t)-tail));v=max(0.,eigvalsh(d[:,None]*G*d[None,:])[-1]);lo=max(0.,v-err);hi=min(np.exp(-2*lam*t),v+err+tail)
 return lo,hi,delta,err

def run():
 rows=[]
 for L,Lnew in [(.5,.75),(.5,1.25),(.75,1.)]:
  exact=eig(Lnew,160);refev=exact[0][:160]**2;refcut=exact[0][160]**2
  for n in [32,128,256]:
   xo=mesh([L],n);xn=mesh([L,Lnew-L],n);Mo,ro,Vo,eo=ritz(xo,4);M,rho,V,es=ritz(xn,16);Gfull=V[:len(xo)].T@Mo@V[:len(xo)];C=Vo.T@Mo@V[:len(xo)];Gfull-=C.T@C;Gfull=(Gfull+Gfull.T)/2
   Gref=gram_ref(xo,Vo,exact,160)
   for t in [.001,.005,.02,.1]:
    v=np.exp(-2*refev*t);a=np.sqrt(v);d=np.sqrt(np.maximum(0,v-np.exp(-2*refcut*t)));reflo=max(0,eigvalsh(a[:,None]*Gref*a[None,:])[-1]);refhi=np.exp(-2*refcut*t)+max(0,eigvalsh(d[:,None]*Gref*d[None,:])[-1]);lb=0;ub=np.exp(-2*refev[0]*t)
    for rank in [2,4,8,16]:
     cut=exact[0][rank]**2-1e-10;lam=refev[0]-1e-10
     lo,hi,delta,err=encl(Gfull[:rank,:rank],rho[:rank],es[:rank],cut,lam,t);lb=max(lb,lo);ub=min(ub,hi)
     assert lo<=refhi+1e-10 and hi>=reflo-1e-10 and lb<=ub+1e-10
     rows.append(dict(L=L,Lnew=Lnew,n=n,t=t,rank=rank,lo=np.sqrt(lo),hi=np.sqrt(hi),bestlo=np.sqrt(lb),besthi=np.sqrt(ub),reflo=np.sqrt(reflo),refhi=np.sqrt(refhi),projector=delta,function_error=err,global_bound=np.exp(-lam*t)))
 df=pd.DataFrame(rows);df.to_csv(OUT/'approx.csv',index=False);print(df.assign(ratio=df.besthi/df.global_bound,gap=df.besthi-df.bestlo).groupby('n')[['ratio','gap']].median());print('n',len(df),'improved',sum(df.besthi<df.global_bound*(1-1e-9)),'positive lower',sum(df.bestlo>0),'tight10%',sum(df.besthi<=1.1*df.bestlo))
if __name__=='__main__':run()
