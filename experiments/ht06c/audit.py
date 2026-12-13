import numpy as np,time
from scipy.optimize import brentq
from scipy.sparse.linalg import eigsh
from scipy.linalg import eigh
from run import Model,mesh,norm,write

def line(a,b,n):
 if a+b==0:return (n*np.pi)**2
 f=lambda x:x-n*np.pi-np.arctan(a/x)-np.arctan(b/x)
 return brentq(f,max(1e-12,n*np.pi), (n+1)*np.pi+1e-10)**2

def bracket(h,howmany=12):
 cells={(i,j) for i,H in enumerate(h) for j in range(H)};s=[]
 for i,j in cells:
  a,b,c,d=[float(z not in cells) for z in [(i-1,j),(i+1,j),(i,j-1),(i,j+1)]]
  x=[line(a,b,k) for k in range(howmany)];y=[line(c,d,k) for k in range(howmany)];s.extend((np.array(x)[:,None]+np.array(y)[None,:]).ravel())
 return np.sort(s)[:howmany]

def run():
 rows=[];refs=[]
 for name,h in [('L',[3,1]),('stair',[3,2,1]),('U',[3,1,3])]:
  # independent refined semidiscrete reference (not continuum enclosure)
  f=Model(*mesh(h,16));d=(f.Q[...,1]>1).astype(float)-.3;b=f.load(d);v=f.mass.solve(b);l,X=eigh(f.K.toarray(),f.M.toarray());a=X.T@(f.M@v)
  lower=bracket(h,14)
  for n in [4,8,12]:
   m=Model(*mesh(h,n));m.lam=max(m.lam,lower[0]-1e-12);start=time.perf_counter();val,V=eigsh(m.K,k=12,M=m.M,sigma=0,which='LM');i=np.argsort(val);val=val[i];V=V[:,i];z=np.zeros(len(m.p));zg=np.zeros((len(m.F),len(m.FQ[0])))
   es=np.array([m.eta(V[:,j],z,val[j]*m.eval(V[:,j]),zg) for j in range(12)])
   for rank in [1,2,3,4,6,8,12]:
    cutoff=lower[rank];ok=val[rank-1]<cutoff
    ep=np.sqrt(np.sum((np.sqrt(cutoff)/(cutoff-val[:rank])*es[:rank])**2)) if ok else np.nan
    rows.append(dict(case=name,n=n,rank=rank,ritz_max=val[rank-1],cutoff_lower=cutoff,gap_valid=ok,projector_upper=ep))
   # select strongest guaranteed projector if available (cap at 1); otherwise gap-free
   cand=[(min(1.,r['projector_upper']),r['rank'],r['cutoff_lower']) for r in rows if r['case']==name and r['n']==n and r['gap_valid']]; eps,rank,cut=min(cand) if cand else (1.,8,0.)
   if eps>=1:rank=8;cut=0.
   d=(m.Q[...,1]>1).astype(float)-.3;alpha=V[:,:rank].T@m.load(d);delta=m.l2(d);rem=np.sqrt(max(0,delta**2-alpha@alpha));rho=val[:rank];coeff=abs(alpha)*es[:rank];s=rho[:,None]+rho[None,:]-m.lam
   for t in [.01,.05,.2,1.]:
    errref=np.linalg.norm(a*np.exp(-l*t));qnorm=np.linalg.norm(alpha*np.exp(-rho*t));integral=np.exp(-m.lam*t)*np.sum(coeff[:,None]*coeff[None,:]*(-np.expm1(-s*t))/s);qerr=np.sqrt(integral)
    tail=min(rem*np.exp(-m.lam*t),rem*np.sqrt(eps**2*(np.exp(-2*m.lam*t)-np.exp(-2*cut*t))+np.exp(-2*cut*t))) if cut>0 else rem*np.exp(-m.lam*t)
    base=delta*np.exp(-m.lam*t);energy=qnorm+np.sqrt(np.exp(-m.lam*t)*rem**2+integral);bnd=min(base,energy,qnorm+qerr+tail)
    refs.append(dict(case=name,n=n,rank=rank,t=t,projector=eps,cut=cut,lambda_lower=m.lam,reference=errref,base=base,bound=bnd,raw_energy=energy,raw_split=qnorm+qerr+tail,setup_ms=(time.perf_counter()-start)*1000))
 write('projector.csv',rows);write('propagation.csv',refs)
if __name__=='__main__':run()
