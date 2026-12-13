from individual import *
from heterogeneous import z,w
# Exact elliptic reconstruction of 1D Ritz vectors, A vtilde=rho v_h.
def reconstruct(x,V,rho):
 h=np.diff(x);f=V*rho[None,:];I=h[:,None]*(f[:-1]+f[1:])/2;g=np.cumsum(I[::-1],axis=0)[::-1];inc=h[:,None]*g-h[:,None]**2*(f[:-1]/2+np.diff(f,axis=0)/6);base=g[0]+np.vstack([np.zeros(len(rho)),np.cumsum(inc[:-1],axis=0)]);hq=h[:,None,None];zq=z[None,:,None];u=base[:,None,:]+hq*g[:,None,:]*zq-hq*hq*(f[:-1,None,:]*zq*zq/2+np.diff(f,axis=0)[:,None,:]*zq**3/6);orig=(1-zq)*V[:-1,None,:]+zq*V[1:,None,:];weight=h[:,None]*w[None,:];norms=np.sqrt(np.einsum('eq,eqi,eqi->i',weight,u,u));res=rho*np.sqrt(np.einsum('eq,eqi,eqi->i',weight,u-orig,u-orig))/norms;return u/norms[None,None,:],res

def stronger(G,rho,res,lows,lam,t):
 m=len(rho);cut=lows[m];tail=np.exp(-2*cut*t)
 if np.any(rho>=lows[1:m+1]):return 0.,np.exp(-2*lam*t),np.ones(m)*2
 eps=[]
 for i in range(m):
  gap=min(lows[i+1]-rho[i],rho[i]-rho[i-1] if i else np.inf)
  if i and rho[i-1]>=lows[i]: e=2.
  else:
   d=min(1.,res[i]/gap);e=np.sqrt(2*d*d/(1+np.sqrt(max(0,1-d*d))))
  eps.append(e)
 eps=np.array(eps);w=np.exp(-rho*t);d=np.sqrt(np.maximum(0,np.exp(-2*lows[:m]*t)-tail))
 nrm=lambda a:np.sqrt(max(0,eigvalsh(a[:,None]*G*a[None,:])[-1]))
 lo=max(0,nrm(w)-np.linalg.norm(w*eps))**2;hi=min(np.exp(-2*lam*t),tail+(nrm(d)+np.linalg.norm(d*eps))**2);return lo,hi,eps

def run():
 rows=[]
 for L,Lnew in [(.5,.75),(.5,1.25),(.75,1.)]:
  ax=eig(Lnew,160);refev=ax[0][:160]**2;refcut=ax[0][160]**2
  for n in [32,128,256]:
   xo=mesh([L],n);xn=mesh([L,Lnew-L],n);Mo,ro,Vo,eo=ritz(xo,4);M,rho,V,es=ritz(xn,16);Vrec,rs=reconstruct(xn,V,rho);Vo_q=(1-z[None,:,None])*Vo[:-1,None,:]+z[None,:,None]*Vo[1:,None,:];weights=np.diff(xo)[:,None]*w[None,:];G=np.einsum('eq,eqi,eqj->ij',weights,Vrec[:n],Vrec[:n]);C=np.einsum('eq,eqi,eqj->ij',weights,Vo_q,Vrec[:n]);G-=C.T@C;G=(G+G.T)/2;Gr=gram_ref(xo,Vo,ax,160)
   for t in [.001,.005,.02,.1]:
    wt=np.exp(-refev*t);d=np.sqrt(np.maximum(0,wt*wt-np.exp(-2*refcut*t)));rlo=max(0,eigvalsh(wt[:,None]*Gr*wt[None,:])[-1]);rhi=np.exp(-2*refcut*t)+max(0,eigvalsh(d[:,None]*Gr*d[None,:])[-1]);lb=0;ub=np.exp(-2*refev[0]*t)
    for m in [2,4,8,16]:
     lows=refev[:m+1]-1e-10;lo,hi,eps=stronger(G[:m,:m],rho[:m],rs[:m],lows,lows[0],t);lb=max(lb,lo);ub=min(ub,hi);assert lo<=rhi+1e-10 and hi>=rlo-1e-10 and lb<=ub+1e-10
     rows.append(dict(L=L,Lnew=Lnew,n=n,t=t,rank=m,lo=np.sqrt(lo),hi=np.sqrt(hi),bestlo=np.sqrt(lb),besthi=np.sqrt(ub),reflo=np.sqrt(rlo),refhi=np.sqrt(rhi),max_vector_error=eps.max(),global_bound=np.exp(-lows[0]*t)))
 df=pd.DataFrame(rows);df.to_csv(OUT/'reconstructed.csv',index=False);g=df[df['rank']==16];print(g.assign(ratio=g.besthi/g.global_bound,eff=g.besthi/g.reflo,ratio2=g.besthi/g.bestlo).groupby('n')[['ratio','eff','ratio2']].median());print('n',len(df),'improved',sum(df.besthi<df.global_bound*(1-1e-9)),'positive lower',sum(df.bestlo>0),'tight10%',sum(df.besthi<=1.1*df.bestlo),'max eff',g.besthi.div(g.reflo).max(),'cases stop',sum(g.besthi<=1.1*g.bestlo));print('cases 16 rank max eff by n',g.assign(eff=g.besthi/g.reflo).groupby('n').eff.max());print('first stopping rank',df[df.besthi<=1.1*df.bestlo].groupby(['L','Lnew','n','t'])['rank'].min().value_counts())
if __name__=='__main__':run()
