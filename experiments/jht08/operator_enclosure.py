"""Two-sided operator norm enclosure for transfer of an old unresolved tail."""
from leakage import *

def gram(oldax,ax,L,p,m):
 a,phase,n=ax;a=a[:m,None];phase=phase[:m,None];n=n[:m,None]
 def I(q,ph):return L*np.sinc(q*L/(2*np.pi))*np.cos(q*L/2-ph)
 G=.5*(I(a-a.T,phase-phase.T)+I(a+a.T,phase+phase.T))/(n*n.T)
 C=overlap(oldax,ax,L,max(p,m))[:p,:m]; G-=C.T@C;return (G+G.T)/2

def encl(G,ev,cut,t):
 a=np.exp(-2*ev*t);w=np.exp(-2*cut*t);s=np.sqrt(a);d=np.sqrt(np.maximum(0,a-w));lo=max(0,eigvalsh(s[:,None]*G*s[None,:])[-1]);hi=w+max(0,eigvalsh(d[:,None]*G*d[None,:])[-1]);return lo,hi
if __name__=='__main__':
 rows=[]
 for L,Lnew in [(.5,.75),(.5,1.25),(1.25,1.375),(.75,1.)]:
  a=eig(L,128);b=eig(Lnew,128)
  for p in [4,8,16,32]:
   for t in [.0001,.001,.005,.02]:
    reflo,refhi=encl(gram(a,b,L,p,128),b[0][:128]**2,b[0][128]**2,t);oldlo=0;oldhi=1
    for m in [4,8,16,32,64]:
     G=gram(a,b,L,p,m);lo,hi=encl(G,b[0][:m]**2,b[0][m]**2,t);gap=np.exp(-2*b[0][m]**2*t)
     assert lo<=refhi+1e-12 and hi>=reflo-1e-12 and hi-lo<=gap+1e-12 and lo>=oldlo-1e-12 and hi<=oldhi+1e-12
     rows.append(dict(L=L,Lnew=Lnew,old_rank=p,new_rank=m,t=t,lower=np.sqrt(lo),upper=np.sqrt(hi),reference_lower=np.sqrt(reflo),reference_upper=np.sqrt(refhi),squared_width=hi-lo,squared_width_ceiling=gap,global_bound=np.exp(-b[0][0]**2*t)));oldlo=lo;oldhi=hi
 df=pd.DataFrame(rows);df.to_csv(OUT/'operator_enclosure.csv',index=False);print('checks',len(df));print(df.groupby('new_rank').squared_width.agg(['median','max']));print('max ratio', (df.upper/df.global_bound).max());print('median contraction ratios',df.assign(ratio=df.upper/df.global_bound).groupby('new_rank').ratio.median())
