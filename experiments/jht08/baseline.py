from heterogeneous import *
import pandas as pd
# exact 1D elliptic reconstruction -v'' = f_h, v'(0)=v(0), v'(L)=0.
def reconerr(x,u,M,K):
 f=solve(M,K@u,assume_a='pos');h=np.diff(x);I=h*(f[:-1]+f[1:])/2;g=np.cumsum(I[::-1])[::-1];a=g[0];inc=h*g-h*h*(f[:-1]/2+np.diff(f)/6);base=a+np.r_[0,np.cumsum(inc[:-1])];v=base[:,None]+h[:,None]*g[:,None]*z-h[:,None]**2*(f[:-1,None]*z**2/2+np.diff(f)[:,None]*z**3/6);d=v-u[:-1,None]-np.diff(u)[:,None]*z;return np.sqrt(np.sum(h*(d*d@w))),f

def run(c,n,dt,N=128):
 lens=np.array([.5,.25,.25])*np.array(c);old=None;B=0.;rad=0.;rows=[]
 for j in range(3):
  x=mesh(lens[:j+1],n);M,K=matrices(x);ax=eig(x[-1],N);lam=ax[0][0]**2-1e-10
  if old is None:u=np.full(len(x),.2);a=const(0,x[-1],.2,ax,N);initial=.2*np.sqrt(x[-1])
  else:
   b=[0,1,.6][j];u,do,dd=transfer(old,u,x,b);B=np.hypot(B+do,dd);a=oldcoeff@overlap(oldax,ax,old[-1],N)+const(old[-1],x[-1],b,ax,N);initial=np.linalg.norm(oldcoeff)+b*np.sqrt(x[-1]-old[-1])
  er,f=reconerr(x,u,M,K);zbound=B+er;start=zbound;maxE=er;S=[];T=[]
  for step in range(round(.04/dt)):
   v=solve(M+dt*K,M@u,assume_a='pos');ev,fv=reconerr(x,v,M,K);s,_=reconerr(x,(v-u)/dt,M,K);df=fv-f;tt=np.sqrt(df@M@df);S.append(s);T.append(tt);maxE=max(maxE,ev)
   # Exact endpoint estimate by Duhamel with L2 RHS norms, no unknown elliptic constant.
   xdt=lam*dt;I0=-np.expm1(-xdt)/lam;I1=(1-(1+xdt)*np.exp(-xdt))/(lam*lam*dt)
   zbound=np.exp(-xdt)*zbound+I0*s+I1*tt;endpoint=zbound+ev
   # Sutton Lemma 4.10 BE specialization: p=1,2,infinity, alpha=lam for lambda_parameter=.5.
   length=(step+1)*dt
   def accum(vals):
    vals=np.array(vals);return min(dt*sum(vals),np.sqrt(-np.expm1(-2*lam*length)/(2*lam))*np.sqrt(dt*(vals@vals)),-np.expm1(-lam*length)/lam*max(vals))
   sup=start+maxE+np.sqrt(2)*(accum(S)+accum(T));B=min(endpoint,sup)
   a*=np.exp(-ax[0][:N]**2*dt);rad+=initial*np.exp(-ax[0][N]**2*dt) if step==0 else 0.;cf=coeff(x,v,ax,N);err=np.sqrt(max(0,v@M@v+a@a-2*cf@a));assert err+rad<=endpoint+1e-9 and err+rad<=sup+1e-9
   rows.append(dict(capacity=str(c),n=n,dt=dt,event=j,step=step,error=err,reference_radius=rad,elliptic_endpoint=endpoint,sutton_interval_sup=sup,best=B));u=v;f=fv
  old=x;oldax=ax;oldcoeff=a
 return rows
if __name__=='__main__':
 rows=[]
 for c in [(1,1,1),(1,3,.5)]:
  for n in [4,8,16]:
   for dt in [.01,.005,.0025]:rows+=run(c,n,dt)
 df=pd.DataFrame(rows);df.to_csv(OUT/'baseline.csv',index=False);print('rows',len(df));print(df[['elliptic_endpoint','sutton_interval_sup','best']].div(df.error,axis=0).agg(['median','max']))
