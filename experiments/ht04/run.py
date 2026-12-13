import numpy as np, csv, time
from pathlib import Path
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss
from thermal_fem import *
from activation import projections, patches, cert, robin
OUT=Path(__file__).parent
rows=[]
def rec(test,**kw): rows.append(dict(test=test,**kw))
def save():
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with open(OUT/'results.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
def axis(L,a,b,r):
    # qL=n*pi+atan(a/q)+atan(b/q); strictly monotone scalar equation
    q=np.array([brentq(lambda q:q*L-i*np.pi-np.arctan(a/q)-np.arctan(b/q),max(1e-14,i*np.pi/L), (i+1)*np.pi/L,xtol=1e-13) for i in range(r+1)])
    phase=np.arctan(a/q); norm=np.sqrt(L/2+(np.sin(2*(q*L-phase))+np.sin(2*phase))/(4*q))
    return q,phase,norm

def modes(x,ax,r):
    q,p,n=ax;return np.cos(np.asarray(x)[...,None]*q[:r]-p[:r])/n[:r]

def setup(H,r):
    x=axis(1,.35,.35,r);y=axis(H,2,.35,r)
    return x,y,x[0][:r,None]**2+y[0][None,:r]**2,min(x[0][r]**2+y[0][0]**2,x[0][0]**2+y[0][r]**2)

def quad(order):
    s,w=leggauss(order);s=(s+1)/2;w=w/2
    x,y=np.meshgrid(s,s,indexing='ij');N=np.stack([(1-x)*(1-y),x,(1-x)*y],axis=-1).reshape(-1,3);W=(2*np.outer(w,w)*(1-x)).ravel();return N,W

def coeff(p,C,d,vol,ax,ay,r,order=8):
    N,W=quad(order);out=np.zeros((r,r))
    for k in range(0,len(C),128):
        sl=slice(k,k+128);X=np.einsum('qi,eid->eqd',N,p[C[sl]]);v=(d[sl]@N.T)*vol[sl,None]*W
        fx=modes(X[:,:,0].ravel(),ax,r);fy=modes(X[:,:,1].ravel(),ay,r)
        out+=fx.T@(v.ravel()[:,None]*fy)
    return out

def spectral(C,L,cut,delta,eta,t):
    tail2=max(0.,delta**2-np.sum(C*C))
    # tail inverse moment, when a separate certified upper bound exists
    eta2=max(0.,eta**2-np.sum(C*C/L)); mu=max(cut,1/(2*t));
    tail_bound2=min(tail2*np.exp(-2*cut*t),eta2*mu*np.exp(-2*mu*t))
    lo=np.linalg.norm(C*np.exp(-L*t));return lo,np.sqrt(lo*lo+tail_bound2),np.sqrt(np.sum(C*C/L)+tail2/cut)

def patch_bas(delta,eta,lam,t):
    mu=max(lam,1/(2*t));return min(delta*np.exp(-lam*t),eta*np.sqrt(mu)*np.exp(-mu*t))

# Recreate HT03-E's actual aligned triangular meshes, Robin coefficients, step and a varying-temperature case.
for n in [8,16,32]:
    p,C=box_mesh((n,n));X=p[C];old=X.mean(axis=1)[:,1]<.5;ones=np.ones(len(C));M,K,*_=assemble(p,C,robin=robin);area,diam=patches(p,C,geometry(p,C)[0]);
    for case in ['step','varying']:
        w=np.where(old[:,None],0. if case=='step' else .15+.2*X[:,:,0]+.1*X[:,:,1],1. if case=='step' else 1+.1*X[:,:,0]);w=np.broadcast_to(w,C.shape).copy();out,_,vol,_=projections(p,C,M,ones,w)
        for method in ['consistent','lumped','global_qp','local_qp']:
            d=w-out[method][C];delta,eta,*_=cert(p,C,ones,1.,d,vol,1.,area,diam)
            # High modal reference, with independent quadrature order check and analytical omitted-tail bound.
            ax,ay,L,cut=setup(1,32);ref=coeff(p,C,d,vol,ax,ay,32,16 if n==8 else 12)
            refcheck=coeff(p,C,d,vol,ax,ay,32,20 if n==8 else 16);quad_diff=np.linalg.norm(ref-refcheck);assert quad_diff<1e-9
            for r in [4,8,12,16]:
                ax,ay,Lr,cutr=setup(1,r);tic=time.perf_counter();cr=coeff(p,C,d,vol,ax,ay,r,10 if n==8 else 8);elapsed=time.perf_counter()-tic
                assert np.linalg.norm(cr-ref[:r,:r])<1e-9
                for t in [.002,.02,.1]:
                    low,high,neg=spectral(cr,Lr,cutr,delta,eta,t);rlo,rhi,rneg=spectral(ref,L,cut,delta,eta,t);baseline=delta*np.exp(-t);patch=patch_bas(delta,eta,1.,t);recon=patch_bas(delta,min(eta,rneg),1.,t)
                    assert high+1e-10>=rlo and low<=rhi+1e-10
                    rec('single',n=n,case=case,method=method,r=r,t=t,delta=delta,eta=eta,reflo=rlo,refhi=rhi,naive=baseline,patch=patch,recon=recon,low=low,upper=high,combined=min(baseline,patch,recon,high),effectivity=high/rlo,quad_diff=quad_diff,ms=elapsed*1000)
    print('single n',n,flush=True);save()

# Event tracking: known modes plus norm-bounded unresolved history, with exact zero extension.
# Use actual FEM projection defects during 16 deposition events from HT03-E.
def overlap(oldax,newax,H,ro,rn):
    s,w=leggauss(max(64,2*(ro+rn)));z=(s+1)*H/2;w=w*H/2
    return modes(z,oldax,ro).T@(w[:,None]*modes(z,newax,rn))

def update(state,H,d,p,C,vol,delta,dt,r):
    q,rad,oldH,olday=state;ax,ay,L,cut=setup(H,r);cd=coeff(p,C,d,vol,ax,ay,r,10 if r<=12 else 14)
    if olday is None: trans=np.zeros_like(cd);tailq=0.
    else:
        trans=q@overlap(olday,ay,oldH,r,r);tailq=np.sqrt(max(0,np.sum(q*q)-np.sum(trans*trans)))
    taild=np.sqrt(max(0,delta**2-np.sum(cd*cd)));tail=tailq+taild
    # unknown old history may leak into slow modes; do not assume it remains fast.
    newrad=np.exp(-L[0,0]*dt)*rad+np.exp(-cut*dt)*tail
    qnew=(trans+cd)*np.exp(-L*dt)
    return (qnew,newrad,H,ay),np.linalg.norm(qnew)+newrad,max(0,np.linalg.norm(qnew)-newrad)

p,C=box_mesh((20,20));cy=p[C].mean(axis=1)[:,1]
for method in ['consistent','lumped','global_qp','local_qp']:
    old_full=np.zeros(len(p));rs=[4,8,12,24,32];states={r:(np.zeros((r,r)),0.,.2,None) for r in rs};scalar=0.;patchscalar=0.
    for j in range(1,17):
        H=.2+j*.05;sel=cy<H;P,T,ids=active_mesh(p,C,sel);orig=C[sel];old=cy[sel]<H-.05-1e-9;w=np.where(old[:,None],old_full[orig],1+.15*np.sin(2*np.pi*P[T][:,:,0]));M,K,*_=assemble(P,T,robin=robin);out,_,vol,_=projections(P,T,M,np.ones(len(T)),w);v=out[method];d=w-v[T];area,diam=patches(P,T,vol);lam=1/(H/2+H*H/2);delta,eta,*_=cert(P,T,np.ones(len(T)),1.,d,vol,lam,area,diam);dt=.005
        scalar=np.exp(-lam*dt)*(scalar+delta);patchscalar=np.exp(-lam*dt)*patchscalar+patch_bas(delta,eta,lam,dt)
        results={}
        for r in rs:
            tic=time.perf_counter();states[r],upper,lower=update(states[r],H,d,P,T,vol,delta,dt,r);ms=(time.perf_counter()-tic)*1000;results[r]=(upper,lower,ms)
        refhi,reflo,_=results[32]
        for r,(upper,lower,ms) in results.items():
            assert upper+1e-10>=reflo and lower<=refhi+1e-10
            rec('growth',method=method,j=j,r=r,H=H,delta=delta,naive=scalar,patch=patchscalar,upper=upper,low=lower,reflo=reflo,refhi=refhi,ms=ms)
        s=ThetaSolver(M,K)
        for _ in range(2):v=s.step(v,dt/2)
        old_full[ids]=v
    print('growth',method,flush=True);save()
fields=list(dict.fromkeys(k for row in rows for k in row))
with open(OUT/'results.csv','w') as f:
    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
print('rows',len(rows),flush=True)
