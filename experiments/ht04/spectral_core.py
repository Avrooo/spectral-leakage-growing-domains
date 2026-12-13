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

