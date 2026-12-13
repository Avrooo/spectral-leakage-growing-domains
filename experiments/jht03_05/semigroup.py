"""Scalar Duhamel/analytic-semigroup majorant with affine residual envelope."""
import numpy as np

def conv(B,eta,dt,lam):
 a=min(dt,1/(2*lam)); c=1/np.sqrt(2*np.e)
 I0=2*c*np.sqrt(a); I1=2*c*a**1.5/3
 if dt>a:
  I0+=(np.exp(-lam*a)-np.exp(-lam*dt))/np.sqrt(lam)
  I1+=((1+lam*a)*np.exp(-lam*a)-(1+lam*dt)*np.exp(-lam*dt))/lam**1.5
 return np.exp(-lam*dt)*B+eta[1]*I0+(eta[0]-eta[1])*I1/dt
