"""Controlled continuous-demand synthetic DGP; no London observations."""
import math
import numpy as np
from scipy.stats import norm
from src.calibration_windows import Event

STRENGTHS={"unshifted":[0.],"abrupt_location":[.5,1.,2.],
           "gradual_location":[.5,1.,2.],"variance":[1.25,1.5,2.],
           "covariate":[.5,1.,2.],"dependence":[.3,.7,.9],
           "combined":[1.]}

def generate(scenario,strength,seed,alpha=.1,train_n=1440,cal_n=1440,test_n=2880,change=720):
    if scenario not in STRENGTHS or strength not in STRENGTHS[scenario]:raise ValueError("scenario")
    rng=np.random.default_rng(seed)
    total=train_n+cal_n+test_n
    eta=rng.normal(size=total); innovations=rng.normal(size=total)
    rho=strength if scenario=="dependence" else (.7 if scenario=="combined" else 0.)
    z=np.empty(total); z[0]=rng.normal()
    for i in range(1,total):z[i]=rho*z[i-1]+math.sqrt(1-rho*rho)*innovations[i]
    idx=np.arange(total); off=idx-train_n-cal_n
    changed=off>=change
    c=np.where(changed,strength,0.) if scenario=="covariate" else np.zeros(total)
    x=eta+c
    h=idx%24; d=(idx//24)%7
    m=100+20*np.sin(2*np.pi*h/24)+10*np.cos(2*np.pi*h/24)+8*(d<5)+12*x
    sigma=8+6/(1+np.exp(-x))
    b=np.zeros(total); a=np.ones(total)
    if scenario=="abrupt_location":b=np.where(changed,strength,0.)
    if scenario=="gradual_location":b=strength*np.clip((off-change+1)/720,0,1)
    if scenario=="variance":a=np.where(changed,strength,1.)
    if scenario=="combined":b=np.where(changed,1.,0.);a=np.where(changed,1.5,1.)
    y=m+sigma*(b+a*z)
    lower=m+sigma*norm.ppf(alpha/2);upper=m+sigma*norm.ppf(1-alpha/2)
    # Forecast is fixed analytic, based on known issued-time calendar and X.
    events=[Event(int(i),int(i-1),int(i),float(lower[i]),float(upper[i]),float(m[i]),float(y[i]))
            for i in range(train_n,total)]
    return events[:cal_n],events[cal_n:],dict(x=x,y=y,mean=m,sigma=sigma,z=z,b=b,a=a)
