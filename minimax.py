"""Proposition 2 check: worst-case regret of a fixed blend weight under a power-law tail, and the minimax weight (Sect. 3).
  python -I minimax.py
"""
import numpy as np
def pk(k): return 1-2**(-1/k)
def med_err(c,rho,beta,k):
    p=pk(k); umax=p**(-1/beta)
    F=lambda u: 0.0 if u<=0 else (1.0 if u>=umax else 1-(1-p*u**beta)**k)
    a=(1-c)*rho
    if c==0: return rho
    lo,hi=0.0,max(a,c*umax)+1
    for _ in range(60):
        t=(lo+hi)/2
        if F((a+t)/c)-F((a-t)/c)<0.5: lo=t
        else: hi=t
    return (lo+hi)/2
rhos=np.linspace(0,4,81); B=[0.5,1,2,4,8]; K=[5,10,20]
for c in np.arange(0.50,0.71,0.02).tolist()+[0.588]:
    w=max(med_err(c,r,b,k)-min(r,1.0) for r in rhos for b in B for k in K)
    print(f"c={c:.3f} worst regret {w:.3f}")
