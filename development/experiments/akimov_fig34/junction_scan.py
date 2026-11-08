"""junction_scan.py LIPID R: 1D linear law, tail contact imposed only for nodes i >= k (k = junction), prints W(k) (strict = k = 1).
Reproduction: python junction_scan.py ref 3.0 > data/junction_scan_ref_3.0.txt"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import axisym1d as A, numpy as np, time
lip=sys.argv[1]; r=float(sys.argv[2])
p=A.Pore(lip,r)
x,lam,info=p.solve(p.mask(1)); print('strict',round(info['E'],2),flush=True)
xs,ls=x,lam
res=[]
for k in [1,2,3,4,6,8,10,13,16,20,25,30,40,50]:
    if k>=p.N-2: break
    t=time.time(); xk,lk,inf=p.solve(p.mask(k),x=xs,lam=ls*np.array(p.mask(k)),mu0=10)
    f=p.report(xk)
    print(k,'rho_k=%.2f z_k=%.2f'%(f['rho'][k],f['z'][k]),'E=%.2f'%inf['E'],'c=%.1e'%inf['cmax'],'hmin=%.2f'%f['h'].min(),'%.0fs'%(time.time()-t),flush=True)
    xs,ls=xk,lk
