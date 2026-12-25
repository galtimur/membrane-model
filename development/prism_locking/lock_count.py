import numpy as np
rng=np.random.default_rng(0)
def mesh(n, jitter, diag):
    g=np.linspace(0,1,n); P=np.array([[x,y] for y in g for x in g])
    inner=[(i,j) for j in range(1,n-1) for i in range(1,n-1)]
    for i,j in inner: P[j*n+i]+=jitter*(rng.random(2)-0.5)/(n-1)
    T=[]
    for j in range(n-1):
        for i in range(n-1):
            a,b,c,d=j*n+i,j*n+i+1,(j+1)*n+i,(j+1)*n+i+1
            if diag=='alt' and (i+j)%2: T+= [(a,b,c),(b,d,c)]
            else: T+=[(a,b,d),(a,d,c)]
    free=[j*n+i for i,j in inner]
    return P,np.array(T),free
def nullity(A):
    s=np.linalg.svd(A,compute_uv=False); return A.shape[1]-np.sum(s>1e-10*s[0])
def run(n,jitter,diag):
    P,tri,free=mesh(n,jitter,diag); V=len(P); F=len(tri); idx={v:k for k,v in enumerate(free)}
    nT=np.zeros((F,2*len(free))); nV=np.zeros((V,2*len(free)))
    for t,(a,b,c) in enumerate(tri):
        u,w=P[b]-P[a],P[c]-P[a]; s=np.sign(u[0]*w[1]-u[1]*w[0])
        for i,j,k in [(a,b,c),(b,c,a),(c,a,b)]:
            gr=0.5*s*np.array([P[j][1]-P[k][1], P[k][0]-P[j][0]])
            if i in idx:
                nT[t,2*idx[i]:2*idx[i]+2]+=gr
                for v in (a,b,c): nV[v,2*idx[i]:2*idx[i]+2]+=gr/3
    print(f"n={n} jitter={jitter} diag={diag}: V={V} F={F} free DOF={2*len(free)} | left: per-face={nullity(nT)}, per-node={nullity(nV)}")
for n in (8,12,16):
    run(n,0,'same'); run(n,0,'alt'); run(n,0.6,'same')
