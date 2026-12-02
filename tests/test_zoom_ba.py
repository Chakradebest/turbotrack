import sys; import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "turbotrack"))
import numpy as np, torch, time
from engine import ba
rng=np.random.default_rng(2)
def look_at(c,tg):
    z=tg-c; z/=np.linalg.norm(z); x=np.cross(z,[0,-1,0]); x/=np.linalg.norm(x); y=np.cross(z,x); R=np.stack([x,y,z]); return R,-R@c
Nc,Np=80,4000
Xw=rng.uniform([-4,-1,-4],[4,2,4],(Np,3))
RT=[look_at(np.array([8*np.sin(a),-1.5,-8*np.cos(a)]),np.zeros(3)) for a in np.linspace(0,0.7,Nc)]
Rs=np.array([r for r,_ in RT]); ts=np.array([t for _,t in RT])
fgt=1200*(1+1.0*np.linspace(0,1,Nc)**1.5)   # zoom 1200 -> 2400
ci,pi,xy=[],[],[]
for i in range(Nc):
    Pc=Xw@Rs[i].T+ts[i]; u=Pc[:,:2]/Pc[:,2:]; p=fgt[i]*u+[960,540]
    ok=(p[:,0]>0)&(p[:,0]<1920)&(p[:,1]>0)&(p[:,1]<1080); idx=np.nonzero(ok)[0]
    ci.append(np.full(len(idx),i)); pi.append(idx); xy.append(p[idx]+rng.normal(0,.5,(len(idx),2)))
ci,pi,xy=map(np.concatenate,(ci,pi,xy))
Rp=np.array([ba.so3_exp(torch.tensor(rng.normal(size=(1,3))*0.005)).numpy()[0]@r for r in Rs]); tp=ts+rng.normal(0,.03,ts.shape)
Xp=Xw+rng.normal(0,.03,Xw.shape); cf=np.zeros(Nc,bool); cf[0]=True; Rp[0]=Rs[0]; tp[0]=ts[0]
f0=fgt*(1+rng.normal(0,0.05,Nc)); f0[0]=fgt[0]
t0=time.time()
out=ba.bundle_adjust(Rp,tp,Xp,ci,pi,xy,[1500,0,0,960,540],cam_fixed=cf,cam_focal=f0,cam_time=np.arange(Nc),max_iters=40,device=torch.device("cpu"),dtype=torch.float64)
fe=out["focal_cam"]
print("zoom BA rms %.3f -> %.3f, focal err mean %.2f%% max %.2f%%, %.1fs"%(out["rms0"],out["rms"],100*np.mean(abs(fe-fgt)/fgt),100*np.max(abs(fe-fgt)/fgt),time.time()-t0))
