import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "turbotrack"))
import numpy as np, torch
from engine import ba

rng = np.random.default_rng(0)
def rot(axis, ang):
    return ba.so3_exp(torch.tensor([np.asarray(axis)*ang])).numpy()[0]

# jacobian check
dev, dt = torch.device("cpu"), torch.float64
R = torch.tensor(rot([0.2,1,0.1], 0.3))[None]; tt = torch.tensor([[0.1,-0.2,0.3]], dtype=dt)
X = torch.tensor([[0.5,0.3,4.0]], dtype=dt); xy = torch.zeros(1,2,dtype=dt)
f,k1,k2,cx,cy = 1500.,0.05,-0.02,960.,540.
res, v, Jc, Jx, Ji = ba._project(R, tt, X, xy, f,k1,k2,cx,cy, True)
eps=1e-6; num = np.zeros((2,12))
for j in range(12):
    d = np.zeros(12); d[j]=eps
    R2 = ba.so3_exp(torch.tensor(d[None,:3])) @ R; t2 = tt + torch.tensor(d[None,3:6]); X2 = X + torch.tensor(d[None,6:9])
    ff,kk1,kk2 = f+d[9], k1+d[10], k2+d[11]
    r2 = ba._project(R2,t2,X2,xy,ff,kk1,kk2,cx,cy,False)[0]
    num[:,j] = ((r2-res)/eps).numpy()[0]
ana = np.concatenate([Jc[0].numpy(), Jx[0].numpy(), Ji[0].numpy()],1)
print("max jac err", np.abs(num-ana).max(), "scale", np.abs(ana).max())

# BA convergence test
Nc, Np = 60, 3000
Xw = rng.uniform([-5,-3,6],[5,3,14],(Np,3))
Rs, ts = [], []
for i in range(Nc):
    Ri = rot([0,1,0], 0.004*i) ; c = np.array([0.05*i, 0.01*np.sin(i/5), 0.0])
    Rs.append(Ri); ts.append(-Ri@c)
Rs, ts = np.array(Rs), np.array(ts)
intr = np.array([1800., -0.08, 0.02, 960., 540.])
ci, pi, xy = [], [], []
for i in range(Nc):
    Pc = Xw@Rs[i].T + ts[i]; u = Pc[:,:2]/Pc[:,2:]; r2=(u**2).sum(1,keepdims=True)
    p = intr[0]*u*(1+intr[1]*r2+intr[2]*r2**2) + intr[3:5]
    ok = (p[:,0]>0)&(p[:,0]<1920)&(p[:,1]>0)&(p[:,1]<1080)
    idx = np.nonzero(ok)[0]; ci.append(np.full(len(idx), i)); pi.append(idx); xy.append(p[idx]+rng.normal(0,0.5,(len(idx),2)))
ci, pi, xy = map(np.concatenate,(ci,pi,xy))
out_idx = rng.choice(len(xy), len(xy)//50, replace=False); xy[out_idx] += rng.uniform(-50,50,(len(out_idx),2))
Rp = np.array([rot(rng.normal(size=3), 0.01) @ r for r in Rs]); tp = ts + rng.normal(0,0.05,ts.shape)
Xp = Xw + rng.normal(0,0.1,Xw.shape)
cf = np.zeros(Nc,bool); cf[0]=True; Rp[0]=Rs[0]; tp[0]=ts[0]
for dtype in [torch.float64, torch.float32]:
    t0=time.time()
    out = ba.bundle_adjust(Rp, tp, Xp, ci, pi, xy, [1500.,0,0,960,540], cam_fixed=cf, intr_free=(True,True,True), huber=2.0, max_iters=60, device=dev, dtype=dtype)
    inl = out["err"]<3
    print(dtype, "obs", len(xy), "rms0 %.2f rms %.3f inlier-rms %.3f"%(out["rms0"], out["rms"], np.sqrt((out["err"][inl]**2).mean())), "intr", out["intr"][:3].round(4), "iters", out["iters"], "time %.2fs"%(time.time()-t0))
# pose-only
Ro, to_, e = ba.refine_poses(Rp, tp, Xw[pi], ci, xy, intr, Nc, device=dev, dtype=dt)
print("pose-only median err", np.median(e), "rot err deg", np.degrees(np.max([np.arccos(np.clip((np.trace(Ro[i].T@Rs[i])-1)/2,-1,1)) for i in range(Nc)])))
