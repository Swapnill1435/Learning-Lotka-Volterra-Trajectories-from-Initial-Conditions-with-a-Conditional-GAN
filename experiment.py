"""Run from any directory with Python 3.12. Outputs go beside this script."""
from pathlib import Path
import json
import platform
import numpy as np
import scipy
from scipy.signal import find_peaks
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
rng = np.random.default_rng(210)
conditions = rng.uniform([15, 3], [45, 12], size=(384, 2))
train, val, test = np.split(rng.permutation(384), [256, 320])

def field(u):
    x, y = u.T
    return np.column_stack((x*(.1-.02*y), y*(.01*x-.1)))

def integrate(u, horizon, h=.1, stride=20, euler=False):
    u = np.array(u, dtype=float, copy=True)
    values = [u.copy()]
    for k in range(round(horizon/h)):
        a = field(u)
        if euler:
            u += h*a
        else:
            b = field(u+h*a/2)
            c = field(u+h*b/2)
            d = field(u+h*c)
            u += h*(a+2*b+2*c+d)/6
        if (k+1) % stride == 0:
            values.append(u.copy())
    return np.stack(values, axis=1)

raw = integrate(conditions, 200)
mean, scale = raw[train].mean((0,1)), raw[train].std((0,1))
def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)
x = tensor(((raw-mean)/scale).reshape(384,-1))
c = tensor((conditions-conditions[train].mean(0))/conditions[train].std(0))
nn_index = torch.cdist(c[test], c[train]).argmin(1).numpy()
nearest = raw[train[nn_index]]
np.savez_compressed(out/'reference.npz', conditions=conditions, trajectories=raw,
                    train=train, validation=val, test=test, time=np.arange(0,201,2))

def network(dims):
    layers = []
    for i,j in zip(dims[:-1],dims[1:]):
        layers.extend([nn.Linear(i,j), nn.LeakyReLU(.2)])
    return nn.Sequential(*layers[:-1])

def amplitudes(a):
    return np.ptp(a[:,:,0],axis=1)
edges = np.quantile(amplitudes(raw[train]), [.25,.5,.75])
def timing(a):
    periods, lags = [], []
    for prey,pred in a.transpose(0,2,1):
        p = find_peaks(prey, distance=20, prominence=3)[0]
        q = find_peaks(pred, distance=20, prominence=1.5)[0]
        periods.append(2*np.median(np.diff(p)) if len(p)>1 else np.nan)
        pairs = [q[q>v][0]-v for v in p if np.any(q>v)]
        lags.append(2*np.median(pairs) if pairs else np.nan)
    return np.array(periods), np.array(lags)
def measure(a):
    y=raw[test]
    bins=np.digitize(amplitudes(a),edges)
    counts=np.bincount(bins,minlength=4)
    freq=counts[counts>0]/len(a)
    z=dict(rmse=np.sqrt(((a-y)**2).mean((0,1))).tolist(),
        quartiles=counts.tolist(), entropy=float(-(freq*np.log(freq)).sum()),
        regime_accuracy=float((bins==np.digitize(amplitudes(y),edges)).mean()),
        negative_fraction=float((a<0).mean()))
    for key,v,w in zip(['period','lag'],timing(a),timing(y)):
        good=np.isfinite(v+w)
        z[key] = [float(np.abs(v[good]-w[good]).mean()),int(good.sum())] if good.any() else [None,0]
    return z
results={'versions':[platform.python_version(),torch.__version__,np.__version__,scipy.__version__,matplotlib.__version__],
         'thresholds':edges.tolist(),'reference':measure(raw[test]),'nearest':measure(nearest)}
loss=nn.BCEWithLogitsLoss()
for seed in [11,22,33]:
    torch.manual_seed(seed)
    g=network([10,128,256,202])
    d=network([204,128,64,1])
    og=torch.optim.Adam(g.parameters(),lr=.001,betas=(.5,.999))
    od=torch.optim.Adam(d.parameters(),lr=.0005,betas=(.5,.999))
    zv=torch.randn(64,8)
    best=float('inf')
    for epoch in range(1,121):
        for index in torch.randperm(len(train)).split(32):
            ids=train[index.numpy()]
            cc=c[ids]
            fake=g(torch.cat([cc,torch.randn(len(ids),8)],1))
            real_logit=d(torch.cat([cc,x[ids]],1))
            fake_logit=d(torch.cat([cc,fake.detach()],1))
            dl=(loss(real_logit,torch.ones_like(real_logit))+loss(fake_logit,torch.zeros_like(fake_logit)))/2
            od.zero_grad()
            dl.backward()
            od.step()
            logits=d(torch.cat([cc,fake],1))
            gl=loss(logits,torch.ones_like(logits))+20*(fake-x[ids]).abs().mean()
            og.zero_grad()
            gl.backward()
            og.step()
        with torch.no_grad():
            score=(g(torch.cat([c[val],zv],1))-x[val]).abs().mean().item()
            if score<best:
                best=score
                chosen=epoch
                weights={k:v.clone() for k,v in g.state_dict().items()}
    torch.save(weights, out / f"generator_{seed}.pt")
    g.load_state_dict(weights)
    with torch.no_grad():
        gen=torch.Generator().manual_seed(seed+1000)
        pred=g(torch.cat([c[test],torch.randn(64,8,generator=gen)],1)).numpy().reshape(64,101,2)*scale+mean
    results[str(seed)] = dict(epoch=chosen, validation_mae=best, **measure(pred))
    np.save(out/f'prediction_{seed}.npy',pred)
    print(seed, chosen, flush=True)

def save(name):
    plt.tight_layout()
    fig=plt.gcf()
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for axis in fig.axes:
        key=axis.get_legend()
        if key is not None:
            box=key.get_window_extent(renderer)
            assert not box.overlaps(axis.get_window_extent(renderer))
            assert fig.bbox.contains(*box.get_points()[0]) and fig.bbox.contains(*box.get_points()[1])
    plt.savefig(out/name,dpi=250,bbox_inches='tight',pad_inches=.08)
    plt.close()
for horizon in [200,500]:
    ref=integrate([[40,9]],horizon)[0]
    plt.figure(figsize=(7,2.9))
    plt.plot(np.arange(0,horizon+1,2),ref)
    plt.legend(['Prey','Predator'],loc='lower center',bbox_to_anchor=(.5,1.04),frameon=False,ncol=2)
    plt.xlabel('Simulation time')
    plt.ylabel('Population')
    save(f'reference_{horizon}.png')
pred=np.load(out/'prediction_11.npy')
fig,axes=plt.subplots(2,1,figsize=(7,4),sharex=True)
for j,ax in enumerate(axes):
    for ar,style,name in [(raw[test],'-','Reference'),(pred,'--','Conditional GAN'),(nearest,':','Nearest training trajectory')]:
        ax.plot(np.arange(0,201,2),ar[0,:,j],style,label=name)
    ax.set_ylabel(['Prey','Predator'][j])
axes[0].legend(fontsize=9,loc='lower center',bbox_to_anchor=(.5,1.04),frameon=False,ncol=3)
axes[1].set_xlabel('Simulation time')
save('test_example.png')
plt.figure(figsize=(7,3))
for i,k in enumerate(['reference','nearest','11','22','33']):
    plt.bar(np.arange(4)+i*.15,results[k]['quartiles'],.13,label={'reference':'Reference','nearest':'Retrieval'}.get(k,'GAN '+k))
plt.xticks(np.arange(4)+.3,['Q1','Q2','Q3','Q4'])
plt.ylabel('Test trajectories')
plt.xlabel('Prey peak-to-peak amplitude regime')
plt.legend(loc='lower center',bbox_to_anchor=(.5,1.04),frameon=False,ncol=5,fontsize=9)
save('coverage.png')
(out/'results.json').write_text(json.dumps(results,indent=2))

