"""Dataset-agnostic class-incremental engine used for BOTH NSL-KDD and CICIoT2023 (NumPy only).
Models: nn (one hidden layer, 64 ReLU, Adam 1e-3) and lr (softmax regression, SGD 0.05, L2 1e-4).
Revision additions: der (replay + stored-logit matching, DER-style), finetune_mc (fine-tuning with as many samples as replay m=200), kind 'nn2' (two hidden layers 128-64), diagnostics per run (confusion matrix, per-class average precision, timing, retained records).
Strategies: finetune, EWC, LwF (distillation, no stored data), expand (expansion: new units or a new head per stage, old weights frozen), replay (m=50/200/1000), joint (full retraining), joint_bal (class-balanced retraining).
Classes (CICIoT2023 categories): 0 Benign, 1 DDoS, 2 DoS, 3 Mirai, 4 Recon, 5 Spoofing, 6 Web-based, 7 BruteForce.
Stages (new classes only arrive; large classes first, rare last): S1 {Benign,DDoS} S2 {DoS} S3 {Mirai} S4 {Recon} S5 {Spoofing} S6 {Web-based,BruteForce}."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
import sys, json, glob, time, multiprocessing as mp
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support as prfs
import warnings
warnings.filterwarnings('ignore'); np.seterr(all='ignore')

NAMES = ['Benign', 'DDoS', 'DoS', 'Mirai', 'Recon', 'Spoofing', 'Web-based', 'BruteForce']
CIDX = {n: i for i, n in enumerate(NAMES)}
STAGES = [[0, 1], [2], [3], [4], [5], [6, 7]]
K = len(NAMES); EPOCHS, BATCH = 5, 128
G = {}   # arrays shared with workers (inherited through fork)

# ------------------------------------------------------------------ data
def load(npz):
    d = np.load(npz, allow_pickle=True)
    G.update(Xtr=d['Xtr'], ytr=d['ytr'], Xte=d['Xte'], yte=d['yte'])
    return G

# ------------------------------------------------------------------ models (identical to exp3.py)
class Net:
    def __init__(s, kind, rng, din):
        s.kind = kind
        if kind == 'nn':
            s.p = [rng.randn(din, 64).astype(np.float32) * np.sqrt(2.0 / din), np.zeros(64, np.float32),
                   rng.randn(64, K).astype(np.float32) * np.sqrt(1.0 / 64), np.zeros(K, np.float32)]
            s.m = [np.zeros_like(a) for a in s.p]; s.v = [np.zeros_like(a) for a in s.p]; s.t = 0
        else:
            s.p = [np.zeros((din, K), np.float32), np.zeros(K, np.float32)]
    def fwd(s, X):
        if s.kind == 'nn': h = np.maximum(X @ s.p[0] + s.p[1], 0); z = h @ s.p[2] + s.p[3]
        else: h = None; z = X @ s.p[0] + s.p[1]
        s.zraw = z; z = z - z.max(1, keepdims=True); e = np.exp(z); return h, e / e.sum(1, keepdims=True)
    def logits(s, X): s.fwd(X); return s.zraw.copy()
    def grads(s, X, y, w=None, kd=None, der=None):
        h, P = s.fwd(X); n = len(X); dz = P.copy(); dz[np.arange(n), y] -= 1
        if w is not None: dz *= w[:, None]
        if kd is not None:                                   # Learning without Forgetting: distil the old model's outputs on the old classes
            Pt, old, T, alpha = kd
            lq = np.log(P[:, old] + 1e-12) / T; lq -= lq.max(1, keepdims=True); q = np.exp(lq); q /= q.sum(1, keepdims=True)
            dz[:, old] += alpha * T * (q - Pt)               # gradient of alpha * T^2 * KL(teacher_T || student_T) with respect to the logits
        if der is not None:                                  # DER-style: match the stored logits of old exemplars (only the classes known when they were stored)
            Zs, Ms, a_der = der; dz += a_der * (s.zraw - Zs) * Ms
        dz /= n
        if s.kind == 'nn':
            dh = (dz @ s.p[2].T) * (h > 0); return [X.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0)]
        return [X.T @ dz + 1e-4 * s.p[0], dz.sum(0)]
    def step(s, g):
        if s.kind == 'nn':
            s.t += 1
            for i in range(len(s.p)):
                s.m[i] = 0.9 * s.m[i] + 0.1 * g[i]; s.v[i] = 0.999 * s.v[i] + 0.001 * g[i] ** 2
                mh = s.m[i] / (1 - 0.9 ** s.t); vh = s.v[i] / (1 - 0.999 ** s.t)
                s.p[i] -= 1e-3 * mh / (np.sqrt(vh) + 1e-8)
        else:
            for i in range(len(s.p)): s.p[i] -= 0.05 * g[i]
    def fisher(s, X, y):
        h, P = s.fwd(X); dz = P.copy(); dz[np.arange(len(X)), y] -= 1
        if s.kind == 'nn':
            dh = (dz @ s.p[2].T) * (h > 0)
            F = [(X ** 2).T @ (dh ** 2), (dh ** 2).sum(0), (h ** 2).T @ (dz ** 2), (dz ** 2).sum(0)]
        else:
            F = [(X ** 2).T @ (dz ** 2), (dz ** 2).sum(0)]
        return [f / len(X) for f in F]
    def predict(s, X): return s.fwd(X)[1].argmax(1)


class Net2(Net):
    """Deeper network for the revision check: din -> 128 -> 64 -> K, ReLU, Adam 1e-3 (same optimiser as the one-hidden-layer network)."""
    def __init__(s, rng, din):
        s.kind = 'nn2'
        s.p = [rng.randn(din, 128).astype(np.float32) * np.sqrt(2.0 / din), np.zeros(128, np.float32),
               rng.randn(128, 64).astype(np.float32) * np.sqrt(2.0 / 128), np.zeros(64, np.float32),
               rng.randn(64, K).astype(np.float32) * np.sqrt(1.0 / 64), np.zeros(K, np.float32)]
        s.m = [np.zeros_like(a) for a in s.p]; s.v = [np.zeros_like(a) for a in s.p]; s.t = 0
    def fwd(s, X):
        h1 = np.maximum(X @ s.p[0] + s.p[1], 0); h2 = np.maximum(h1 @ s.p[2] + s.p[3], 0); z = h2 @ s.p[4] + s.p[5]
        s.h1, s.h2 = h1, h2; s.zraw = z; z = z - z.max(1, keepdims=True); e = np.exp(z); return h2, e / e.sum(1, keepdims=True)
    def grads(s, X, y, w=None, kd=None, der=None):
        h2, P = s.fwd(X); h1 = s.h1; n = len(X); dz = P.copy(); dz[np.arange(n), y] -= 1
        if w is not None: dz *= w[:, None]
        if der is not None: Zs, Ms, a_der = der; dz += a_der * (s.zraw - Zs) * Ms
        dz /= n
        dh2 = (dz @ s.p[4].T) * (h2 > 0); dh1 = (dh2 @ s.p[2].T) * (h1 > 0)
        return [X.T @ dh1, dh1.sum(0), h1.T @ dh2, dh2.sum(0), h2.T @ dz, dz.sum(0)]
    def step(s, g):
        s.t += 1
        for i in range(len(s.p)):
            s.m[i] = 0.9 * s.m[i] + 0.1 * g[i]; s.v[i] = 0.999 * s.v[i] + 0.001 * g[i] ** 2
            mh = s.m[i] / (1 - 0.9 ** s.t); vh = s.v[i] / (1 - 0.999 ** s.t)
            s.p[i] -= 1e-3 * mh / (np.sqrt(vh) + 1e-8)

class Net3(Net):
    """Deepest network of the revision check: din -> 256 -> 128 -> 64 -> K, ReLU, Adam 1e-3."""
    W = (256, 128, 64)
    def __init__(s, rng, din):
        s.kind = 'nn3'; dims = [din] + list(s.W) + [K]; s.p = []
        for i in range(len(dims) - 1):
            sc = np.sqrt((2.0 if i < len(dims) - 2 else 1.0) / dims[i]); s.p += [rng.randn(dims[i], dims[i + 1]).astype(np.float32) * sc, np.zeros(dims[i + 1], np.float32)]
        s.m = [np.zeros_like(a) for a in s.p]; s.v = [np.zeros_like(a) for a in s.p]; s.t = 0
    def fwd(s, X):
        hs = [X]
        for i in range(0, len(s.p) - 2, 2): hs.append(np.maximum(hs[-1] @ s.p[i] + s.p[i + 1], 0))
        z = hs[-1] @ s.p[-2] + s.p[-1]; s.hs = hs; s.zraw = z; z = z - z.max(1, keepdims=True); e = np.exp(z); return hs[-1], e / e.sum(1, keepdims=True)
    def grads(s, X, y, w=None, kd=None, der=None):
        h, P = s.fwd(X); hs = s.hs; n = len(X); dz = P.copy(); dz[np.arange(n), y] -= 1
        if w is not None: dz *= w[:, None]
        if der is not None: Zs, Ms, a_der = der; dz += a_der * (s.zraw - Zs) * Ms
        dz /= n; g = [None] * len(s.p); d = dz
        for i in range(len(s.p) - 2, -1, -2):
            g[i] = hs[i // 2].T @ d; g[i + 1] = d.sum(0)
            if i > 0: d = (d @ s.p[i].T) * (hs[i // 2] > 0)
        return g
    step = Net2.step

def NetF(kind, rng, din): return Net3(rng, din) if kind == 'nn3' else Net2(rng, din) if kind == 'nn2' else Net(kind, rng, din)

def restandardize(clip=10.0):
    """Preprocessing sensitivity: re-standardise every array with the mean and standard deviation of the FIRST stage's training records only
    (what a detector deployed after stage 1 could know), instead of statistics over all stages."""
    idx = np.isin(G['ytr'], STAGES[0]); mu = G['Xtr'][idx].mean(0); sd = G['Xtr'][idx].std(0) + 1e-3
    for k in ('Xtr', 'Xva', 'Xte'): G[k] = np.clip((G[k] - mu) / sd, -clip, clip).astype(np.float32)


class ExpNet(Net):
    """Expansion baseline. nn: the 64-unit network gets u new hidden units at every later stage; lr: a new output head per stage.
    Everything learned earlier is frozen (old hidden units, old-class output weights), only the new part is trained on the new data."""
    def __init__(s, kind, rng, din, u, T):
        super().__init__(kind, rng, din); s.u = u; s.din = din; s.ext = np.random.RandomState(1000 + int(rng.get_state()[1][1]) % 10**6)   # own random stream: does not disturb the main one
        if kind == 'nn':       # room for the units added later (all zero until their stage)
            E = u * (T - 1)
            s.p = [np.concatenate([s.p[0], np.zeros((din, E), np.float32)], 1), np.concatenate([s.p[1], np.zeros(E, np.float32)]),
                   np.concatenate([s.p[2], np.zeros((E, K), np.float32)], 0), s.p[3]]
            s.m = [np.zeros_like(a) for a in s.p]; s.v = [np.zeros_like(a) for a in s.p]
        s.gm = None
    def set_stage(s, t, cl):
        z = [np.zeros_like(a, dtype=bool) for a in s.p]
        if s.kind == 'nn':
            hb = 64
            if t == 0: z[0][:, :hb] = True; z[1][:hb] = True; z[2][:hb, :] = True; z[3][:] = True
            else:
                lo, hi = hb + s.u * (t - 1), hb + s.u * t
                s.p[0][:, lo:hi] = s.ext.randn(s.din, hi - lo).astype(np.float32) * np.sqrt(2.0 / s.din)
                s.p[2][lo:hi, cl] = s.ext.randn(hi - lo, len(cl)).astype(np.float32) * np.sqrt(1.0 / 64)
                z[0][:, lo:hi] = True; z[1][lo:hi] = True; z[2][:hi, cl] = True; z[3][cl] = True
        else:
            if t == 0: z[0][:] = True; z[1][:] = True
            else: z[0][:, cl] = True; z[1][cl] = True
        s.gm = z
    def step(s, g):
        old = [a.copy() for a in s.p]; super().step(g)
        for i in range(len(s.p)): s.p[i] = np.where(s.gm[i], s.p[i], old[i])

def train(net, idx, rng, w=None, ewc=None, kd=None, ep=None, der=None, si=None):
    Xtr, ytr = G['Xtr'], G['ytr']
    for _ in range(ep or EPOCHS):
        p = idx[rng.permutation(len(idx))]
        for b in range(0, len(p), BATCH):
            bi = p[b:b + BATCH]
            if der is not None: g = net.grads(Xtr[bi], ytr[bi], None, None, (der[0][bi], der[1][bi], der[2]))
            elif kd is None: g = net.grads(Xtr[bi], ytr[bi], None if w is None else w[ytr[bi]])
            else:
                teacher, old, T, alpha = kd; lt = np.log(teacher.fwd(Xtr[bi])[1][:, old] + 1e-12) / T; lt -= lt.max(1, keepdims=True)
                Pt = np.exp(lt); Pt /= Pt.sum(1, keepdims=True)
                g = net.grads(Xtr[bi], ytr[bi], None, (Pt, old, T, alpha))
            g_task = g
            if ewc is not None and not ewc[3]:
                lam, Fs, anchor, _ = ewc
                g = [gi + lam * Fi * (pi - ai) for gi, Fi, pi, ai in zip(g, Fs, net.p, anchor)]
            if si is not None: p_before = [a.copy() for a in net.p]
            net.step(g)
            if ewc is not None and ewc[3]:                  # stable proximal EWC step
                lam, Fs, anchor, _ = ewc; eta = 0.05 if net.kind == 'lr' else 1e-3
                for i in range(len(net.p)):
                    c = eta * lam * Fs[i]; net.p[i] = ((net.p[i] + c * anchor[i]) / (1.0 + c)).astype(np.float32)
            if si is not None:                              # Synaptic Intelligence: path integral of (task gradient x parameter change)
                for i in range(len(net.p)): si[i] += -g_task[i] * (net.p[i] - p_before[i])

def evalfull(net, seen, split='te'):
    Xte, yte = (G['Xte'], G['yte']) if split == 'te' else (G['Xva'], G['yva']); m = np.isin(yte, seen); pred = net.predict(Xte[m])
    p, r, f, _ = prfs(yte[m], pred, labels=seen, average=None, zero_division=0)
    return {int(c): dict(p=float(a), r=float(b), f1=float(g)) for c, a, b, g in zip(seen, p, r, f)}

VAL_FRAC = 0.10   # share of each class's training records held out for validation (never trained on)

def split_val(X, y, seed=123):
    """Hold out VAL_FRAC of every class from the training arrays; returns train and validation parts."""
    rng = np.random.RandomState(seed); va = []
    for c in np.unique(y):
        i = np.where(y == c)[0]; va.append(rng.choice(i, max(1, int(round(VAL_FRAC * len(i)))), replace=False))
    va = np.concatenate(va); m = np.ones(len(y), bool); m[va] = False
    return X[m], y[m], X[va], y[va]

SI_XI = 0.1
def herd(net, ids, m, rng):
    """iCaRL herding: pick m exemplars whose running mean of (L2-normalised) features stays closest to the class mean. Features = last hidden layer (network) or the input (linear model). Candidate pool: at most 5000 random records of the class."""
    pool = ids if len(ids) <= 5000 else rng.choice(ids, 5000, replace=False)
    X = G['Xtr'][pool]; h = net.fwd(X)[0]; F = (X if h is None else h).astype(np.float64)
    F /= (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9); mu = F.mean(0); S = np.zeros_like(mu); chosen = []; avail = np.ones(len(pool), bool)
    for k in range(min(m, len(pool))):
        d = np.linalg.norm(mu - (S + F) / (k + 1), axis=1); d[~avail] = np.inf; j = int(d.argmin()); chosen.append(j); avail[j] = False; S += F[j]
    return pool[np.array(chosen)]

def run(kind, method, seed, m=200, lam=0.0, prox=0, alpha=1.0, T=2.0, u=16):
    Xtr, ytr = G['Xtr'], G['ytr']; din = Xtr.shape[1]; t_run0 = time.perf_counter(); t_train = 0.0
    rng = np.random.RandomState(seed); net = ExpNet(kind, rng, din, u, len(STAGES)) if method == 'expand' else NetF(kind, rng, din)
    buf = np.array([], int); seen = []; full = []; samples = 0; fisher_n = 0; Fs = None; anchor = None; retained = 0
    if method == 'der': Zs = np.zeros((len(ytr), K), np.float32); Ms = np.zeros((len(ytr), K), np.float32)
    Omega = None
    for t, cl in enumerate(STAGES):
        new = np.where(np.isin(ytr, cl))[0]; old_seen = list(seen); seen = seen + cl; w = None; ewc = None; kd = None
        if method in ('joint', 'joint_bal'):
            idx = np.where(np.isin(ytr, seen))[0]; net = NetF(kind, rng, din)
            if method == 'joint_bal':
                cnt = np.bincount(ytr[idx], minlength=K).astype(float); w = np.where(cnt > 0, cnt.sum() / (len(seen) * np.maximum(cnt, 1)), 0)
        elif method in ('replay', 'der', 'icarl'): idx = np.concatenate([new, buf])
        else: idx = new
        if method == 'ewc' and Fs is not None: ewc = (lam, Fs, anchor, prox)
        if method == 'si' and Omega is not None: ewc = (lam, Omega, anchor, prox)
        si_acc = [np.zeros_like(a) for a in net.p] if method == 'si' else None; p_start = [a.copy() for a in net.p] if method == 'si' else None
        if method == 'expand': net.set_stage(t, cl)
        if method in ('lwf', 'icarl') and t > 0:
            import copy; kd = (copy.deepcopy(net), old_seen, T, alpha)    # frozen copy of the model from the previous stage
        ep = EPOCHS
        if method == 'finetune_mc' and t > 0:      # matched compute: as many samples as replay with m per old class would process at this stage
            ep = max(EPOCHS, int(round(EPOCHS * (len(new) + sum(min(m, int((ytr == c).sum())) for c in old_seen)) / len(new))))
        tt = time.perf_counter()
        train(net, idx, rng, w, ewc, kd, ep=ep, der=(Zs, Ms, alpha) if (method == 'der' and t > 0) else None, si=si_acc); t_train += time.perf_counter() - tt; samples += len(idx) * ep
        if method in ('replay', 'der'):
            ch = [rng.choice(np.where(ytr == c)[0], min(m, (ytr == c).sum()), replace=False) for c in cl]; buf = np.concatenate([buf] + ch)
            if method == 'der': sel = np.concatenate(ch); Zs[sel] = net.logits(Xtr[sel]); Ms[sel] = 0.0; Ms[np.ix_(sel, seen)] = 1.0
        if method == 'icarl':
            for c in cl: buf = np.concatenate([buf, herd(net, np.where(ytr == c)[0], min(m, int((ytr == c).sum())), rng)])
        if method == 'si':
            Om = [np.maximum(a, 0) / ((a2 - b) ** 2 + SI_XI) for a, a2, b in zip(si_acc, net.p, p_start)]
            Omega = Om if Omega is None else [x + y for x, y in zip(Omega, Om)]; anchor = [a.copy() for a in net.p]
        if method == 'ewc':
            sub = rng.choice(new, min(2000, len(new)), replace=False); fisher_n += len(sub)
            Fn = net.fisher(Xtr[sub], ytr[sub]); Fs = Fn if Fs is None else [a + b for a, b in zip(Fs, Fn)]
            anchor = [a.copy() for a in net.p]
        full.append(evalfull(net, seen)); retained = len(idx) if method in ('joint', 'joint_bal') else len(buf)
    npar = int(sum(a.size for a in net.p))
    # revision diagnostics: final-stage confusion matrix, per-class average precision, timing, retained records
    from sklearn.metrics import average_precision_score
    Xte, yte = G['Xte'], G['yte']; msk = np.isin(yte, seen); t1 = time.perf_counter(); Pte = net.fwd(Xte[msk])[1]; t_inf = time.perf_counter() - t1
    pred = Pte.argmax(1); CM = np.zeros((K, K), np.int64); np.add.at(CM, (yte[msk], pred), 1)
    ap = [float(average_precision_score(yte[msk] == c, Pte[:, c])) if (yte[msk] == c).any() else float('nan') for c in range(K)]
    diag = dict(cm=CM.tolist(), ap=ap, time_train_s=t_train, time_total_s=time.perf_counter() - t_run0, infer_ms_per_1k=t_inf * 1e6 / max(1, int(msk.sum())),
                retained_records=int(retained), val_records=int(len(G['yva'])), din=int(din))
    return dict(full=full, samples=samples, fisher_samples=fisher_n, val_final=float(np.mean([v['f1'] for v in evalfull(net, seen, 'va').values()])), mem=dict(params=npar, model_bytes=npar * 4, buffer_records=int(len(buf)),
                buffer_bytes=int(len(buf)) * din * 4, ewc_extra_bytes=(2 * npar * 4 if method in ('ewc', 'si') else 0), kd_extra_bytes=(npar * 4 if method in ('lwf', 'icarl') else 0)), diag=diag)

LWF_ALPHAS = (1., 10., 100., 1000.)
LWF_CONFIGS = [('lwf', dict(alpha=a)) for a in LWF_ALPHAS]   # distillation strength chosen on validation data, like the EWC strength
EXP_UNITS = (16, 64)
EXP_CONFIGS = [('expand', dict(u=u)) for u in EXP_UNITS]   # hidden units added per stage (network), chosen on validation data; the linear model adds one head per stage whatever u is
CONFIGS = [('finetune', {}), ('replay', dict(m=50)), ('replay', dict(m=200)), ('replay', dict(m=1000)), ('joint', {}), ('joint_bal', {})] + \
          [('ewc', dict(lam=l)) for l in (10., 100., 1e3, 1e4, 1e5)] + [('ewc', dict(lam=l, prox=1)) for l in (10., 100., 1e3, 1e4, 1e5)]
DER_ALPHAS = (0.1, 0.5, 2.0)
DER_CONFIGS = [('der', dict(m=200, alpha=a)) for a in DER_ALPHAS]   # strength of the logit-matching term, chosen on validation data
MC_CONFIG = [('finetune_mc', dict(m=200))]
SI_CS = (0.1, 1., 10., 100., 1000.)
SI_CONFIGS = {'nn': [('si', dict(lam=c)) for c in SI_CS], 'lr': [('si', dict(lam=c, prox=1)) for c in SI_CS]}     # network: explicit penalty; linear model: proximal step, as for EWC
ICARL_CONFIGS = [('icarl', dict(m=200, alpha=a)) for a in (1., 10., 100.)]                                          # distillation strength chosen on validation data
def _init_worker():
    try:                                  # one BLAS thread per process: several processes x several threads can slow everything down enormously
        from threadpoolctl import threadpool_limits; threadpool_limits(1)
    except Exception: pass

def _job(a):
    fn, j, path = a; res = fn(j)
    import pickle; pickle.dump(res, open(path, 'wb')); return res

def pool_run(jobs, fn, tag, procs, ckpt_dir='ckpt'):
    """Run jobs in parallel with progress and checkpoints: a finished job is saved to ckpt/, so a restarted session skips it."""
    import pickle
    os.makedirs(ckpt_dir, exist_ok=True); done, todo = [], []
    for j in jobs:
        path = os.path.join(ckpt_dir, f'{tag}_' + '_'.join(map(str, j)) + '.pkl')
        if os.path.exists(path):
            try: done.append(pickle.load(open(path, 'rb'))); continue
            except Exception: pass
        todo.append((fn, j, path))
    print(f'{tag}: {len(done)} jobs loaded from checkpoints, {len(todo)} to run on {procs} processes', flush=True)
    t0 = time.time()
    if todo:
        with mp.get_context('fork').Pool(procs, initializer=_init_worker) as pool:
            for k, res in enumerate(pool.imap_unordered(_job, todo), 1):
                done.append(res); el = time.time() - t0
                print(f'  [{k}/{len(todo)}] {el/60:.1f} min elapsed, about {el/k*(len(todo)-k)/60:.1f} min left', flush=True)
    return done

def key(meth, kw): return meth + ''.join(f'_{k}{v:g}' for k, v in kw.items())

def task(args):
    kind, seed = args; t0 = time.time()
    out = {key(m_, kw): run(kind, m_, seed, **kw) for m_, kw in CONFIGS}
    print(f'done {kind} seed {seed} in {time.time()-t0:.0f}s', flush=True)
    return kind, seed, out

def run_all(npz, seeds, procs=4, out_json='cl_results.json'):
    load(npz)
    jobs = [(k, s) for s in range(seeds) for k in ('nn', 'lr')]
    with mp.get_context('fork').Pool(procs) as pool: res = pool.map(task, jobs, chunksize=1)
    out = {'nn': {}, 'lr': {}}
    for kind, seed, o in sorted(res, key=lambda r: (r[0], r[1])):
        for k, v in o.items(): out[kind].setdefault(k, []).append(v)
    json.dump(out, open(out_json, 'w')); return out

# ------------------------------------------------------------------ analysis
def macro(r, t=-1): return float(np.mean([v['f1'] for v in r['full'][t].values()]))
def FB(r):
    T = len(STAGES); R = np.full((T, T), np.nan)
    for t in range(T):
        for i in range(t + 1): R[t, i] = np.mean([r['full'][t][c]['f1'] for c in STAGES[i]])
    return (np.mean([np.nanmax(R[i:T-1, i]) - R[T-1, i] for i in range(T-1)]), np.mean([R[T-1, i] - R[i, i] for i in range(T-1)]))

def analyze(out):
    from scipy import stats
    for kind in ('nn', 'lr'):
        o = {k: [{**r, 'full': [{int(c): v for c, v in st.items()} for st in r['full']]} for r in v] for k, v in out[kind].items()}
        form = (lambda k: k.startswith('ewc') and 'prox1' not in k) if kind == 'nn' else (lambda k: k.startswith('ewc') and 'prox1' in k)
        ewc_keys = [k for k in o if form(k)]
        fin = lambda k: np.array([macro(r) for r in o[k]])
        vfin = lambda k: np.array([r['val_final'] for r in o[k]])
        best = max(ewc_keys, key=lambda k: vfin(k).mean())          # EWC strength chosen on VALIDATION data
        best_test = max(ewc_keys, key=lambda k: fin(k).mean())      # for comparison only: what choosing on the test set would give
        print(f'\n===== {kind.upper()}   (EWC form: {"explicit" if kind=="nn" else "proximal"}; strength chosen on validation data)')
        print('EWC grid, validation macro-F1:', {k: round(float(vfin(k).mean()), 3) for k in ewc_keys})
        print('EWC grid, test macro-F1      :', {k: round(float(fin(k).mean()), 3) for k in ewc_keys})
        print(f'chosen on validation: {best} | the test-best strength would be {best_test} (test {fin(best_test).mean():.3f} against {fin(best).mean():.3f})')
        rows = [('Fine-tune', 'finetune'), ('EWC (best λ: ' + best + ')', best), ('Replay m=50', 'replay_m50'), ('Replay m=200', 'replay_m200'),
                ('Replay m=1000', 'replay_m1000'), ('Full retraining', 'joint'), ('Retraining, class-balanced', 'joint_bal')]
        for name, k in rows:
            f = fin(k); fb = np.array([FB(r) for r in o[k]]); mem = o[k][0]['mem']; sm = np.mean([r['samples'] for r in o[k]]) / 1e6
            print(f'{name:40s} F1 {f.mean():.3f}±{f.std():.3f}  F {fb[:,0].mean():.3f}  BWT {fb[:,1].mean():.3f}  samples {sm:.2f}M  buf {mem["buffer_records"]} rec ({mem["buffer_bytes"]/1e6:.2f} MB) params {mem["params"]} ewc_extra {mem["ewc_extra_bytes"]/1e3:.0f} KB  fisher_samples {np.mean([r.get("fisher_samples",0) for r in o[k]]):.0f}')
        print('-- paired tests, same seeds: mean diff [95% CI], t p, Wilcoxon p')
        for a, b in [('replay_m200', 'finetune'), ('replay_m200', best), ('replay_m200', 'joint'), ('replay_m1000', 'joint'), ('replay_m200', 'replay_m50'), ('replay_m200', 'joint_bal')]:
            d = fin(a) - fin(b); n = len(d)
            if n < 2: continue
            h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
            try: wp = stats.wilcoxon(fin(a), fin(b)).pvalue
            except ValueError: wp = float('nan')
            print(f'  {a} − {b}: {d.mean():+.3f} [{d.mean()-h:+.3f},{d.mean()+h:+.3f}]  t p={stats.ttest_rel(fin(a), fin(b)).pvalue:.4f}  W p={wp:.4f}')
        print('-- per-class final P/R/F1 (mean over seeds)')
        for name, k in [('Fine-tune', 'finetune'), ('EWC', best), ('Replay m=200', 'replay_m200'), ('Full retraining', 'joint'), ('Retraining, class-balanced', 'joint_bal')]:
            s = f'  {name:26s}'
            for c in range(K):
                g = lambda q: np.mean([r['full'][-1][c][q] for r in o[k]])
                s += f' | {NAMES[c]} {g("p"):.2f}/{g("r"):.2f}/{g("f1"):.2f}'
            print(s)


def analyze_extra(main, lw, label, extra):
    """LwF next to the other strategies. main = results of run_dataset, lw = results of run_lwf (same seeds)."""
    from scipy import stats
    fix = lambda L: [{**r, 'full': [{int(c): v for c, v in st.items()} for st in r['full']]} for r in L]
    for kind in ('nn', 'lr'):
        o = {k: fix(v) for k, v in main[kind].items()}; l = {k: fix(v) for k, v in lw[kind].items()}
        fin = lambda L: np.array([macro(r) for r in L]); vfin = lambda L: np.array([r['val_final'] for r in L])
        form = (lambda k: k.startswith('ewc') and 'prox1' not in k) if kind == 'nn' else (lambda k: k.startswith('ewc') and 'prox1' in k)
        ewc_best = max([k for k in o if form(k)], key=lambda k: vfin(o[k]).mean())
        best = max(l, key=lambda k: vfin(l[k]).mean()); best_test = max(l, key=lambda k: fin(l[k]).mean())
        print(f'\n===== {kind.upper()}  {label} (setting chosen on validation data)')
        print(label, 'grid, validation macro-F1:', {k: round(float(vfin(v).mean()), 3) for k, v in l.items()})
        print(label, 'grid, test macro-F1      :', {k: round(float(fin(v).mean()), 3) for k, v in l.items()})
        print(f'chosen on validation: {best} | the test-best strength would be {best_test} (test {fin(l[best_test]).mean():.3f} against {fin(l[best]).mean():.3f})')
        R = l[best]; f = fin(R); fb = np.array([FB(r) for r in R]); mem = R[0]['mem']
        print(f'{label} ({best})  F1 {f.mean():.3f}±{f.std():.3f}  F {fb[:,0].mean():.3f}  BWT {fb[:,1].mean():.3f}  samples {np.mean([r["samples"] for r in R])/1e6:.2f}M  buf {mem["buffer_records"]} rec  params {mem["params"]}  {extra(mem)}')
        print('-- the other strategies, same seeds (for reference)')
        for name, k in [('Fine-tune', 'finetune'), ('EWC (' + ewc_best + ')', ewc_best), ('Replay m=200', 'replay_m200'), ('Full retraining', 'joint')]:
            ff = fin(o[k]); fbb = np.array([FB(r) for r in o[k]])
            print(f'   {name:34s} F1 {ff.mean():.3f}±{ff.std():.3f}  F {fbb[:,0].mean():.3f}  BWT {fbb[:,1].mean():.3f}')
        print('-- paired tests, same seeds: mean diff [95% CI], t p, Wilcoxon p')
        for name, k in [('finetune', 'finetune'), (ewc_best, ewc_best), ('replay_m200', 'replay_m200'), ('joint', 'joint')]:
            d = f - fin(o[k]); n = len(d); h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
            try: wp = stats.wilcoxon(f, fin(o[k])).pvalue
            except ValueError: wp = float('nan')
            print(f'  {label} − {name}: {d.mean():+.3f} [{d.mean()-h:+.3f},{d.mean()+h:+.3f}]  t p={stats.ttest_rel(f, fin(o[k])).pvalue:.4f}  W p={wp:.4f}')
        print('-- per-class final P/R/F1 (mean over seeds)')
        s = f'  {label:26s}'
        for c in range(K):
            g = lambda q: np.mean([r['full'][-1][c][q] for r in R]); s += f' | {NAMES[c]} {g("p"):.2f}/{g("r"):.2f}/{g("f1"):.2f}'
        print(s)


def analyze_lwf(main, lw): return analyze_extra(main, lw, 'LwF', lambda mem: f'teacher copy {mem["kd_extra_bytes"]/1e3:.0f} KB')
def analyze_exp(main, ex): return analyze_extra(main, ex, 'Expand', lambda mem: 'dense parameter count (network: units added per stage; linear model: one head per stage, allocated from the start)')
