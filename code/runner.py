"""Loaders and driver for the two datasets. Both use cl_engine (same models, strategies, metrics).
  NSL-KDD   : official train/test files, 5 categories, 4 stages, fixed split (seeds change init, batch order, exemplars).
  CICIoT2023: one CSV per class (first 5,000 rows of each class file), 34 classes, 5 stages, cleaned, per-seed stratified 70/30 split."""
import os, sys, json, time, multiprocessing as mp
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
import cl_engine as cg

# ---------------------------------------------------------------- NSL-KDD
def setup_nsl(d):
    cols = [f'f{i}' for i in range(41)] + ['label', 'diff']
    tr = pd.read_csv(os.path.join(d, 'KDDTrain+.txt'), header=None, names=cols)
    te = pd.read_csv(os.path.join(d, 'KDDTest+.txt'), header=None, names=cols)
    dos = 'back land neptune pod smurf teardrop apache2 mailbomb processtable udpstorm worm'.split()
    probe = 'ipsweep nmap portsweep satan mscan saint'.split()
    r2l = 'ftp_write guess_passwd imap multihop phf spy warezclient warezmaster sendmail named snmpgetattack snmpguess xlock xsnoop httptunnel'.split()
    u2r = 'buffer_overflow loadmodule perl rootkit ps sqlattack xterm'.split()
    cat = {'normal': 0}
    for names, c in ((dos, 1), (probe, 2), (r2l, 3), (u2r, 4)): cat.update({a: c for a in names})
    for x in (tr, te): x['y'] = x['label'].map(cat)
    tr, te = tr.dropna(subset=['y']), te.dropna(subset=['y'])
    Xall = pd.get_dummies(pd.concat([tr, te])[[f'f{i}' for i in range(41)]], columns=['f1', 'f2', 'f3']).astype(float)
    Xtr, Xte = Xall.iloc[:len(tr)].values, Xall.iloc[len(tr):].values
    sc = StandardScaler().fit(Xtr)
    Xa, ya, Xv, yv = cg.split_val(sc.transform(Xtr).astype(np.float32), tr['y'].values.astype(int))
    cg.G.update(Xtr=Xa, ytr=ya, Xva=Xv, yva=yv, Xte=sc.transform(Xte).astype(np.float32), yte=te['y'].values.astype(int))
    cg.NAMES = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']; cg.K = 5; cg.STAGES = [[0, 1], [2], [3], [4]]
    print('NSL-KDD train', np.bincount(cg.G['ytr']).tolist(), 'validation', np.bincount(cg.G['yva']).tolist(), 'test', np.bincount(cg.G['yte']).tolist(), 'features', Xtr.shape[1])

# ---------------------------------------------------------------- CICIoT2023
STAGE_NAMES = [
 ['Benign_Final','DDoS-ICMP_Flood','DDoS-UDP_Flood','DDoS-SYN_Flood','DDoS-TCP_Flood'],
 ['DDoS-ACK_Fragmentation','DDoS-HTTP_Flood','DDoS-ICMP_Fragmentation','DDoS-PSHACK_FLOOD','DDoS-RSTFINFLOOD','DDoS-SlowLoris','DDoS-SynonymousIP_Flood','DDoS-UDP_Fragmentation'],
 ['DoS-HTTP_Flood','DoS-SYN_Flood','DoS-TCP_Flood','DoS-UDP_Flood','Mirai-greeth_flood','Mirai-greip_flood','Mirai-udpplain'],
 ['Recon-HostDiscovery','Recon-OSScan','Recon-PingSweep','Recon-PortScan','VulnerabilityScan','MITM-ArpSpoofing','DNS_Spoofing'],
 ['BrowserHijacking','CommandInjection','DictionaryBruteForce','SqlInjection','Uploading_Attack','XSS','Backdoor_Malware']]
DX = DY = None
CIC_SAMPLING = 'head'   # 'head' = first N rows of each class file (as in the paper); 'random' = random N rows (reviewer's point)
CIC_MAX_ROWS = 5000     # rows per class file; has no effect on files that are already smaller

def setup_ciciot(d):
    global DX, DY
    names = [n for s in STAGE_NAMES for n in s]
    cg.NAMES = names; cg.K = len(names); cg.STAGES = [[names.index(n) for n in s] for s in STAGE_NAMES]
    X, y = [], []
    for c, n in enumerate(names):
        df = pd.read_csv(os.path.join(d, n + '.csv'))
        if len(df) > CIC_MAX_ROWS: df = df.sample(CIC_MAX_ROWS, random_state=0) if CIC_SAMPLING == 'random' else df.head(CIC_MAX_ROWS)
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        X.append(df.values.astype(np.float32)); y.append(np.full(len(df), c))
    X = np.concatenate(X); y = np.concatenate(y); n0 = len(X)
    h = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).values
    nlab = pd.Series(y).groupby(h).transform('nunique').values
    conflict = nlab > 1; dup = pd.Series(h).duplicated().values & ~conflict; keep = ~conflict & ~dup
    print(f'CICIoT2023 rows {n0} | ambiguous removed {int(conflict.sum())} | exact duplicates removed {int(dup.sum())} | kept {int(keep.sum())}')
    DX, DY = X[keep], y[keep]; print('class counts', np.bincount(DY).tolist())

def split_ciciot(seed, test=0.3):
    rng = np.random.RandomState(1000 + seed); tr, te = [], []
    for c in range(cg.K):
        i = np.where(DY == c)[0]; p = rng.permutation(len(i)); nte = int(round(test * len(i)))
        te.append(i[p[:nte]]); tr.append(i[p[nte:]])
    tr, te = np.concatenate(tr), np.concatenate(te)
    mu = DX[tr].mean(0); sd = DX[tr].std(0) + 1e-6
    f = lambda A: np.clip((A - mu) / sd, -10, 10).astype(np.float32)
    Xa, ya, Xv, yv = cg.split_val(f(DX[tr]), DY[tr], seed=2000 + seed)
    cg.G.update(Xtr=Xa, ytr=ya, Xva=Xv, yva=yv, Xte=f(DX[te]), yte=DY[te])

# ---------------------------------------------------------------- Edge-IIoTset (2022), 15 classes, 5 stages of 3 classes, per-seed stratified 70/30 split (same as CICIoT2023)
EDGE_STAGES = [['Normal', 'DDoS_UDP', 'DDoS_ICMP'], ['DDoS_TCP', 'DDoS_HTTP', 'Port_Scanning'], ['Vulnerability_scanner', 'Fingerprinting', 'MITM'],
               ['SQL_injection', 'XSS', 'Uploading'], ['Password', 'Backdoor', 'Ransomware']]
EDGE_DROP = ('frame.time', 'ip.src_host', 'ip.dst_host', 'arp.src.proto_ipv4', 'arp.dst.proto_ipv4', 'http.file_data', 'http.request.uri.query', 'http.request.full_uri',
             'http.referer', 'tcp.payload', 'dns.qry.name', 'mqtt.msg', 'tcp.srcport', 'attack_label', 'attack_type', '_cls')   # identifiers, free text, ephemeral source port, labels
def _num(s):
    def one(v):
        v = str(v).strip()
        if v == '': return np.nan
        try: return float(v)
        except ValueError:
            try: return float(int(v, 16)) if v.lower().startswith('0x') else np.nan
            except ValueError: return np.nan
    return s.map(one)

def edge_features(df):
    """Numeric columns kept (hex flags converted); text columns with at most 12 distinct values one-hot encoded; identifiers, free text and constant columns dropped."""
    cols = [c for c in df.columns if c.strip().lower() not in EDGE_DROP]; parts = []; info = {'numeric': 0, 'onehot': 0, 'dropped_text': 0, 'constant': 0}
    for c in cols:
        raw = df[c]; v = _num(raw); nz = raw.astype(str).str.strip() != ''
        if nz.sum() == 0: info['constant'] += 1; continue
        if v[nz].notna().mean() >= 0.95:
            v = v.fillna(0.0)
            if v.nunique() <= 1: info['constant'] += 1; continue
            parts.append(v.rename(c).astype(np.float64)); info['numeric'] += 1
        elif raw.nunique() <= 12:
            d = pd.get_dummies(raw.astype(str), prefix=c).astype(np.float64)
            d = d.loc[:, d.nunique() > 1]
            if d.shape[1]: parts.append(d); info['onehot'] += d.shape[1]
            else: info['constant'] += 1
        else: info['dropped_text'] += 1
    X = pd.concat(parts, axis=1); print('Edge-IIoTset features:', X.shape[1], info); return X

def setup_edge(d):
    global DX, DY
    cg.NAMES = [n for s in EDGE_STAGES for n in s]; cg.K = len(cg.NAMES); cg.STAGES = [[cg.NAMES.index(n) for n in s] for s in EDGE_STAGES]
    df = pd.read_csv(os.path.join(d, 'edge_sample.csv'), dtype=str, keep_default_na=False, low_memory=False)
    y = df['_cls'].map({n: i for i, n in enumerate(cg.NAMES)}).values.astype(int); X = edge_features(df).values.astype(np.float64)
    X = np.sign(X) * np.log1p(np.abs(X))        # signed log: some columns (raw counters, sequence numbers) reach 1e9
    X = X.astype(np.float32); n0 = len(X)
    h = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).values
    nlab = pd.Series(y).groupby(h).transform('nunique').values
    conflict = nlab > 1; dup = pd.Series(h).duplicated().values & ~conflict; keep = ~conflict & ~dup
    print(f'Edge-IIoTset rows {n0} | ambiguous removed {int(conflict.sum())} | exact duplicates removed {int(dup.sum())} | kept {int(keep.sum())}')
    DX, DY = X[keep], y[keep]; print('class counts', np.bincount(DY).tolist())

# ---------------------------------------------------------------- driver
CFG = {'nn': [c for c in cg.CONFIGS if not (c[0] == 'ewc' and c[1].get('prox'))],       # explicit EWC for the network
       'lr': [c for c in cg.CONFIGS if not (c[0] == 'ewc' and not c[1].get('prox'))]}   # proximal EWC for logistic regression
DATASET = None
def _task(a):
    kind, seed = a; t0 = time.time()
    if DATASET in ('ciciot', 'edge'): split_ciciot(seed)
    out = {cg.key(m, kw): cg.run(kind, m, seed, **kw) for m, kw in CFG[kind]}
    return kind, seed, out

def run_dataset(name, data_dir, seeds=10, procs=2, out_json=None):
    global DATASET
    DATASET = name
    SETUP[name](data_dir)
    jobs = [(k, s) for s in range(seeds) for k in ('nn', 'lr')]
    res = cg.pool_run(jobs, _task, f'main_{name}', procs)
    out = {'nn': {}, 'lr': {}}
    for kind, seed, o in sorted(res, key=lambda r: (r[0], r[1])):
        for k, v in o.items(): out[kind].setdefault(k, []).append(v)
    out_json = out_json or f'results_{name}_{seeds}seeds.json'
    json.dump(out, open(out_json, 'w')); print('saved', out_json); return out

# ---------------------------------------------------------------- LwF baseline (separate jobs, so earlier checkpoints stay valid)
def _task_lwf(a):
    kind, seed = a
    if DATASET in ('ciciot', 'edge'): split_ciciot(seed)
    out = {cg.key(m, kw): cg.run(kind, m, seed, **kw) for m, kw in cg.LWF_CONFIGS}
    return kind, seed, out

def run_lwf(name, data_dir, seeds=10, procs=2, out_json=None):
    """LwF (distillation, no stored data) on one dataset: same models, stages, seeds and splits as run_dataset."""
    global DATASET
    DATASET = name
    SETUP[name](data_dir)
    jobs = [(k, s) for s in range(seeds) for k in ('nn', 'lr')]
    res = cg.pool_run(jobs, _task_lwf, f'lwf_{name}', procs)
    out = {'nn': {}, 'lr': {}}
    for kind, seed, o in sorted(res, key=lambda r: (r[0], r[1])):
        for k, v in o.items(): out[kind].setdefault(k, []).append(v)
    out_json = out_json or f'results_lwf_{name}.json'
    json.dump(out, open(out_json, 'w')); print('saved', out_json); return out

def _task_exp(a):
    kind, seed = a
    if DATASET in ('ciciot', 'edge'): split_ciciot(seed)
    out = {cg.key(m, kw): cg.run(kind, m, seed, **kw) for m, kw in cg.EXP_CONFIGS}
    return kind, seed, out

def run_expand(name, data_dir, seeds=10, procs=2, out_json=None):
    """Expansion baseline (new hidden units or a new head per stage, old weights frozen), same models, stages, seeds and splits as run_dataset."""
    global DATASET
    DATASET = name
    SETUP[name](data_dir)
    jobs = [(k, s) for s in range(seeds) for k in ('nn', 'lr')]
    res = cg.pool_run(jobs, _task_exp, f'exp_{name}', procs)
    out = {'nn': {}, 'lr': {}}
    for kind, seed, o in sorted(res, key=lambda r: (r[0], r[1])):
        for k, v in o.items(): out[kind].setdefault(k, []).append(v)
    out_json = out_json or f'results_expand_{name}.json'
    json.dump(out, open(out_json, 'w')); print('saved', out_json); return out


# ---------------------------------------------------------------- Synaptic Intelligence and iCaRL-style baselines (separate jobs, so earlier checkpoints stay valid)
def _task_si(a):
    kind, seed = a
    if DATASET in ('ciciot', 'edge'): split_ciciot(seed)
    return kind, seed, {cg.key(m, kw): cg.run(kind, m, seed, **kw) for m, kw in cg.SI_CONFIGS[kind]}

def _task_icarl(a):
    kind, seed = a
    if DATASET in ('ciciot', 'edge'): split_ciciot(seed)
    return kind, seed, {cg.key(m, kw): cg.run(kind, m, seed, **kw) for m, kw in cg.ICARL_CONFIGS}

def run_new(name, data_dir, which, seeds=10, procs=2, out_json=None):
    """which = 'si' or 'icarl': same models, stages, seeds and splits as run_dataset."""
    global DATASET
    DATASET = name
    SETUP[name](data_dir)
    jobs = [(k, s) for s in range(seeds) for k in ('nn', 'lr')]
    res = cg.pool_run(jobs, _task_si if which == 'si' else _task_icarl, f'{which}_{name}', procs)
    out = {'nn': {}, 'lr': {}}
    for kind, seed, o in sorted(res, key=lambda r: (r[0], r[1])):
        for k, v in o.items(): out[kind].setdefault(k, []).append(v)
    out_json = out_json or f'results_{which}_{name}.json'
    json.dump(out, open(out_json, 'w')); print('saved', out_json); return out

SETUP = {'nsl': setup_nsl, 'ciciot': setup_ciciot, 'edge': setup_edge}

def check_reproduction(name, main, kind='nn', seed=0):
    """Re-run replay (m=200) for one seed and compare with the saved main results: the LwF numbers are only comparable if these agree."""
    global DATASET
    DATASET = name
    if name in ('ciciot', 'edge'): split_ciciot(seed)
    r = cg.run(kind, 'replay', seed, m=200)
    old = main[kind]['replay_m200'][seed]
    a = cg.macro(r); b = float(np.mean([v['f1'] for v in old['full'][-1].values()]))
    print(f'{name} {kind} replay m=200 seed {seed}: macro-F1 now {a:.4f}, saved {b:.4f}, same data and code: {abs(a-b) < 5e-4}')
    return abs(a - b) < 5e-4

def set_globals(name):
    """Point the engine at one dataset's class names/stages (needed before analysis when both datasets were run)."""
    if name == 'nsl':
        cg.NAMES = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']; cg.K = 5; cg.STAGES = [[0, 1], [2], [3], [4]]
    elif name == 'edge':
        cg.NAMES = [n for s in EDGE_STAGES for n in s]; cg.K = len(cg.NAMES); cg.STAGES = [[cg.NAMES.index(n) for n in s] for s in EDGE_STAGES]
    else:
        names = [n for s in STAGE_NAMES for n in s]
        cg.NAMES = names; cg.K = len(names); cg.STAGES = [[names.index(n) for n in s] for s in STAGE_NAMES]
