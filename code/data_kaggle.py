"""Finds the data in /kaggle/input and prepares NSL_KDD/ and CICIOT/ (34 class CSVs, at most 5,000 RANDOM rows per class).
CICIoT2023 is accepted in three layouts: one folder per class (parts inside), one CSV per class, or merged CSVs with a Label column."""
import os, re, glob, shutil, numpy as np, pandas as pd
NAMES = ['Benign_Final','DDoS-ICMP_Flood','DDoS-UDP_Flood','DDoS-SYN_Flood','DDoS-TCP_Flood','DDoS-ACK_Fragmentation','DDoS-HTTP_Flood',
 'DDoS-ICMP_Fragmentation','DDoS-PSHACK_FLOOD','DDoS-RSTFINFLOOD','DDoS-SlowLoris','DDoS-SynonymousIP_Flood','DDoS-UDP_Fragmentation',
 'DoS-HTTP_Flood','DoS-SYN_Flood','DoS-TCP_Flood','DoS-UDP_Flood','Mirai-greeth_flood','Mirai-greip_flood','Mirai-udpplain',
 'Recon-HostDiscovery','Recon-OSScan','Recon-PingSweep','Recon-PortScan','VulnerabilityScan','MITM-ArpSpoofing','DNS_Spoofing',
 'BrowserHijacking','CommandInjection','DictionaryBruteForce','SqlInjection','Uploading_Attack','XSS','Backdoor_Malware']
norm = lambda s: re.sub(r'[^a-z0-9]', '', str(s).lower())
LOOK = {norm(n): n for n in NAMES}; LOOK.update({norm(a): 'Benign_Final' for a in ('Benign', 'BenignTraffic', 'Normal')})

def _walk(root):
    for d, ds, fs in os.walk(root, followlinks=True):
        for f in fs: yield os.path.join(d, f)

def find_nsl(root):
    allf = list(_walk(root)); out = {}
    for key, bad in (('kddtrain', ('20', 'arff')), ('kddtest', ('21', 'arff'))):
        c = [f for f in allf if key in os.path.basename(f).lower() and not any(b in os.path.basename(f).lower() for b in bad)
             and f.lower().endswith(('.txt', '.csv'))]
        c.sort(key=lambda f: ('+' not in os.path.basename(f), len(f)))
        out[key] = c[0] if c else None
    return out

def prepare_nsl(root, dest='NSL_KDD'):
    os.makedirs(dest, exist_ok=True); f = find_nsl(root)
    assert f['kddtrain'] and f['kddtest'], f'KDDTrain+/KDDTest+ not found under {root}. Add an NSL-KDD dataset to the notebook (Add Data).'
    shutil.copy(f['kddtrain'], f'{dest}/KDDTrain+.txt'); shutil.copy(f['kddtest'], f'{dest}/KDDTest+.txt')
    print('NSL-KDD:', f['kddtrain'], '|', f['kddtest'])

def _sample(chunks_iter, n, rng):
    keep = None; seen = 0
    for ch in chunks_iter:
        ch = ch.copy(); ch['_k'] = rng.rand(len(ch)); seen += len(ch)
        keep = ch if keep is None else pd.concat([keep, ch]); keep = keep.nsmallest(n, '_k')
    return keep, seen

def prepare_cic(root, dest='CICIOT', per_class=5000, seed=0, sampling='random'):
    os.makedirs(dest, exist_ok=True)
    if len(glob.glob(dest + '/*.csv')) >= 34: print('CICIoT2023: using the existing', dest); return
    rng = np.random.RandomState(seed); allf = [f for f in _walk(root) if not f.lower().endswith(('.pdf', '.txt', '.md', '.json', '.zip'))]
    groups = {}                                                         # class -> files (parent folder name or file name = class)
    for f in allf:
        for cand in (norm(os.path.splitext(os.path.basename(f))[0]), norm(os.path.basename(os.path.dirname(f)))):
            if cand in LOOK: groups.setdefault(LOOK[cand], []).append(f); break
    print(f'CICIoT2023: found {len(groups)} of 34 classes as folders/files; sampling {per_class} {sampling} rows per class')
    def chunks(files, label=None):
        for f in files:
            it = pd.read_csv(f, chunksize=200_000)
            for ch in it: yield ch
    def head_iter(files, n):
        got = 0
        for ch in chunks(files):
            yield ch.iloc[:n - got]; got += min(len(ch), n - got)
            if got >= n: return
    if len(groups) == 34:
        for n_, files in groups.items():
            files = sorted(files)
            if sampling == 'random': df, seen = _sample(chunks(files), per_class, rng); df = df.drop(columns=['_k'])
            else: df = pd.concat(list(head_iter(files, per_class))); seen = len(df)
            df.to_csv(f'{dest}/{n_}.csv', index=False); print(f'  {n_:28s} rows seen {seen:>9d}  kept {len(df)}', flush=True)
    else:                                                               # merged files with a label column
        keep = {}; seen = {}
        for f in sorted(allf):
            if not f.lower().endswith('.csv'): continue
            for ch in pd.read_csv(f, chunksize=200_000):
                lab = next((c for c in ch.columns if c.strip().lower() in ('label', 'class', 'attack')), None)
                if lab is None: break
                ch['_cls'] = ch[lab].map(lambda v: LOOK.get(norm(v)))
                for cls, g in ch[ch['_cls'].notna()].groupby('_cls'):
                    g = g.drop(columns=['_cls', lab]).copy(); g['_k'] = rng.rand(len(g)); seen[cls] = seen.get(cls, 0) + len(g)
                    keep[cls] = g if cls not in keep else pd.concat([keep[cls], g]); keep[cls] = keep[cls].nsmallest(per_class, '_k')
            print('  read', os.path.basename(f), flush=True)
        for cls, df in keep.items(): df.drop(columns=['_k']).to_csv(f'{dest}/{cls}.csv', index=False)
        for n_ in NAMES: print(f'  {n_:28s} rows seen {seen.get(n_, 0):>9d}  kept {len(keep[n_]) if n_ in keep else 0}')
    miss = [n_ for n_ in NAMES if not os.path.exists(f'{dest}/{n_}.csv')]
    assert not miss, f'classes missing in the CICIoT2023 data: {miss}'
    print('CICIoT2023 ready:', len(glob.glob(dest + "/*.csv")), 'class files')

# ---------------------------------------------------------------- Edge-IIoTset (2022): 15 classes, one labelled CSV (Attack_type)
EDGE_NAMES = ['Normal', 'DDoS_UDP', 'DDoS_ICMP', 'DDoS_TCP', 'DDoS_HTTP', 'Port_Scanning', 'Vulnerability_scanner', 'Fingerprinting', 'MITM',
              'SQL_injection', 'XSS', 'Uploading', 'Password', 'Backdoor', 'Ransomware']
EDGE_LOOK = {norm(n): n for n in EDGE_NAMES}

def find_edge(root):
    csvs = [f for f in _walk(root) if f.lower().endswith('.csv')]
    pref = [f for f in csvs if 'edgeiiot' in norm(os.path.basename(f)) and os.path.basename(f).lower().startswith('ml-')]      # ML-EdgeIIoT-dataset.csv (about 157,000 rows)
    pref += [f for f in csvs if 'edgeiiot' in norm(os.path.basename(f)) and f not in pref]                                     # DNN-EdgeIIoT-dataset.csv (about 2 million rows) or any other
    for f in pref + [f for f in csvs if f not in pref]:
        try: hdr = pd.read_csv(f, nrows=0).columns
        except Exception: continue
        if any(norm(c) == 'attacktype' for c in hdr): return f
    return None

def prepare_edge(root, dest='EDGE', per_class=5000, seed=0):
    os.makedirs(dest, exist_ok=True)
    if os.path.exists(f'{dest}/edge_sample.csv'): print('Edge-IIoTset: using the existing', dest); return
    f = find_edge(root); assert f, f'No Edge-IIoTset CSV with an Attack_type column found under {root}. Add the Edge-IIoTset dataset (Add Data).'
    print('Edge-IIoTset file:', f); rng = np.random.RandomState(seed); keep = {}; seen = {}; unknown = {}
    for ch in pd.read_csv(f, chunksize=200_000, dtype=str, keep_default_na=False, low_memory=False):
        lab = next(c for c in ch.columns if norm(c) == 'attacktype')
        ch['_cls'] = ch[lab].map(lambda v: EDGE_LOOK.get(norm(v)))
        for v in ch.loc[ch['_cls'].isna(), lab].unique(): unknown[v] = unknown.get(v, 0) + 1
        for cls, g in ch[ch['_cls'].notna()].groupby('_cls'):
            g = g.drop(columns=['_cls']).copy(); g['_k'] = rng.rand(len(g)); seen[cls] = seen.get(cls, 0) + len(g)
            keep[cls] = g if cls not in keep else pd.concat([keep[cls], g]); keep[cls] = keep[cls].nsmallest(per_class, '_k')
    if unknown: print('  labels ignored (not one of the 15 classes):', list(unknown))
    miss = [n for n in EDGE_NAMES if n not in keep]; assert not miss, f'classes missing in the Edge-IIoTset file: {miss}'
    out = pd.concat([keep[n].assign(_cls=n) for n in EDGE_NAMES]).drop(columns=['_k'])
    out.to_csv(f'{dest}/edge_sample.csv', index=False)
    for n in EDGE_NAMES: print(f'  {n:24s} rows seen {seen[n]:>9d}  kept {len(keep[n])}')
    print('Edge-IIoTset ready:', len(out), 'rows,', out.shape[1] - 1, 'raw columns')
