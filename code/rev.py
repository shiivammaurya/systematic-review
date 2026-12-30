"""Revision experiments (Part E). Same data, models, stages, seeds and splits as Parts A, C and D; the engine only gained new options, so the earlier numbers are reproduced exactly.
E1 diagnostics   every strategy with confusion matrix, per-class precision/recall/F1, benign false-alarm rate, average precision (PR-AUC), plus two new baselines:
                 DER-style replay (stored-logit matching) and fine-tuning given as many samples as replay (matched compute)
E2 timing        measured run time and peak memory per strategy, one process at a time, plus an analytic memory account (model, retained training data, validation data, extras)
E3 deeper net    two hidden layers (128-64): fine-tuning, replay, DER-style replay, full retraining
E4 preprocessing standardisation statistics taken from the first stage's training data only
"""
import os, sys, json, time, glob, pickle, multiprocessing as mp, resource
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
import numpy as np
import cl_engine as cg, runner
from scipy import stats

CHOSEN = {}   # dataset -> kind -> list of (method, kwargs)

# ------------------------------------------------------------------ which settings were chosen on validation data in Parts A, C, D
def find_json(name, roots=('.', '/kaggle/input')):
    for r in roots:
        hits = glob.glob(os.path.join(r, '**', name), recursive=True)
        if hits: return json.load(open(hits[0]))
    return None

def _best(res, kind, keys):
    ks = [k for k in keys if k in res[kind]]
    return max(ks, key=lambda k: np.mean([r['val_final'] for r in res[kind][k]])) if ks else None

def choose(name):
    """Settings reported in the paper for every strategy (EWC strength, LwF strength, expansion width), chosen on validation data exactly as in Parts A, C and D.
    If the earlier result files are not found, every setting of the grid is run (slower)."""
    suffix = {'nsl': 'nslkdd', 'ciciot': 'ciciot2023', 'edge': 'edge'}[name]
    main = find_json(f'results_{suffix}.json'); lwf = find_json(f'results_lwf_{suffix}.json'); exp = find_json(f'results_expand_{suffix}.json')
    out = {}
    for kind in ('nn', 'lr'):
        cfgs = [c for c in runner.CFG[kind] if c[0] not in ('ewc',)]
        ewc_all = [c for c in runner.CFG[kind] if c[0] == 'ewc']; lwf_all = list(cg.LWF_CONFIGS); exp_all = list(cg.EXP_CONFIGS)
        def pick(res, allc, keys=None):
            if res is None: return allc
            k = _best(res, kind, [cg.key(m, kw) for m, kw in allc]); return [c for c in allc if cg.key(*c) == k]
        out[kind] = cfgs + pick(main, ewc_all) + pick(lwf, lwf_all) + pick(exp, exp_all)
        print(f'{name} {kind}: strategies run ->', [cg.key(*c) for c in out[kind]], '' if (main and lwf and exp) else '  (earlier result files not found: full grids are run)')
    return out

# ------------------------------------------------------------------ E1 diagnostics (+ new baselines), E3 deeper network, E4 preprocessing
def _setup_task(name, seed, prepro):
    if runner.DATASET in ('ciciot', 'edge'): runner.split_ciciot(seed)
    if prepro: cg.restandardize()

def _task_diag(a):
    kind, seed = a; _setup_task(runner.DATASET, seed, False)
    cfgs = CHOSEN[runner.DATASET][kind] + cg.MC_CONFIG + cg.DER_CONFIGS
    return kind, seed, {cg.key(m, kw): cg.run(kind, m, seed, **kw) for m, kw in cfgs}

def _task_deep(a):
    kind, seed = a; _setup_task(runner.DATASET, seed, False)
    cfgs = [('finetune', {}), ('replay', dict(m=200)), ('replay', dict(m=1000)), ('joint', {})] + cg.DER_CONFIGS
    return kind, seed, {cg.key(m, kw): cg.run(kind, m, seed, **kw) for m, kw in cfgs}

def _task_pre(a):
    kind, seed = a; _setup_task(runner.DATASET, seed, True)
    cfgs = [('finetune', {}), ('replay', dict(m=200)), ('joint', {})]
    return kind, seed, {cg.key(m, kw): cg.run(kind, m, seed, **kw) for m, kw in cfgs}

def _collect(res):
    out = {}
    for kind, seed, o in sorted(res, key=lambda r: (r[0], r[1])):
        for k, v in o.items(): out.setdefault(kind, {}).setdefault(k, []).append(v)
    return out

def _run(name, data_dir, fn, tag, kinds, seeds, procs, out_json):
    runner.DATASET = name
    runner.SETUP[name](data_dir)
    if name == 'nsl' and tag.startswith('pre'): pass
    jobs = [(k, s) for s in range(seeds) for k in kinds]
    res = _collect(cg.pool_run(jobs, fn, f'{tag}_{name}', procs))
    json.dump(res, open(out_json, 'w')); print('saved', out_json); return res

def run_diag(name, data_dir, seeds=10, procs=2, out_json=None):
    runner.DATASET = name; runner.SETUP[name](data_dir); CHOSEN[name] = choose(name)
    return _run(name, data_dir, _task_diag, 'diag', ('nn', 'lr'), seeds, procs, out_json or f'results_rev_diag_{name}.json')
def run_deep(name, data_dir, seeds=10, procs=2, out_json=None):
    return _run(name, data_dir, _task_deep, 'deep', ('nn2', 'nn3'), seeds, procs, out_json or f'results_rev_deep_{name}.json')
def run_pre(name, data_dir, seeds=10, procs=2, out_json=None):
    return _run(name, data_dir, _task_pre, 'pre', ('nn', 'lr'), seeds, procs, out_json or f'results_rev_prepro_{name}.json')

# ------------------------------------------------------------------ E2 timing and memory: serial, one fresh process per run
def _rss_mb():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS'): return int(line.split()[1]) / 1024.0
    return float('nan')

def _timed_child(q, kind, m, kw, seed):
    base = _rss_mb(); t0 = time.perf_counter(); r = cg.run(kind, m, seed, **kw); wall = time.perf_counter() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    q.put(dict(wall_s=wall, train_s=r['diag']['time_train_s'], infer_ms_per_1k=r['diag']['infer_ms_per_1k'], peak_extra_mb=max(0.0, peak - base),
               samples=r['samples'], mem=r['mem'], diag_rec=dict(retained=r['diag']['retained_records'], val=r['diag']['val_records'], din=r['diag']['din']), f1=cg.macro(r)))

def run_timing(name, data_dir, seeds=3, out_json=None):
    """Serial, so run times are not distorted by other jobs. Each run is a fresh forked process: its peak memory above the loaded data is reported."""
    runner.DATASET = name; runner.SETUP[name](data_dir); CHOSEN[name] = choose(name)
    out = {}; ctx = mp.get_context('fork')
    for kind in ('nn', 'lr'):
        cfgs = CHOSEN[name][kind] + cg.MC_CONFIG + [c for c in cg.DER_CONFIGS if c[1]['alpha'] == 0.5]
        for s in range(seeds):
            if name in ('ciciot', 'edge'): runner.split_ciciot(s)
            for m, kw in cfgs:
                q = ctx.Queue(); p = ctx.Process(target=_timed_child, args=(q, kind, m, kw, s)); p.start(); res = q.get(); p.join()
                out.setdefault(kind, {}).setdefault(cg.key(m, kw), []).append(res)
            print(f'timing {name} {kind} seed {s} done', flush=True)
    out_json = out_json or f'results_rev_timing_{name}.json'; json.dump(out, open(out_json, 'w')); print('saved', out_json); return out

# ------------------------------------------------------------------ reports
def _fix(L): return [{**r, 'full': [{int(c): v for c, v in st.items()} for st in r['full']]} for r in L]
def _f1(L): return np.array([cg.macro(r) for r in L])
def fam(k):
    for f in ('finetune_mc', 'ewc', 'lwf', 'expand', 'der'):
        if k.startswith(f): return f
    return k

def label(k):
    if k.startswith('finetune_mc'): return 'Fine-tuning, matched samples'
    if k.startswith('ewc'): return 'EWC'
    if k.startswith('lwf'): return 'LwF'
    if k.startswith('expand'): return 'Expansion'
    if k.startswith('der'): return 'DER-style replay (α=' + k.split('alpha')[1] + ')'
    return {'finetune': 'Fine-tuning', 'finetune_mc': 'Fine-tuning, matched samples', 'replay_m50': 'Replay m=50', 'replay_m200': 'Replay m=200', 'replay_m1000': 'Replay m=1000',
            'joint': 'Full retraining', 'joint_bal': 'Retraining, class-balanced'}.get(k, k)

def _selected(R, kind):
    """One entry per strategy: for tuned families (EWC, LwF, expansion, DER) the setting with the best validation macro-F1."""
    groups = {}
    for k in R[kind]: groups.setdefault(fam(k), []).append(k)
    sel = {f: (max(ks, key=lambda k: np.mean([r['val_final'] for r in R[kind][k]])) if len(ks) > 1 else ks[0]) for f, ks in groups.items()}
    order = ['finetune', 'finetune_mc', 'ewc', 'lwf', 'expand', 'replay_m50', 'replay_m200', 'replay_m1000', 'der', 'joint', 'joint_bal']
    return [sel[f] for f in order if f in sel]

def report_diag(res, name):
    """Main numbers of Part E1: macro-F1, macro PR-AUC, benign false-alarm rate, attacks missed as benign, weakest classes, paired tests of the new baselines."""
    runner.set_globals(name); K = cg.K
    for kind in ('nn', 'lr'):
        R = {k: _fix(v) for k, v in res[kind].items()}; keys = _selected({kind: R}, kind)
        print(f'\n===== {name.upper()}  {kind.upper()}   (tuned strategies: setting with the best validation macro-F1)')
        print(f'{"strategy":34s} {"macro-F1":>13s} {"PR-AUC":>7s} {"benign P":>8s} {"benign R":>8s} {"false alarm":>11s} {"attacks missed":>14s}  weakest classes (F1)')
        for k in keys:
            f = _f1(R[k]); cms = np.array([r['diag']['cm'] for r in R[k]], float); apm = np.nanmean([np.nanmean(r['diag']['ap']) for r in R[k]])
            P = []; Rr = []; FA = []; MS = []; pcf = []
            for cm in cms:
                tp = np.diag(cm); rs = cm.sum(1); cs = cm.sum(0)
                rec = tp / np.maximum(rs, 1); pre = tp / np.maximum(cs, 1); f1 = 2 * pre * rec / np.maximum(pre + rec, 1e-12)
                P.append(pre[0]); Rr.append(rec[0]); FA.append(1 - rec[0]); MS.append(cm[1:, 0].sum() / max(cm[1:].sum(), 1)); pcf.append(f1)
            pcf = np.mean(pcf, 0); weak = np.argsort(pcf)[:3]
            print(f'{label(k):34s} {f.mean():.3f}±{f.std():.3f} {apm:7.3f} {np.mean(P):8.3f} {np.mean(Rr):8.3f} {np.mean(FA):11.3f} {np.mean(MS):14.3f}  ' + ', '.join(f'{cg.NAMES[c]} {pcf[c]:.2f}' for c in weak))
        print('-- paired differences in final macro-F1 (same seeds): mean [95% CI], t p, Wilcoxon p')
        def pair(a, b):
            d = _f1(R[a]) - _f1(R[b]); n = len(d); h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
            try: wp = stats.wilcoxon(_f1(R[a]), _f1(R[b])).pvalue
            except ValueError: wp = float('nan')
            print(f'  {label(a):34s} − {label(b):28s} {d.mean():+.3f} [{d.mean()-h:+.3f},{d.mean()+h:+.3f}]  t p={stats.ttest_rel(_f1(R[a]), _f1(R[b])).pvalue:.4f}  W p={wp:.4f}')
        by = {fam(k): k for k in keys}
        for a, b in (('der', 'replay_m200'), ('der', 'finetune'), ('replay_m200', 'finetune_mc'), ('finetune_mc', 'finetune'), ('replay_m200', 'finetune'), ('replay_m200', 'ewc'), ('replay_m200', 'lwf'), ('replay_m200', 'expand'), ('replay_m200', 'joint')):
            if a in by and b in by: pair(by[a], by[b])
        print('   (Bonferroni threshold for the main contrasts: 0.05/8 = 0.00625)')
        print('-- per-class final precision / recall / F1 for replay m=200 (mean over seeds)')
        k = 'replay_m200'; cms = np.array([r['diag']['cm'] for r in R[k]], float)
        for c in range(K):
            tp = np.array([cm[c, c] for cm in cms]); rs = cms[:, c, :].sum(1); cs = cms[:, :, c].sum(1)
            rec = tp / np.maximum(rs, 1); pre = tp / np.maximum(cs, 1); f1 = 2 * pre * rec / np.maximum(pre + rec, 1e-12)
            print(f'   {cg.NAMES[c]:26s} P {pre.mean():.2f}  R {rec.mean():.2f}  F1 {f1.mean():.2f}  (test records {int(rs.mean())})')
        if kind == 'nn' and name in ('ciciot', 'edge'):
            cm = cms.mean(0); b = cm[0]; top = np.argsort(-b)[:4]
            print('   where true Benign flows go (replay m=200, mean share):', ', '.join(f'{cg.NAMES[c]} {b[c]/b.sum():.2f}' for c in top))
            col = cm[:, 0]; top = np.argsort(-col)[:4]
            print('   which classes are labelled Benign (share of all flows predicted Benign):', ', '.join(f'{cg.NAMES[c]} {col[c]/col.sum():.2f}' for c in top))

def plot_cm(res, name, kind, key, fname):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    runner.set_globals(name)
    cm = np.array([r['diag']['cm'] for r in res[kind][key]], float).mean(0); cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(3.4, 3.2), dpi=250); im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xlabel('predicted class'); ax.set_ylabel('true class'); ax.set_title(f'{name}, {kind}, {label(key)}', fontsize=7)
    ax.tick_params(labelsize=5); fig.colorbar(im, fraction=0.046); fig.tight_layout(); fig.savefig(fname); plt.close(fig); print('saved', fname)

def report_timing(tim, name):
    print(f'\n===== {name.upper()}  measured cost per run (one process at a time; mean over seeds)')
    print(f'{"strategy":34s} {"kind":4s} {"run time s":>10s} {"train s":>8s} {"infer ms/1k":>11s} {"peak extra MB":>13s} {"samples M":>9s}  {"model KB":>8s} {"retained data MB":>16s} {"validation MB":>13s} {"extras KB":>9s} {"total MB":>8s}')
    for kind in ('nn', 'lr'):
        keys = _selected({kind: {k: [{**r, 'val_final': r['f1']} for r in v] for k, v in tim[kind].items()}}, kind)
        for k in keys:
            L = tim[kind][k]; mem = L[0]['mem']; dr = L[0]['diag_rec']; din = dr['din']
            model = mem['model_bytes'] / 1e3; ret = dr['retained'] * din * 4 / 1e6; val = dr['val'] * din * 4 / 1e6; extra = (mem['ewc_extra_bytes'] + mem['kd_extra_bytes']) / 1e3
            tot = model / 1e3 + ret + val + extra / 1e3
            print(f'{label(k):34s} {kind:4s} {np.mean([r["wall_s"] for r in L]):10.1f} {np.mean([r["train_s"] for r in L]):8.1f} {np.mean([r["infer_ms_per_1k"] for r in L]):11.2f} {np.mean([r["peak_extra_mb"] for r in L]):13.0f} {np.mean([r["samples"] for r in L])/1e6:9.2f}  {model:8.0f} {ret:16.2f} {val:13.2f} {extra:9.0f} {tot:8.2f}')
    print('   run time includes evaluation after every stage; model/retained/validation/extras are the analytic account (float32); peak extra MB is the measured process peak above the loaded data.')

def report_simple(res, name, title, kinds):
    runner.set_globals(name); print(f'\n===== {name.upper()}  {title}')
    for kind in kinds:
        R = {k: _fix(v) for k, v in res[kind].items()}; keys = _selected({kind: R}, kind)
        print(f'-- {kind}')
        for k in keys:
            f = _f1(R[k]); print(f'   {label(k):34s} macro-F1 {f.mean():.3f}±{f.std():.3f}  samples {np.mean([r["samples"] for r in R[k]])/1e6:.2f}M')
        by = {fam(k): k for k in keys}
        for a, b in (('replay_m200', 'finetune'), ('der', 'replay_m200'), ('replay_m200', 'joint')):
            if a in by and b in by:
                d = _f1(R[by[a]]) - _f1(R[by[b]]); n = len(d); h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
                print(f'      {label(by[a])} − {label(by[b])}: {d.mean():+.3f} [{d.mean()-h:+.3f},{d.mean()+h:+.3f}]  t p={stats.ttest_rel(_f1(R[by[a]]), _f1(R[by[b]])).pvalue:.4f}')

def report_pre(pre, main, name):
    """Preprocessing sensitivity: standardisation statistics from stage 1 only, against the all-stage statistics of Part A."""
    runner.set_globals(name); print(f'\n===== {name.upper()}  preprocessing from stage-1 statistics only, against statistics over all stages (Part A)')
    for kind in ('nn', 'lr'):
        for k in ('finetune', 'replay_m200', 'joint'):
            a = _f1(_fix(pre[kind][k])); b = _f1(_fix(main[kind][k]))[:len(a)]; d = a - b
            print(f'   {kind} {label(k):22s} stage-1 statistics {a.mean():.3f}±{a.std():.3f}   all-stage statistics {b.mean():.3f}±{b.std():.3f}   difference {d.mean():+.3f}')
