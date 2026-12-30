"""Budget-aware test (Eq. 3) over several stage orders, on both datasets.
At every stage after the first the update is either REPLAY (m = 200 stored samples per old class) or RETRAIN from scratch on all data seen so far.
Cost = samples processed (records x epochs). Validation = the held-out 10% of each class's training data (never trained on, never the test set).
Policies
  replay            replay at every stage
  retrain_at_k      retrain once at stage k (k = 2..T), replay otherwise
  retrain_always    retrain at every stage
  greedy_0.10/0.05  after a tentative replay update, if validation macro-F1 on OLD classes fell by more than tau and the remaining budget covers
                    a retraining, discard the update and retrain (0.10 is pre-specified; 0.05 is a sensitivity check)
  planned_0.10      like greedy, but an early retraining is allowed only if enough budget stays free for a retraining at the last stage
  choose_val        replay at stages 2..T-1; at the last stage build BOTH the replayed and the retrained model and keep the one with the higher
                    validation macro-F1 (pays for both)
Stage orders: the first stage is fixed; the others are permuted (NSL-KDD: all 6 orders of stages 2-4; CICIoT2023: 6 fixed orders of stages 2-5)."""
import copy, itertools, json, multiprocessing as mp
import numpy as np
from sklearn.metrics import f1_score
import cl_engine as cg

M = 200
BUDGET = {'nsl': 1.5e6, 'ciciot': 1.2e6, 'edge': 0.5e6}
BASE = {'nsl': [[0, 1], [2], [3], [4]], 'ciciot': None}          # ciciot stages are set by runner.set_globals
ORDERS = {'nsl': list(itertools.permutations([1, 2, 3])),
          'ciciot': [(1, 2, 3, 4), (4, 3, 2, 1), (2, 4, 1, 3), (3, 1, 4, 2), (4, 1, 3, 2), (2, 3, 4, 1)]}
ORDERS['edge'] = ORDERS['ciciot']
def policies(T):
    return ['replay'] + [f'retrain_at_{k}' for k in range(2, T + 1)] + ['retrain_always', 'greedy_0.10', 'greedy_0.05', 'planned_0.10', 'choose_val']

def vf1(net, seen):
    return float(np.mean([v['f1'] for v in cg.evalfull(net, seen, 'va').values()]))

def _run(kind, policy, seed, stages, budget):
    Xtr, ytr = cg.G['Xtr'], cg.G['ytr']; din = Xtr.shape[1]; T = len(stages)
    rng = np.random.RandomState(seed); net = cg.Net(kind, rng, din)
    buf = np.array([], int); seen = []; samples = 0; log = []
    def retrain(idx):
        n = cg.Net(kind, rng, din); cg.train(n, idx, rng); return n
    for t, cl in enumerate(stages):
        new = np.where(np.isin(ytr, cl))[0]; old = list(seen); seen = seen + cl
        all_idx = np.where(np.isin(ytr, seen))[0]; cost = len(all_idx) * cg.EPOCHS; k = t + 1
        rep_idx = np.concatenate([new, buf]); rep_cost = len(rep_idx) * cg.EPOCHS
        if t == 0:
            cg.train(net, new, rng); samples += len(new) * cg.EPOCHS; act = 'train'
        elif policy == 'retrain_always' or policy == f'retrain_at_{k}':
            net = retrain(all_idx); samples += cost; act = 'retrain'
        elif policy.startswith(('greedy', 'planned')):
            tau = float(policy.split('_')[1]); before = vf1(net, old)
            cg.train(net, rep_idx, rng); samples += rep_cost
            drop = before - vf1(net, old)
            reserve = cost + (cg.EPOCHS * len(np.where(np.isin(ytr, sum(stages, [])))[0]) if policy.startswith('planned') and k < T else 0)
            if drop > tau and samples + reserve <= budget:
                net = retrain(all_idx); samples += cost; act = 'retrain'
            else: act = 'replay'
        elif policy == 'choose_val' and k == T:
            a = net; cg.train(a, rep_idx, rng); b = retrain(all_idx); samples += rep_cost + cost
            if vf1(b, seen) > vf1(a, seen): net = b; act = 'retrain'
            else: net = a; act = 'replay'
        else:
            cg.train(net, rep_idx, rng); samples += rep_cost; act = 'replay'
        buf = np.concatenate([buf] + [rng.choice(np.where(ytr == c)[0], min(M, (ytr == c).sum()), replace=False) for c in cl])
        log.append(act)
    pc = cg.evalfull(net, seen)
    return dict(final=float(np.mean([v['f1'] for v in pc.values()])), samples=int(samples), actions=log)

DATASET = None; STAGES0 = None
def _task(a):
    kind, seed, oi = a
    import runner
    if DATASET in ('ciciot', 'edge'): runner.split_ciciot(seed)
    order = ORDERS[DATASET][oi]; stages = [STAGES0[0]] + [STAGES0[i] for i in order]
    cg.STAGES = stages
    return kind, seed, oi, {p: _run(kind, p, seed, stages, BUDGET[DATASET]) for p in policies(len(stages))}

def run_budget(name, data_dir, seeds=10, orders=6, procs=2, out_json=None):
    """name = 'nsl' or 'ciciot'. Loads the data itself, so it can run after or instead of the main experiment."""
    global DATASET, STAGES0
    import runner
    DATASET = name; runner.DATASET = name
    runner.SETUP[name](data_dir)
    runner.set_globals(name); STAGES0 = [list(s) for s in cg.STAGES]
    jobs = [(k, s, o) for o in range(min(orders, len(ORDERS[name]))) for s in range(seeds) for k in ('nn', 'lr')]
    res = cg.pool_run(jobs, _task, f'budget_{name}', procs)
    out = {'nn': {}, 'lr': {}, 'orders': [list(map(int, o)) for o in ORDERS[name][:orders]], 'budget': BUDGET[name]}
    for kind, seed, oi, o in sorted(res, key=lambda r: (r[0], r[2], r[1])):
        for p, v in o.items(): out[kind].setdefault(p, {}).setdefault(oi, []).append(v)
    out_json = out_json or f'results_budget_{name}.json'
    json.dump(out, open(out_json, 'w')); print('saved', out_json); return out

def report(out, name):
    from scipy import stats
    alpha = 0.05 / 6
    for kind in ('nn', 'lr'):
        print(f'\n== {name.upper()} {kind.upper()}: macro-F1 after the last stage; change against replay per stage order '
              f'(orders where the Wilcoxon p <= {alpha:.4f} are counted as significant)')
        print(f'{"policy":16s}{"mean F1":>8s}{"samples(M)":>11s}{"change vs replay: min..max over orders":>42s}{"signif. orders":>16s}{"retrain share":>15s}')
        orders = sorted(out[kind]['replay'].keys(), key=int)
        base = {o: np.array([r['final'] for r in out[kind]['replay'][o]]) for o in orders}
        for p, per in out[kind].items():
            f = {o: np.array([r['final'] for r in per[o]]) for o in orders}
            mean = np.mean([f[o].mean() for o in orders]); sm = np.mean([np.mean([r['samples'] for r in per[o]]) for o in orders]) / 1e6
            d = [f[o].mean() - base[o].mean() for o in orders]; sig = 0
            if p != 'replay':
                for o in orders:
                    if np.any(f[o] != base[o]):
                        try: sig += stats.wilcoxon(f[o], base[o]).pvalue <= alpha
                        except ValueError: pass
            share = np.mean([a == 'retrain' for o in orders for r in per[o] for a in r['actions'][1:]])
            print(f'{p:16s}{mean:8.3f}{sm:11.2f}{min(d):+20.3f} ..{max(d):+.3f}{sig:>12d}/{len(orders)}{share:15.2f}')
