"""B1-stage selection: identical openings, paired changes and rule protections."""
import numpy as np
from .evaluation import PROMOTE, ROLLBACK, CONTINUE, HEALTH_ALERT
from .puct import search


def paired_change(candidate, accepted, ev):
    if candidate.rule_weights != accepted.rule_weights or not candidate.rule_weights:
        raise ValueError('B1 comparison requires identical explicit rule weights')
    rng = np.random.default_rng(20260930)
    reps = ev['bootstrap_resamples']; confidence = ev['confidence']
    tail = (1-confidence)/len(candidate.rule_weights)
    aggregate = np.zeros(reps); rules = {}; sufficient = True
    for key, weight in candidate.rule_weights.items():
        new = candidate.per_rule.get(key, {}); old = accepted.per_rule.get(key, {})
        ids = new.get('opening_keys', [])
        if (not ids or ids != old.get('opening_keys') or len(set(ids)) != len(ids)
                or len(ids) != len(new.get('pair_scores', []))
                or len(ids) != len(old.get('pair_scores', []))):
            raise ValueError(f'B1 paired opening mismatch: {key}')
        differences = np.asarray(new['pair_scores'])-np.asarray(old['pair_scores'])
        enough = len(differences) >= 6; sufficient &= enough
        draws = differences[rng.integers(len(ids),size=(reps,len(ids)))].mean(axis=1)
        aggregate += weight*draws
        lo, hi = np.quantile(draws, [tail,1-tail]) if enough else (-1.,1.)
        rules[str(key)] = {'lower':float(lo),'upper':float(hi),
                           'delta':float(differences.mean()),'pairs':len(ids)}
    lo,hi = np.quantile(aggregate,[1-confidence,confidence]) if sufficient else (-1.,1.)
    return {'lower':float(lo),'upper':float(hi),'rules':rules,'sufficient':bool(sufficient)}


def decide_b1(candidate, accepted, ev, stage_cfg, *, tactics_passed):
    if candidate.faults or accepted.faults:
        return HEALTH_ALERT, 'b1_evaluation_fault', None
    if candidate.truncated or accepted.truncated:
        return CONTINUE, 'b1_evaluation_truncated', None
    try:
        change = paired_change(candidate, accepted, ev)
    except ValueError as exc:
        return HEALTH_ALERT, str(exc), None
    if not change['sufficient']:
        return CONTINUE, 'insufficient_pairs', change
    regressed = [key for key,r in change['rules'].items()
                 if r['upper'] < -stage_cfg.get('rollback_drop', .10)]
    if regressed:
        return ROLLBACK, f'b1_rule_regression:{regressed}', change
    if not tactics_passed:
        return CONTINUE, 'tactical_check_failed', change
    stable = all(r['lower'] >= -stage_cfg.get('rule_regression_margin', .05)
                 for r in change['rules'].values())
    if stable and change['lower'] > 0.:
        return PROMOTE, 'paired_b1_improvement_with_rule_protection', change
    return CONTINUE, 'paired_b1_inconclusive_or_rule_unprotected', change


def tactical_check(adapter, rules, *, deadline=None):
    """Six simple independent engineering probes; not proof of general tactics."""
    import time
    outcomes = []
    for rule in rules:
        n,k = rule['n'],rule['k']
        for kind in ('win','block'):
            if deadline is not None and time.perf_counter() >= deadline:
                return {'passed':False,'truncated':True,'cases':outcomes}
            board = np.zeros((n,n),dtype=np.int8)
            board[0,:k-1] = 1 if kind == 'win' else 2
            if kind == 'block':
                for i in range(k-1): board[n-1-i,(2*i)%n] = 1
            remaining = 0. if deadline is None else max(1e-9,deadline-time.perf_counter())
            result = search(board,1,n,k,adapter,simulations=2,add_noise=False,
                            rng=np.random.default_rng(0),time_limit_s=remaining)
            outcomes.append({'rule':[n,k],'kind':kind,'expected':k-1,
                             'action':result.action,'passed':result.action == k-1 and result.complete,
                             'visits':int(result.visits.sum())})
    return {'passed':all(x['passed'] for x in outcomes),'truncated':False,'cases':outcomes}
