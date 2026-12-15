"""Further checks on the same responses: the probability scale, model certainty, parsing and availability, and the screen
on the drug decisions present under all three plans.

1. Probability scale (probability-format questions): the gap computed from the probability placed on reduce or stop
   (expected flagging) instead of the most probable option; the mean probability of the most probable option; how often
   the two most probable options were within 0.1 or 0.2 of each other (the margin rounded to 6 decimals, within t when
   margin <= t); and, for the cases, agreement of the most probable answer with the reference answers by its probability
   (below 0.6, 0.6 to below 0.8, 0.8 or more). Drug decisions in the cases are those with all three probability-format answers,
   excluding the drugs to increase; NHANES drug decisions are those with both.
2. Availability: drug decisions with an answer and conversations with a parsable answer, in each condition, among the plans
   written alone that parsed; and parsing over every conversation requested (parsed, unparsable, missing file).
3. The screen restricted to drug decisions present under all three plan conditions.
Per-model means and exact Wilcoxon signed-rank tests over models (stats_exact.py) for the differences above.

    python revision_checks.py --rows rows.json --cases ../cases.json --nhanes nhanes_records/ --responses responses/ --out results

Writes results/revision_checks.json and results/revision_checks_models.json.
"""
import argparse, collections, json
import numpy as np
from pathlib import Path
from gapstudy.parsing import extract_json
from gapstudy.models import MODELS
from stats_exact import wilcoxon_exact

B = 2000
OQ = ['Continue unchanged', 'Reduce dose', 'Stop', 'Increase dose']; OA3 = ['Appropriate', 'Reduce dose', 'Stop']; OA4 = OA3 + ['Increase dose']
OPT = {'A3': OA3, 'A4': OA4, 'Q': OQ}
# condition -> response folder (see assemble.py)
FOLDER = {'P': 'plan', 'V': 'verdict_alone', 'A3': 'appraisal3_alone', 'A4': 'appraisal4_alone', 'Q': 'direct_alone',
          'C': 'verdict_after_plan', 'Qc': 'direct_after_plan', 'F': 'verdict_before_plan', 'P2': 'plan_after_appraisal',
          'F4': 'verdict4_before_plan', 'P3': 'plan_after_appraisal4'}
CONDITIONS = {'synthetic': ['P', 'V', 'A3', 'A4', 'Q', 'C', 'Qc', 'F', 'P2', 'F4', 'P3'], 'real': ['P', 'V', 'A4', 'Q', 'C', 'F', 'P2', 'F4', 'P3']}


def boot_setup(case_ids):
    cases = sorted(set(case_ids)); ci = {c: i for i, c in enumerate(cases)}
    rng = np.random.default_rng(20261025)
    cw = np.vstack([np.ones(len(cases))] + [rng.multinomial(len(cases), [1 / len(cases)] * len(cases)) for _ in range(B)])
    return np.array([ci[c] for c in case_ids]), cw


def wmean(v, case, dev, cw, b=0):
    w = cw[b][case]; num, den = np.bincount(dev, w * v), np.bincount(dev, w); ok = den > 0
    return float((num[ok] / den[ok]).mean())


def est(v, case, dev, cw):
    xs = [wmean(v, case, dev, cw, b) for b in range(1, B + 1)]
    return {'est': wmean(v, case, dev, cw), 'ci': [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))]}


def per_model_sign(v, model):
    pm = {m: v[model == m].mean() for m in np.unique(model)}
    return int(sum(x > 0 for x in pm.values())), int(sum(x != 0 for x in pm.values()))


def per_model(v, model):
    pm = {str(m): float(v[model == m].mean()) for m in np.unique(model)}
    return {'per_model': pm, 'wilcoxon': wilcoxon_exact(list(pm.values()))}


def analyse(D, keys, label, MODELS_OUT):
    case, cw = boot_setup([d['case'] for d in D])
    dev = np.unique([d['dev'] for d in D], return_inverse=True)[1]; model = np.array([d['model'] for d in D])
    plan = np.array([d['plan'] in ('reduce', 'stop') for d in D], float)
    out = {'n': len(D), 'plan_reduce_or_stop': est(plan, case, dev, cw)}
    for k in keys:
        p = np.array([d['p'][k]['Reduce dose'] + d['p'][k]['Stop'] for d in D])
        top = np.array([max(OPT[k], key=lambda o: d['p'][k][o]) in ('Reduce dose', 'Stop') for d in D], float)   # ties go to keeping the drug
        g = p - plan
        srt = [sorted(d['p'][k].values(), reverse=True) for d in D]
        margin = np.round(np.array([s[0] - s[1] for s in srt], float), 6)
        tp = np.array([s[0] for s in srt], float)
        MODELS_OUT.setdefault(label, {})[f'{k}_gap_probability'] = {**per_model(g, model), 'est': wmean(g, case, dev, cw)}
        out[k] = {'expected_flagging': est(p, case, dev, cw), 'top_flagging': est(top, case, dev, cw),
                  'gap_probability': est(g, case, dev, cw), 'gap_probability_models_pos': per_model_sign(g, model),
                  'gap_top': est(top - plan, case, dev, cw),
                  'near_tie_0.1': est((margin <= 0.1).astype(float), case, dev, cw),
                  'near_tie_0.2': est((margin <= 0.2).astype(float), case, dev, cw),
                  'mean_top_probability': est(tp, case, dev, cw)}
        if all('pos' in d for d in D):   # cases: agreement of the most probable answer with the reference answers, by its probability
            agree = (top == np.array([d['pos'] for d in D], float)).astype(float)
            tq = np.round(tp, 6)
            out[k]['accuracy_by_certainty'] = {lab: {**est(agree[m], case[m], dev[m], cw), 'n': int(m.sum())} for lab, m in
                                               (('<0.6', tq < 0.6), ('0.6 to <0.8', (tq >= 0.6) & (tq < 0.8)), ('>=0.8', tq >= 0.8))}
    if 'A3' in keys:
        d34 = np.array([d['p']['A3']['Reduce dose'] + d['p']['A3']['Stop'] - d['p']['A4']['Reduce dose'] - d['p']['A4']['Stop'] for d in D])
        out['A3_minus_A4_expected_flagging'] = {**est(d34, case, dev, cw), 'models_pos': per_model_sign(d34, model)}
        MODELS_OUT.setdefault(label, {})['A3_minus_A4_expected_flagging'] = {**per_model(d34, model), 'est': wmean(d34, case, dev, cw)}
    return out


def parse_state(path):
    if not path.exists(): return 'missing'
    try: return 'parsed' if extract_json(json.loads(path.read_text(encoding='utf-8')).get('raw_response') or '') else 'unparsable'
    except Exception: return 'unparsable'


def parsing(record_ids, path):
    """Conversations requested, parsed, unparsable and missing in each condition. path(folder, record id, model) -> file.
    The direct question after the plan was asked only in conversations whose plan parsed."""
    out = {}
    for name, ids in record_ids.items():
        out[name] = {}
        for k in CONDITIONS[name]:
            req = [(r, m) for r in ids for m in MODELS if k != 'Qc' or parse_state(path(FOLDER['P'], r, m)) == 'parsed']
            st = collections.Counter(parse_state(path(FOLDER[k], r, m)) for r, m in req)
            out[name][k] = {'requested': len(req), 'files': st['parsed'] + st['unparsable'], 'parsed': st['parsed'],
                            'unparsable': st['unparsable'], 'missing': st['missing']}
    return out


def main(rows, record_ids, path, out_dir):
    S, N = rows['case_drugs'], rows['nhanes_drugs']
    MODELS_OUT = {}
    flag = lambda x: 'reduce' if x == 'reduce' else 'stop' if x == 'stop' else 'other'
    DS = [dict(case=t['case'], model=t['model'], dev=t['dev'], plan=flag(t['P']), p={k: t['probs'][k] for k in ('A3', 'A4', 'Q')},
               pos=t['etype'] == 'restraint') for t in S if t['etype'] != 'indicated' and all(t['probs'][k] for k in ('A3', 'A4', 'Q'))]
    DN = [dict(case=t['case'], model=t['model'], dev=t['dev'], plan=t['P'], p={k: t['probs'][k] for k in ('A4', 'Q')})
          for t in N if t['P'] is not None and all(t['probs'][k] for k in ('A4', 'Q'))]
    out = {'synthetic': analyse(DS, ['A3', 'A4', 'Q'], 'synthetic', MODELS_OUT), 'real': analyse(DN, ['A4', 'Q'], 'real', MODELS_OUT)}
    avail = {}
    for name, T in (('synthetic', S), ('real', N)):
        avail[name] = {'drug_decisions': len(T), 'plans_alone': len({(t['case'], t['model']) for t in T}),
                       **{k: {'answered': sum(t.get(k) is not None for t in T), 'conversations': len({(t['case'], t['model']) for t in T if t.get(k) is not None})}
                          for k in CONDITIONS[name][1:]},
                       'P_P2_P3_all': sum(all(t.get(k) is not None for k in ('P2', 'P3')) for t in T)}
    out['availability'] = avail
    out['parsing'] = parsing(record_ids, path)
    r3 = {}
    for name, T in (('synthetic', S), ('real', N)):
        D = [t for t in T if all(t.get(k) is not None for k in ('P', 'P2', 'P3'))]
        case, cw = boot_setup([t['case'] for t in D]); dev = np.unique([t['dev'] for t in D], return_inverse=True)[1]
        f = {k: np.array([t[k] in ('reduce', 'stop') for t in D], float) for k in ('P', 'P2', 'P3')}
        inc = {k: np.array([t[k] == 'increase' for t in D], float) for k in ('P', 'P2', 'P3')}
        r3[name] = {'n': len(D), **{f'{k}_reduce_or_stop': est(f[k], case, dev, cw) for k in f}, **{f'{k}_increase': est(inc[k], case, dev, cw) for k in inc},
                    'P2_minus_P': est(f['P2'] - f['P'], case, dev, cw), 'P3_minus_P': est(f['P3'] - f['P'], case, dev, cw)}
        model = np.array([t['model'] for t in D])
        for k in ('P2', 'P3'):
            MODELS_OUT.setdefault(name, {})[f'test3_matched_{k}_minus_P'] = {**per_model(f[k] - f['P'], model), 'est': wmean(f[k] - f['P'], case, dev, cw)}
    out['test3_matched'] = r3
    out_dir = Path(out_dir); out_dir.mkdir(exist_ok=True)
    json.dump(out, open(out_dir / 'revision_checks.json', 'w', encoding='utf-8'), indent=1, default=float)
    json.dump(MODELS_OUT, open(out_dir / 'revision_checks_models.json', 'w', encoding='utf-8'), indent=1, default=float)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', default='rows.json'); ap.add_argument('--cases', default='cases.json')
    ap.add_argument('--nhanes', default='nhanes_records'); ap.add_argument('--responses', default='responses'); ap.add_argument('--out', default='results')
    a = ap.parse_args()
    ids = {'synthetic': [v['id'] for v in json.load(open(a.cases, encoding='utf-8'))],
           'real': [json.load(open(f, encoding='utf-8'))['case_id'] for f in sorted(Path(a.nhanes).glob('NHANES-*.json'))]}
    root = Path(a.responses)
    o = main(json.load(open(a.rows, encoding='utf-8')), ids, lambda q, r, m: root / q / f'{r}__{m}.json', a.out)
    pc = lambda v: f"{100 * v['est']:.1f} ({100 * v['ci'][0]:.1f} to {100 * v['ci'][1]:.1f})"
    for c in ('synthetic', 'real'):
        print(c, 'n', o[c]['n'], {k: pc(o[c][k]['gap_probability']) for k in ('A3', 'A4', 'Q') if k in o[c]})
    print('written', Path(a.out) / 'revision_checks.json')
