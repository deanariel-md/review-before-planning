"""Numbers sheet: every value of the further checks, read from the result files, with its source.

    python revision_numbers.py --results results --rows rows.json

Reads results/{gap,gap_unresolved_keep,revision_checks,revision_checks_models}.json and rows.json.
Writes results/revision_numbers.json and results/revision_numbers.md.
Proportions are fractions (x100 for % or percentage points); p_sign is the exact sign test over models and p_wilcoxon the
exact Wilcoxon signed-rank test over models (stats_exact.py).
"""
import argparse, json
from pathlib import Path
from stats_exact import wilcoxon_exact

ap = argparse.ArgumentParser()
ap.add_argument('--results', default='results'); ap.add_argument('--rows', default='rows.json')
a = ap.parse_args()
RES = Path(a.results)
load = lambda n: json.load(open(RES / n, encoding='utf-8'))
G, GU, RC, RCM = (load(n) for n in ('gap.json', 'gap_unresolved_keep.json', 'revision_checks.json', 'revision_checks_models.json'))
E = []


def add(id_, section, label, estimate=None, ci=None, unit='proportion', source=None, **kw):
    E.append({'id': id_, 'section': section, 'label': label, 'estimate': estimate, 'ci': ci, 'unit': unit, 'source': source, **kw})


# a, b: three against four answer options
CORP = {'synthetic': 'cases', 'nhanes': 'NHANES participants'}
for corpus, key, sec, lab in (('synthetic', 'F vs F4', 'a', 'Three- minus four-option appraisal, verdict format, before the plan'),
                              ('nhanes', 'F vs F4', 'a', 'Three- minus four-option appraisal, verdict format, before the plan'),
                              ('synthetic', 'A3 vs A4', 'b', 'Three- minus four-option appraisal, probability format, alone'),
                              ('nhanes', 'V vs A4', 'b', 'Three-option (verdict format) minus four-option (probability format) appraisal, alone')):
    g = G[corpus]['between'][key]; w = wilcoxon_exact(list(g['per_model'].values()))
    add(f'{sec}.{corpus}.{key}', sec, f'{lab}, {CORP[corpus]}', g['gap'], g['gap_ci'], source=f"gap.json -> {corpus} -> between -> '{key}'",
        models_pos=g['models_b_gt_c'], models_nonzero=g['models_nonzero'], n_models=len(g['per_model']), p_sign=g['sign_p'],
        p_wilcoxon=w['p'], wilcoxon_n=w['n'], wilcoxon_w_plus=w['w_plus'], n_decisions=g['n'])

# d: revision_checks.json
CN = {'synthetic': 'cases', 'real': 'NHANES participants'}
QN = {'A3': 'three-option appraisal', 'A4': 'four-option appraisal', 'Q': 'direct question'}
for c in ('synthetic', 'real'):
    O = RC[c]; src = f'revision_checks.json -> {c}'
    add(f'd.{c}.n', 'd', f'Drug decisions with every probability answer, {CN[c]}', O['n'], unit='count', source=src + ' -> n')
    add(f'd.{c}.plan', 'd', f'Plan alone, reduce or stop, {CN[c]}', O['plan_reduce_or_stop']['est'], O['plan_reduce_or_stop']['ci'], source=src + ' -> plan_reduce_or_stop')
    for k in ('A3', 'A4', 'Q'):
        if k not in O: continue
        o = O[k]; M = RCM[c][f'{k}_gap_probability']
        for f_, lab in (('expected_flagging', 'expected flagging (probability of reduce or stop)'), ('top_flagging', 'flagging by most probable option'),
                        ('gap_top', 'gap, most probable option'), ('mean_top_probability', 'mean top probability'),
                        ('near_tie_0.1', 'top two within 0.1'), ('near_tie_0.2', 'top two within 0.2')):
            add(f'd.{c}.{k}.{f_}', 'd', f'{QN[k].capitalize()}, {lab}, {CN[c]}', o[f_]['est'], o[f_]['ci'], source=f'{src} -> {k} -> {f_}',
                unit='probability' if f_ == 'mean_top_probability' else 'proportion')
        add(f'd.{c}.{k}.gap_probability', 'd', f'{QN[k].capitalize()}, probability-scale gap against the plan, {CN[c]}', o['gap_probability']['est'],
            o['gap_probability']['ci'], source=f'{src} -> {k} -> gap_probability', models_pos=o['gap_probability_models_pos'][0],
            models_nonzero=o['gap_probability_models_pos'][1], n_models=len(M['per_model']), p_wilcoxon=M['wilcoxon']['p'], est_check=M['est'])
    if 'A3_minus_A4_expected_flagging' in O:
        o = O['A3_minus_A4_expected_flagging']; M = RCM[c]['A3_minus_A4_expected_flagging']
        add(f'd.{c}.A3_minus_A4', 'd', f'Three- minus four-option appraisal, expected flagging, {CN[c]}', o['est'], o['ci'],
            source=f'{src} -> A3_minus_A4_expected_flagging', models_pos=o['models_pos'][0], models_nonzero=o['models_pos'][1],
            n_models=len(M['per_model']), p_wilcoxon=M['wilcoxon']['p'], est_check=M['est'])
    for k in ('A3', 'A4', 'Q'):
        for b_, v_ in (O.get(k) or {}).get('accuracy_by_certainty', {}).items():
            add(f'd.{c}.{k}.accuracy.{b_}', 'd', f'{QN[k].capitalize()}, agreement of the most probable answer with the reference answers, top probability {b_}, {CN[c]}',
                v_['est'], v_['ci'], source=f'{src} -> {k} -> accuracy_by_certainty -> {b_}', n=v_['n'])
for c in ('synthetic', 'real'):
    for k, v_ in RC['parsing'][c].items():
        add(f'd.parsing.{c}.{k}', 'd', f'Parsing: {k}, {CN[c]} (parsed of requested)', v_['parsed'], unit='count', source=f'revision_checks.json -> parsing -> {c} -> {k}',
            denominator=v_['requested'], files=v_['files'], unparsable=v_['unparsable'], missing=v_['missing'])
for c in ('synthetic', 'real'):
    A = RC['availability'][c]; src = f'revision_checks.json -> availability -> {c}'
    add(f'd.avail.{c}.drug_decisions', 'd', f'Availability: drug decisions in parsable plans written alone, {CN[c]}', A['drug_decisions'], unit='count', source=src + ' -> drug_decisions')
    add(f'd.avail.{c}.plans_alone', 'd', f'Availability: parsable plans written alone, {CN[c]}', A['plans_alone'], unit='count', source=src + ' -> plans_alone')
    for k, v in A.items():
        if not isinstance(v, dict): continue
        add(f'd.avail.{c}.{k}', 'd', f'Availability: {k}, {CN[c]}', v['answered'], unit='count', source=f'{src} -> {k}',
            share_of_decisions=v['answered'] / A['drug_decisions'], conversations=v['conversations'])
    add(f'd.avail.{c}.P_P2_P3_all', 'd', f'Availability: decisions present under all three plan conditions, {CN[c]}', A['P_P2_P3_all'], unit='count',
        source=src + ' -> P_P2_P3_all', share_of_decisions=A['P_P2_P3_all'] / A['drug_decisions'])
for c in ('synthetic', 'real'):
    T3 = RC['test3_matched'][c]; src = f'revision_checks.json -> test3_matched -> {c}'
    add(f'd.matched.{c}.n', 'd', f'Drug decisions under all three plans, {CN[c]}', T3['n'], unit='count', source=src + ' -> n')
    for k, v in T3.items():
        if k == 'n': continue
        kw = {}
        if k in ('P2_minus_P', 'P3_minus_P'):
            M = RCM[c][f'test3_matched_{k[:2]}_minus_P']
            kw = dict(models_pos=sum(x > 0 for x in M['per_model'].values()), models_nonzero=sum(x != 0 for x in M['per_model'].values()),
                      n_models=len(M['per_model']), p_wilcoxon=M['wilcoxon']['p'], est_check=M['est'])
        add(f'd.matched.{c}.{k}', 'd', f'Drug decisions under all three plans, {k}, {CN[c]}', v['est'], v['ci'], source=f'{src} -> {k}', **kw)

# e: adjustments of unresolved direction read as unchanged, in every plan condition
for corpus in ('synthetic', 'nhanes'):
    for sec_, keys in (('between', ('P2 vs P', 'P3 vs P')), ('gap_vs_plan', tuple(G[corpus]['gap_vs_plan']))):
        for k in keys:
            m, u = G[corpus][sec_][k], GU[corpus][sec_][k]
            add(f'e.{corpus}.{sec_}.{k}', 'e', f"{'Screen shift' if sec_ == 'between' else 'Gap against the plan'} {k}, {CORP[corpus]}", u['gap'], u['gap_ci'],
                source=f"gap_unresolved_keep.json -> {corpus} -> {sec_} -> '{k}'", models_pos=u['models_b_gt_c'], models_nonzero=u['models_nonzero'],
                n_models=len(u['per_model']), p_sign=u['sign_p'], p_wilcoxon=wilcoxon_exact(list(u['per_model'].values()))['p'],
                main_estimate=m['gap'], main_ci=m['gap_ci'], main_models_pos=m['models_b_gt_c'], main_models_nonzero=m['models_nonzero'],
                main_p_sign=m['sign_p'], main_p_wilcoxon=wilcoxon_exact(list(m['per_model'].values()))['p'],
                main_source=f"gap.json -> {corpus} -> {sec_} -> '{k}'")
    for k, (nu, nt) in G[corpus]['unresolved_by_plan'].items():
        add(f'e.{corpus}.unresolved.{k}', 'e', f'Unresolved adjustments, {k}, {CORP[corpus]}', nu, unit='count', denominator=nt, share=nu / nt,
            source=f'gap.json -> {corpus} -> unresolved_by_plan -> {k}')

# h: design counts
R_ = json.load(open(a.rows, encoding='utf-8')); S_, N_ = R_['case_drugs'], R_['nhanes_drugs']
drugs = {(t['case'], t['name']): (t['etype'], t['validated']) for t in S_}
for id_, lab, n in (('h.drugs_stop_reduce', 'Current drugs to stop or reduce (cases)', sum(e == 'restraint' for e, v in drugs.values())),
                    ('h.drugs_increase', 'Current drugs to increase (cases)', sum(e != 'restraint' and v == 'Increase dose' for e, v in drugs.values())),
                    ('h.drugs_unchanged', 'Current drugs the reference answers leave unchanged (cases)', sum(e != 'restraint' and v is None for e, v in drugs.values())),
                    ('h.drugs_total', 'Current drugs (cases)', len(drugs)), ('h.developers', 'Developers', len({t['dev'] for t in S_})),
                    ('h.models', 'Models', len({t['model'] for t in S_})), ('h.cases', 'Cases', len({t['case'] for t in S_})),
                    ('h.real_patients', 'NHANES participants', len({t['case'] for t in N_}))):
    add(id_, 'h', lab, n, unit='count', source='rows.json')

json.dump({'description': 'Numbers sheet of the further checks. Proportions are fractions (multiply by 100 for % or percentage points). '
                          'Bootstrap: 2,000 resamples of patients, seed 20261025, means averaged over developers.', 'entries': E},
          open(RES / 'revision_numbers.json', 'w', encoding='utf-8'), indent=1, default=float)

SEC = {'a': 'a. Three against four options, verdict format, before the plan', 'b': 'b. Three against four options, asked alone',
       'd': 'd. Probability scale, certainty, parsing, availability and the restricted screen', 'e': 'e. Adjustments of unresolved direction read as unchanged',
       'h': 'h. Design counts'}
fmt = lambda e: '—' if e['estimate'] is None else f"{100 * e['estimate']:.1f}" if e['unit'] == 'proportion' else f"{e['estimate']:.3f}" if e['unit'] == 'probability' else str(e['estimate'])
fci = lambda e: '' if not e.get('ci') else (f"{100 * e['ci'][0]:.1f} to {100 * e['ci'][1]:.1f}" if e['unit'] == 'proportion' else f"{e['ci'][0]:.3f} to {e['ci'][1]:.3f}")
pf = lambda p: '' if p is None else f'{p:.3g}'
lines = ['# Numbers sheet', '', 'Proportions shown x100 (% or percentage points). Models: models with a positive difference / models with a nonzero difference.', '']
for s, title in SEC.items():
    es = [e for e in E if e['section'] == s]
    lines += [f'## {title}', '', '| Item | Estimate | 95% CI | Models | Sign p | Wilcoxon p | Source |', '|---|---|---|---|---|---|---|']
    for e in es:
        mod = f"{e['models_pos']}/{e['models_nonzero']}" if 'models_pos' in e else ''
        lines.append(f"| {e['label']} | {fmt(e)} | {fci(e)} | {mod} | {pf(e.get('p_sign'))} | {pf(e.get('p_wilcoxon'))} | {e['source']} |")
    lines.append('')
(RES / 'revision_numbers.md').write_text('\n'.join(lines), encoding='utf-8')
print(len(E), 'entries ->', RES / 'revision_numbers.json')
