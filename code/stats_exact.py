"""Exact two-sided Wilcoxon signed-rank test over models, by full enumeration of the 2^n sign assignments.
Zero differences are dropped; tied absolute values get average ranks. Used by revision_checks.py and revision_numbers.py."""
import numpy as np


def ranks_avg(a):
    order = np.argsort(a, kind='mergesort'); r = np.empty(len(a)); i = 0
    s = a[order]
    while i < len(a):
        j = i
        while j + 1 < len(a) and s[j + 1] == s[i]: j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return r


def wilcoxon_exact(values):
    """values: per-model differences. Returns dict(n, w_plus, p) with p two-sided and exact."""
    d = np.array([v for v in values if v == v and v != 0], float)
    n = len(d)
    if n == 0: return {'n': 0, 'w_plus': 0.0, 'p': 1.0}
    r = ranks_avg(np.abs(d)); w = float(r[d > 0].sum()); mu = r.sum() / 2
    signs = (np.arange(2 ** n)[:, None] >> np.arange(n)[None, :]) & 1   # every assignment of signs
    W = signs @ r
    p = float(np.mean(np.abs(W - mu) >= abs(w - mu) - 1e-9))
    return {'n': n, 'w_plus': w, 'p': min(1.0, p)}


if __name__ == '__main__':
    # checks against known exact values: all 16 positive -> p = 2/2^16; symmetric data -> p = 1
    assert abs(wilcoxon_exact(range(1, 17))['p'] - 2 / 2 ** 16) < 1e-15
    assert wilcoxon_exact([1, -1, 2, -2])['p'] == 1.0
    print('ok')
