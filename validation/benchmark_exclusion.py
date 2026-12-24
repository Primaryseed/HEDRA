"""Experimental table only. Pass a regression.py reference archive as argument."""
import sys
from timeit import repeat
import numpy as np
from scipy.integrate import cumulative_trapezoid, quad
from hedra import config, halo_statistics as hs

gamma = config.UNIT_HALO_PARAMS['gamma']
p = 3 - gamma
dx = 0.002
start = 0.5


def series(x):
    t = x*x
    return x**p * (1/p + t*(-1/(6*(p+2)) + t*(1/(120*(p+4))
                     + t*(-1/(5040*(p+6)) + t/(362880*(p+8))))))


def build():
    x = np.arange(250, 150001) * dx
    y = x**(1-gamma) * np.sin(x)
    return series(start) + cumulative_trapezoid(y, x, initial=0)


def fixed(k, radii, amp, table):
    x = k[:, None] * radii[None, :]
    assert x.max() <= 300
    u = np.maximum((x-start)/dx, 0)
    i = np.minimum(u.astype(int), len(table)-2)
    v = table[i] + (u-i)*(table[i+1]-table[i])
    small = x < start
    v[small] = series(x[small])
    return (4*np.pi*amp*config.UNIT_HALO_PARAMS['r_t']**gamma
            * k[:, None]**(-p) * v)


def ms(fn):
    return np.median(repeat(fn, number=5, repeat=9))*200


if __name__ == '__main__':
    a = np.load(sys.argv[1])
    table = build()
    print('build ms, bytes', ms(build), table.nbytes)
    amp = a['hh/A_hh']
    k = a['hh/k']
    r = a['hh/R_ex']
    grid = a['0.5/mm/ingredients/R_vir'] * 3  # catalog factor 2 at z=0.5
    i, j = np.triu_indices(len(grid))
    for label, ks, rs in [('single', k, r[:1]), ('six', k, r),
                          ('pairs', config.K_HM, grid[i]+grid[j])]:
        old = lambda: hs.compute_I_xi(ks, rs, amp)
        new = lambda: fixed(ks, rs, amp, table)
        x = (ks[:, None]*rs).ravel()
        idx = np.argsort(x)[np.linspace(0, x.size-1, 1000).astype(int)]
        ref = np.array([quad(lambda t: t**(1-gamma)*np.sin(t), 0, v,
                       epsabs=1e-14, epsrel=1e-12, limit=300)[0] for v in x[idx]])
        scale = 4*np.pi*amp*config.UNIT_HALO_PARAMS['r_t']**gamma
        print(label, 'max kR', x.max())
        for fn in old, new:
            result = fn()
            ratio = (result*ks[:, None]**p/scale).ravel()[idx]/ref
            print('ms, median and max relative error', ms(fn),
                  *np.percentile(abs(ratio-1), [50, 100]))
    for fn in (lambda: np.stack([hs.compute_I_xi(k, v, amp)[:, 0] for v in r]),
               lambda: fixed(k, r, amp, table).T):
        print('six Phh corrections ms', ms(fn))
        delta = a['hh/b_sq'][:, None]*(a['hh/P_hat']-fn()) - a['hh/Phh']
        print('max absolute Phh shift', abs(delta).max())
