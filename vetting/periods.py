"""Refine a single-sine Lomb-Scargle period and tell whether the star is more likely an eclipsing binary at
twice it or a star varying at it.

refine() works on the block with the most points, after dropping points over 4 sigma from a 9-point
running median (pixel flips) and a linear trend. It fits 3 harmonics near the single-sine period P1
and, when the block covers at least 1.4 cycles of 2 P1, 6 harmonics near 2 P1, then returns a shape:

- unequal: alternate minima at 2 P1 differ, both by an F-test of the odd harmonics of 2 P1 (p < 1e-4,
  odd part at least 0.2 of the curve) and by the mean magnitudes within 0.04 in phase of the two minima
  (at least 5 sigma and 0.3 of the deeper depth); an eclipsing binary at 2 P1.
- eclipse: harmonics significant (F-test p < 1e-4) and the star fainter than its mid level for at most
  0.4 of the cycle, so narrow minima; most likely an eclipsing binary at 2 P1.
- sawtooth: harmonics significant and the star brightening for at most 0.35 of the cycle, as
  pulsating stars do; the period is P1.
- sine: none of these; the period is P1, or 2 P1 for an eclipsing binary.

Fewer than 1.4 cycles, or one test alone, let slow trends and stars that jump between two flux levels
pass as unequal minima.
"""
import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle
from scipy.stats import f as fdist


def clean(t, d):
    sm = pd.Series(d).rolling(9, center=True, min_periods=4).median().to_numpy()
    res = d - sm
    sig = 1.4826 * np.nanmedian(np.abs(res))
    ok = np.isfinite(res) & (np.abs(res) < 4 * sig)
    t, d = t[ok], d[ok]
    return t, d - np.polyval(np.polyfit(t - t.mean(), d, 1), t - t.mean())


def best_near(t, d, p, nterms=3, width=0.15):
    """Best period within a fraction width of p for an nterms-harmonic Lomb-Scargle periodogram."""
    span = t.max() - t.min()
    f = np.arange((1 - width) / p, (1 + width) / p, 0.005 / span)
    pw = LombScargle(t, d, nterms=nterms).power(f)
    return 1 / f[np.argmax(pw)]


def design(t, p, ks):
    x = 2 * np.pi * t / p
    return np.column_stack([np.ones_like(t)] + [g(k * x) for k in ks for g in (np.cos, np.sin)])


def fit(t, d, p, ks):
    X = design(t, p, ks)
    c, *_ = np.linalg.lstsq(X, d, rcond=None)
    return c, float(((d - X @ c) ** 2).sum()), X.shape[1]


def ftest(t, d, p, ks_small, ks_big):
    """p-value for adding the harmonics in ks_big but not ks_small."""
    _, r0, n0 = fit(t, d, p, ks_small)
    _, r1, n1 = fit(t, d, p, ks_big)
    dof = len(t) - n1
    return float(fdist.sf(((r0 - r1) / (n1 - n0)) / (r1 / dof), n1 - n0, dof))


def odd_even(t, d, p2, n=4):
    """F-test p-value of the odd harmonics of p2 over the even ones, and the odd part's share of the curve."""
    ks = list(range(1, 2 * n + 1))
    pv = ftest(t, d, p2, ks[1::2], ks)
    c, _, _ = fit(t, d, p2, ks)
    X = design(np.linspace(0, p2, 400, endpoint=False), p2, ks)
    odd = X[:, 1:] @ np.where(np.repeat(np.array(ks) % 2 == 1, 2), c[1:], 0)
    return pv, float(np.ptp(odd) / np.ptp(X @ c))


def minima_depths(t, d, p2, n=8, w=0.04):
    """Difference of the mean magnitudes within w in phase of the two minima of the fold at p2, over its
    error and over the deeper minimum's depth below the median."""
    ks = list(range(1, n + 1))
    c, _, _ = fit(t, d, p2, ks)
    ph = np.linspace(0, 1, 800, endpoint=False)
    m = design(ph * p2, p2, ks) @ c
    a = ph[np.argmax(m)]
    far = np.abs(((ph - a + 0.5) % 1) - 0.5) > 0.35
    b = ph[far][np.argmax(m[far])]
    pt = (t / p2) % 1
    ya, yb = (d[np.abs(((pt - x + 0.5) % 1) - 0.5) < w] for x in (a, b))
    if len(ya) < 5 or len(yb) < 5:
        return np.nan, np.nan
    sa, sb = (1.4826 * np.median(np.abs(y - np.median(y))) for y in (ya, yb))
    diff = abs(np.mean(ya) - np.mean(yb))
    deep = max(np.mean(ya), np.mean(yb)) - np.median(d)
    return float(diff / np.hypot(sa / np.sqrt(len(ya)), sb / np.sqrt(len(yb)))), float(diff / deep) if deep > 0 else np.nan


def shape(t, d, p, n=3):
    """F-test p-value of harmonics 2..n over a sine, the share of the cycle spent fainter than the mid
    level, and the share spent brightening where the slope exceeds a tenth of its largest value."""
    ks = list(range(1, n + 1))
    pv = ftest(t, d, p, [1], ks)
    c, _, _ = fit(t, d, p, ks)
    m = design(np.linspace(0, p, 400, endpoint=False), p, ks) @ c
    faint = float(np.mean(m > (m.max() + m.min()) / 2))
    slope = np.gradient(np.r_[m[-1], m, m[0]])[1:-1]
    steep = np.abs(slope) > 0.1 * np.abs(slope).max()
    return pv, faint, float(np.mean(slope[steep] < 0))


def refine(T, D, p0, p_harm=1e-4, oe_frac=0.2, z_min=5.0, min_frac=0.3, faint_max=0.4, rise_max=0.35):
    """(period, shape, stats) for a star of single-sine period p0 with blocks of times T and magnitudes D.
    The period is 2 P1 for unequal and eclipse, P1 otherwise; stats holds p1 and the test values."""
    t, d = max((clean(t, d) for t, d in zip(T, D)), key=lambda b: len(b[0]))
    span = t.max() - t.min()
    p1 = best_near(t, d, p0)
    st = dict(p1=p1)
    if span >= 1.4 * 2 * p1:
        p2 = st["p2"] = best_near(t, d, 2 * p1, nterms=6, width=0.06)
        st["p_oe"], st["oe_frac"] = odd_even(t, d, p2)
        st["z_min"], st["min_frac"] = minima_depths(t, d, p2)
        if st["p_oe"] < p_harm and st["oe_frac"] >= oe_frac and st["z_min"] >= z_min and st["min_frac"] >= min_frac:
            return p2, "unequal", st
    st["p_harm"], st["faint"], st["rise"] = shape(t, d, p1)
    if st["p_harm"] < p_harm and st["faint"] <= faint_max:
        return st.get("p2", 2 * p1), "eclipse", st
    if st["p_harm"] < p_harm and st["rise"] <= rise_max:
        return p1, "sawtooth", st
    return p1, "sine", st


def describe(amp, period, kind, where):
    """The first sentence of a description for refine()'s result."""
    if kind == "unequal":
        return (f"Varies by {amp:.2f} mag peak to peak, an eclipsing binary candidate with period {period:.4f} d whose "
                f"alternate minima differ in depth (light curve on {where}).")
    if kind == "eclipse":
        return (f"Varies by {amp:.2f} mag peak to peak with narrow minima every {period / 2:.4f} d, an eclipsing "
                f"binary candidate with period {period:.4f} d, or {period / 2:.4f} d if only one eclipse per orbit shows "
                f"(light curve on {where}).")
    if kind == "sawtooth":
        return (f"Varies by {amp:.2f} mag peak to peak with period {period:.4f} d, brightening faster than it fades as "
                f"pulsating stars do (light curve on {where}).")
    return (f"Varies by {amp:.2f} mag peak to peak with period {period:.4f} d, or {2 * period:.4f} d if it is an "
            f"eclipsing binary (light curve on {where}).")
