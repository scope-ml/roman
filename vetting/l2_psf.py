"""Choose PSF or 0.4" aperture fluxes star by star for the merged light curves.

    python vetting/l2_psf.py out/m.csv out/m_b0 out/m_b1 out/m_best [--picks out/m_picks.csv] [--keep-aperture vetting/m_keep_aperture.csv] [--leak-eye vetting/m_leak_eye.csv]

A neighbour inside the aperture leaks into it by different amounts in different exposures, scattering
the aperture fluxes to one side; PSF fluxes fit the star alone. A star takes PSF fluxes and errors in
every block when its PSF scatter about a 9-point running median is under 0.7 of the aperture's in some
block and under 0.8 pooled over its blocks. PSF fluxes run about 8% above the aperture ones.

Each switched star's PSF light curve then gets l2_find.py's folded-curve test again in each block, since
a neighbour's signal passes it in the aperture: a period of at most half the block, scatter about the
folded curve at most 1.3 times the noise and the same curve in both halves when the period is under a
quarter of the block, but power of at least 0.15 and a folded peak to peak at least 8 times its
uncertainty. Those two thresholds were set by eye on the 62 dataset M fold-route stars that switch: they
keep 21 of the 24 that still vary in PSF flux and 3 of the 38 that are constant or jump between two levels.

A switched star whose Nov 29 to 30 PSF light curve (Nov 17 when it lacks one) keeps less than half the
aperture's variation, both folded at the PSF period and as the spread of its running median, carries a
neighbour's signal that leaks into the PSF fit as well; l2_cuts.py leaves it out. On 38 dataset M stars
checked by eye this flags 24 of the 25 such leaks and none of the 10 that vary themselves; --leak-eye
overrides it star by star.

A star that would switch, fails l2_cuts.py on PSF fluxes and still varies in them by eye can be kept on
aperture fluxes with --keep-aperture, a table whose star0 and star1 columns name it in the two blocks.

The inputs are l2_concat.py output with P and PE. Only the stars of --picks are considered when given,
otherwise every merged candidate. Writes {out}_b0_lc.npz and {out}_b1_lc.npz, the inputs with those
stars' F and E replaced, a boolean array psf marking them (l2_cuts.py adds the column flux from it) and
a boolean array fold with their test results (l2_cuts.py uses it in place of the candidate's fold_ok),
and {out}_psf.csv with each considered star's scatter ratios and test results.
"""
import argparse
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/lightcurves")
from astropy.timeseries import LombScargle  # noqa: E402
from l2_find import fold_stats, periodogram  # noqa: E402


def scatter(y):
    """Rms about a 9-point running median in magnitudes, and the number of points."""
    ok = np.isfinite(y) & (y > 0)
    if ok.sum() < 50:
        return np.nan, 0
    m = -2.5 * np.log10(y[ok] / np.median(y[ok]))
    r = np.clip(m - pd.Series(m).rolling(9, center=True, min_periods=4).median().to_numpy(), -1, 1)
    return float(np.sqrt(np.nanmean(r ** 2))), int(ok.sum())


def fold_test(F, mjd, min_power, min_snr):
    """l2_find.py's folded-curve test for each column of F, without its dither cells and shared periods."""
    dm = -2.5 * np.log10(np.clip(F / np.nanmedian(F, axis=0), 1e-3, None))
    run = pd.DataFrame(dm).rolling(9, center=True, min_periods=4).median().to_numpy()
    rob = 1.4826 * np.nanmedian(np.abs(dm - run), axis=0)
    dm[np.abs(dm - run) > np.maximum(5 * rob, 0.1)] = np.nan
    power, f = periodogram(mjd, dm)
    span = mjd.max() - mjd.min()
    test = (1 / f <= span / 2) & (power >= min_power) & (np.isfinite(dm).sum(axis=0) > 0.5 * len(mjd))
    snr, resid, halves = fold_stats(mjd, dm, np.where(test, 1 / f, np.nan))
    return test & (snr >= min_snr) & (resid <= 1.3) & ((1 / f > span / 4) | (halves >= 0.7))


def amplitudes(t, m, period):
    """Peak to peak of the 12-bin folded median at period and of the 9-point running median (1 to 99%)."""
    ok = np.isfinite(m)
    ph = (t[ok] / period) % 1
    k = np.minimum((ph * 12).astype(int), 11)
    med = [np.median(m[ok][k == i]) for i in range(12) if (k == i).sum() >= 5]
    run = pd.Series(m[ok]).rolling(9, center=True, min_periods=4).median()
    fold = max(med) - min(med) if len(med) >= 8 else np.nan
    return fold, np.nanpercentile(run, 99) - np.nanpercentile(run, 1)


def leak_test(F, P, mjd, max_ratio):
    """True when the PSF light curve keeps less than max_ratio of the aperture's variation, both folded at the
    PSF period and as the spread of its running median: a neighbour's signal leaking into the PSF fit."""
    ok = np.isfinite(F) & (F > 0) & np.isfinite(P) & (P > 0)
    if ok.sum() < 50:
        return False
    t = mjd[ok]
    ma, mp = (-2.5 * np.log10(y[ok] / np.median(y[ok])) for y in (F, P))
    span = t.max() - t.min()
    fr, pw = LombScargle(t, mp).autopower(minimum_frequency=2 / span, maximum_frequency=60, samples_per_peak=5)
    period = 1 / fr[np.argmax(pw)]
    (fa, ra), (fp, rp) = amplitudes(t, ma, period), amplitudes(t, mp, period)
    return bool(fp < max_ratio * fa and rp < max_ratio * ra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("merged")
    ap.add_argument("prefix0")
    ap.add_argument("prefix1")
    ap.add_argument("out")
    ap.add_argument("--picks", help="l2_cuts.py output; only its stars are considered")
    ap.add_argument("--keep-aperture", help="table with star0 and star1 of stars that keep aperture fluxes")
    ap.add_argument("--leak-ratio", type=float, default=0.5, help="PSF over aperture variation below which the signal is a neighbour's")
    ap.add_argument("--leak-eye", help="table with star0, star1 and leak (True or False) overriding the leak test by eye")
    ap.add_argument("--block-ratio", type=float, default=0.7)
    ap.add_argument("--pooled-ratio", type=float, default=0.8)
    ap.add_argument("--fold-power", type=float, default=0.15, help="Lomb-Scargle power for the PSF folded-curve test")
    ap.add_argument("--fold-snr", type=float, default=8.0, help="folded peak to peak over its scatter, PSF test")
    a = ap.parse_args()
    stars = pd.read_csv(a.picks or a.merged)
    blocks = [dict(np.load(f"{p}_lc.npz")) for p in (a.prefix0, a.prefix1)]
    keep = set()
    if a.keep_aperture:
        keep = {(int(x.star0), int(x.star1)) for x in pd.read_csv(a.keep_aperture).itertuples()}
    rows = []
    for r in stars.itertuples():
        out = dict(ra=r.ra, dec=r.dec, star0=int(r.star0), star1=int(r.star1))
        num = den = 0.0
        ratios = []
        for k, b in enumerate(blocks):
            s = int(getattr(r, f"star{k}"))
            if s < 0:
                continue
            (ra_, na), (rp, npp) = scatter(b["F"][:, s]), scatter(b["P"][:, s])
            if np.isfinite(ra_) and np.isfinite(rp) and ra_ > 0:
                out[f"ratio{k}"] = round(rp / ra_, 3)
                ratios.append(rp / ra_)
                num, den = num + npp * rp ** 2, den + na * ra_ ** 2
        out["pooled"] = round(np.sqrt(num / den), 3) if den > 0 else np.nan
        out["psf"] = bool(ratios) and min(ratios) < a.block_ratio and out["pooled"] < a.pooled_ratio
        if (out["star0"], out["star1"]) in keep:
            out["psf"] = False
        rows.append(out)
    t = pd.DataFrame(rows)
    t["fold_psf"] = False
    # The leak test runs on Nov 29 to 30 when the star has it: longer, and free of Nov 17's dither offsets
    t["leak"] = False
    for i in t.index[t.psf]:
        k = 1 if t.at[i, "star1"] >= 0 else 0
        s, b = int(t.at[i, f"star{k}"]), blocks[k]
        t.at[i, "leak"] = leak_test(b["F"][:, s], b["P"][:, s], b["mjd"], a.leak_ratio)
    if a.leak_eye:
        eye = {(int(x.star0), int(x.star1)): str(x.leak) == "True" for x in pd.read_csv(a.leak_eye).itertuples()}
        t["leak"] = [eye.get((s0, s1), v) for s0, s1, v in zip(t.star0, t.star1, t.leak)]
    for k, b in enumerate(blocks):
        cols = t.loc[t.psf & (t[f"star{k}"] >= 0), f"star{k}"].astype(int).to_numpy()
        psf, fold, leak = (np.zeros(b["F"].shape[1], bool) for _ in range(3))
        psf[cols] = True
        leak[t.loc[t.leak & (t[f"star{k}"] >= 0), f"star{k}"].astype(int).to_numpy()] = True
        fold[cols] = fold_test(b["P"][:, cols], b["mjd"], a.fold_power, a.fold_snr)
        t.loc[t[f"star{k}"] >= 0, "fold_psf"] |= fold[t.loc[t[f"star{k}"] >= 0, f"star{k}"].astype(int)]
        F, E = b["F"].copy(), b["E"].copy()
        F[:, cols], E[:, cols] = b["P"][:, cols], b["PE"][:, cols]
        np.savez(f"{a.out}_b{k}_lc.npz", F=F, E=E, D=b["D"], mjd=b["mjd"], psf=psf, fold=fold, leak=leak)
    t.to_csv(f"{a.out}_psf.csv", index=False)
    print(f"{int(t.psf.sum())} of {len(t)} stars take PSF fluxes; {int(t.fold_psf.sum())} of them pass the folded-curve test; "
          f"{int(t.leak.sum())} carry a neighbour's signal")


if __name__ == "__main__":
    main()
