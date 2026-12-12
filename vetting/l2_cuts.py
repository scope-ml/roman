"""Apply the posting cuts to merged candidates and write one description per star.

    python vetting/l2_cuts.py out/m.csv out/m_b0 out/m_b1 out/m_picks.csv --labels "Nov 17" "Nov 29 to 30"

The second prefix is the block with the better photometry. Cuts, set on dataset M candidates
labelled by eye (they keep 41 of 44 real variables and 2 of 31 artifacts): smoothed amplitude at
least 5 times the point-to-point noise; at least 80% of that amplitude outside the first 1.5 h of
each block, or the amplitude outside them alone at least --late-snr (5) times the noise, so that a
star varying through a block keeps its extremes near the block's start, though a dip deepest in the
first 1.5 h keeps the 80% test; periodogram power >= 0.3 or amplitude >= 0.1 mag; power >= 0.3
when only the first block flags a star that the second also covers; no flare peak in the first
1.5 h of a block. On dataset M the --late-snr test adds 203 stars, 125 of them in OGLE-IV or Gaia;
of 23 stars it and l2_blend.py's --coherent added, checked by eye, 22 vary.

A star that fails these is still kept on a periodic route: Lomb-Scargle power >= 0.4 in the
second block alone at a period giving at least two cycles in that block, power >= 0.3 in both
blocks together, amplitude at least 3 times the noise and the same test of the first 1.5 h.
In dataset M this route adds 1,442 stars, mostly F146 21 to 22 with amplitudes near 0.07 mag; of
46 checked by eye, 45 vary at that period, and 65 of the 68 that Atal Agrawal's period search
also found have his period within 2% (two more at half or twice it).
A star that still fails is kept on a fold route if l2_find.py's folded-curve test passed in either
block and passes the same test of the first 1.5 h of each block; it is described by the
period of that test, refined by periods.refine(), which also tells an eclipsing binary at twice that
period from a star varying at it (column shape). In dataset M this route adds 422 stars; of a random
40, by eye, 27 clearly vary at that period, 10 probably do and 3 jump between two flux levels. A
star with a brighter one within 0.5" says so in its description. Light curves from l2_psf.py say which
stars carry PSF fluxes (column flux) and which carry a neighbour's signal, which are left out.
Writes the post_l2.py table: ra, dec, star0, star1, cls, known, mag, period, amp, depth, kind, shape, flux.
"""
import argparse
import sys

import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from periods import describe, refine  # noqa: E402


def minima(t, sm, depth, sign):
    """Times of the extreme of each excursion beyond half the depth, excursions split by gaps over 0.02 d."""
    lo = np.nonzero(sign * sm > 0.5 * depth)[0]
    if not len(lo):
        return []
    groups = np.split(lo, np.nonzero(np.diff(t[lo]) > 0.02)[0] + 1)
    return [float(t[g[np.nanargmax(sign * sm[g])]]) for g in groups if len(g) >= 5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("merged")
    ap.add_argument("prefix0")
    ap.add_argument("prefix1")
    ap.add_argument("out")
    ap.add_argument("--labels", nargs=2, default=["block 1", "block 2"], help="dates of the two blocks for the text")
    ap.add_argument("--note", default="Selected by automated cuts and not inspected individually.",
                    help="sentence appended to every description, e.g. the precision of a sample checked by eye")
    ap.add_argument("--periodic-power", type=float, default=0.4,
                    help="second-block Lomb-Scargle power for the periodic route; 0 turns the route off")
    ap.add_argument("--periodic-snr", type=float, default=3.0, help="amplitude over noise for the periodic route")
    ap.add_argument("--late-snr", type=float, default=5.0,
                    help="amplitude outside the first 1.5 h of each block, over the noise, that passes the early-variation test")
    ap.add_argument("--periodic-note", default="Selected by a periodicity test and not inspected individually.",
                    help="sentence appended to descriptions of stars kept by the periodic route")
    ap.add_argument("--fold-note", default="Selected by a folded-light-curve test and not inspected individually.",
                    help="sentence appended to descriptions of stars kept by the fold route")
    ap.add_argument("--no-fold", action="store_true", help="turn the fold route off")
    ap.add_argument("--no-refine", action="store_true", help="describe fold-route stars by their single-sine period")
    a = ap.parse_args()
    dates = a.labels
    u = pd.read_csv(a.merged)
    blocks = []
    for p in (a.prefix0, a.prefix1):
        z = np.load(f"{p}_lc.npz")
        none = np.zeros(z["F"].shape[1], bool)
        blocks.append(dict(F=z["F"], mjd=z["mjd"], psf=z["psf"] if "psf" in z.files else none,
                           fold=z["fold"] if "fold" in z.files else none, leak=z["leak"] if "leak" in z.files else none))
    starts = [b["mjd"][0] for b in blocks]
    rows = []
    for r in u.itertuples():
        T, D, cover, psf, fold_psf, leak = [], [], [], False, False, False
        for k, b in enumerate(blocks):
            s = int(getattr(r, f"star{k}"))
            if s < 0:
                continue
            psf |= bool(b["psf"][s])
            fold_psf |= bool(b["fold"][s])
            leak |= bool(b["leak"][s])
            f, m = b["F"][:, s], b["mjd"]
            ok = np.isfinite(f) & (f > 0)
            if ok.sum() < 50:
                continue
            T.append(m[ok])
            D.append(-2.5 * np.log10(f[ok] / np.nanmedian(f[ok])))
            cover.append(k)
        if not T or leak:
            continue
        t, d = np.concatenate(T), np.concatenate(D)
        fr, pw = LombScargle(t, d).autopower(minimum_frequency=1.0, maximum_frequency=60, samples_per_peak=10)
        i = int(np.argmax(pw))
        period, power = 1 / fr[i], float(pw[i])
        sm = np.concatenate([pd.Series(x).rolling(9, center=True, min_periods=4).median().to_numpy() for x in D])
        amp = np.nanpercentile(sm, 99) - np.nanpercentile(sm, 1)
        late = np.ones(len(t), bool)
        for s0 in starts:
            late &= ~((t >= s0) & (t < s0 + 1.5 / 24))
        aml = np.nanpercentile(sm[late], 99) - np.nanpercentile(sm[late], 1)
        noise = np.median([1.4826 * np.nanmedian(np.abs(np.diff(x))) / np.sqrt(2) for x in D])
        snr = amp / noise
        late_ok = (aml >= 0.8 * amp) | (aml >= a.late_snr * noise)
        # A dip deepest at a block's start is mostly the photometry settling, so it keeps the 80% test
        tdeep = t[np.nanargmax(sm)]
        if r.kind == "dip" and any(s0 <= tdeep < s0 + 1.5 / 24 for s0 in starts):
            late_ok = aml >= 0.8 * amp
        flagged1 = "1" in r.kinds
        ok = (snr >= 5) & late_ok & ((power >= 0.3) | (amp >= 0.1))
        if 1 in cover and not flagged1:
            ok &= power >= 0.3
        depth = np.nanmax(sm)
        flare = -np.nanmin(sm)
        if r.kind == "flare":
            tpk = t[np.nanargmin(sm)]
            ok &= not any(s0 <= tpk < s0 + 1.5 / 24 for s0 in starts)
        route = "cuts" if ok else ""
        if not ok and a.periodic_power > 0 and 1 in cover and r.kind != "flare":
            t1, d1 = T[cover.index(1)], D[cover.index(1)]
            f1, w1 = LombScargle(t1, d1).autopower(minimum_frequency=1.0, maximum_frequency=60, samples_per_peak=10)
            j = int(np.argmax(w1))
            if (w1[j] >= a.periodic_power and 1 / f1[j] <= (t1.max() - t1.min()) / 2 and power >= 0.3
                    and snr >= a.periodic_snr and late_ok):
                ok, route = True, "periodic"
                period, power = 1 / f1[j], float(w1[j])
        # A star on PSF fluxes passes the folded-curve test on those, not on the aperture fluxes
        fold_ok = fold_psf if psf else str(getattr(r, "fold_ok", "")) == "True"
        if not ok and not a.no_fold and fold_ok and r.kind != "flare" and late_ok:
            ok, route = True, "fold"
            period, power = float(r.ls_period), float(r.ls_power)
        if not ok:
            continue
        # A star kept for its period is described by it
        kind = "var" if route in ("periodic", "fold") else r.kind
        where = " and ".join(dates[k] for k in cover)
        ktype = str(r.known_type) if isinstance(r.known, str) and r.known else ""
        pulsator = any(x in ktype.lower() for x in ("rrlyr", "cep", "dsct", "rr", "lpv"))
        shape = ""
        if route == "fold" and not pulsator and not a.no_refine:
            period, shape, _ = refine(T, D, period)
        if ktype and kind != "var":
            # A catalogued variable's dip or rise is part of its known variability, not a separate event
            ext = f"fades by up to {depth:.2f} mag" if kind == "dip" else f"brightens by up to {flare:.2f} mag"
            cls = f"Varies by {amp:.2f} mag peak to peak; it {ext} from its median (light curve on {where})."
        elif kind == "flare":
            cls = (f"Brightens by {flare:.2f} mag with its peak at MJD {t[np.nanargmin(sm)]:.3f}, a flare candidate "
                   f"(light curve on {where}).")
        elif kind == "dip":
            mins = minima(t, sm, depth, 1)
            gaps = np.diff(mins)
            gaps = gaps[gaps < 0.9]
            if len(gaps) >= 2:
                gap = np.median(gaps)
                cls = (f"Dips up to {depth:.2f} mag deep, {len(mins)} minima, consecutive ones spaced by a median {gap:.4f} d, an "
                       f"eclipsing binary candidate (light curve on {where}).")
            elif mins:
                cls = (f"Dips up to {depth:.2f} mag deep with minima at MJD {', '.join(f'{x:.3f}' for x in mins)}, an "
                       f"eclipse candidate (light curve on {where}).")
            else:
                cls = f"Dips up to {depth:.2f} mag deep, an eclipse candidate (light curve on {where})."
        elif shape:
            cls = describe(amp, period, shape, where)
        elif period > 0.9:
            cls = f"Varies by {amp:.2f} mag peak to peak on time scales longer than about a day (light curve on {where})."
        elif pulsator:
            cls = (f"Varies by {amp:.2f} mag peak to peak; the strongest Lomb-Scargle peak is at {period:.4f} d (light "
                   f"curve on {where}).")
        else:
            cls = (f"Varies by {amp:.2f} mag peak to peak; the strongest Lomb-Scargle peak is at {period:.4f} d, so the "
                   f"period is {period:.4f} d or, for an eclipsing binary, {2 * period:.4f} d (light curve on {where}).")
        if getattr(r, "crowd", 0) >= 1:
            cls += ' A brighter star lies within 0.5".' if psf else ' A brighter star lies within 0.5" and shares the aperture.'
        cls += " " + {"periodic": a.periodic_note, "fold": a.fold_note}.get(route, a.note)
        known = ""
        if isinstance(r.known, str) and r.known:
            ids, types = r.known.split(";"), str(r.known_type).split(";")
            parts = [f"{a} ({b.strip()})" for a, b in zip(ids, types)]
            known = ", ".join(parts)
            if np.isfinite(r.known_period):
                known += f", catalogue period {r.known_period:.5g} d"
        rows.append(dict(ra=r.ra, dec=r.dec, star0=int(r.star0) if 0 in cover else -1,
                         star1=int(r.star1) if 1 in cover else -1, cls=cls, known=known, mag=r.mag,
                         period=round(period, 6) if kind == "var" and period <= 0.9 else "",
                         amp=round(amp, 4) if kind != "dip" else "", depth=round(depth, 4) if kind == "dip" else "",
                         kind=kind, kinds=r.kinds, snr=round(snr, 1), power=round(power, 3), route=route, shape=shape,
                         flux="psf" if psf else "aperture"))
    o = pd.DataFrame(rows)
    o.to_csv(a.out, index=False)
    print(len(u), "merged,", len(o), "pass;", o.route.value_counts().to_dict(), ";", o.kind.value_counts().to_dict(), ";",
          (o.known != "").sum(), "known")


if __name__ == "__main__":
    main()
