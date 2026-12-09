"""Apply the posting cuts to merged candidates and write one description per star.

    python vetting/l2_cuts.py out/m.csv out/m_b0 out/m_b1 out/m_picks.csv --labels "Nov 17" "Nov 29 to 30"

The second prefix is the block with the better photometry. Cuts, set on dataset M candidates
labelled by eye (they keep 41 of 44 real variables and 2 of 31 artifacts): smoothed amplitude at
least 5 times the point-to-point noise; at least 80% of that amplitude outside the first 1.5 h of
each block; periodogram power >= 0.3 or amplitude >= 0.1 mag; power >= 0.3 when only the first
block flags a star that the second also covers; no flare peak in the first 1.5 h of a block.
Writes the post_l2.py table: ra, dec, star0, star1, cls, known, mag, period, amp, depth, kind.
"""
import argparse

import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle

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
    a = ap.parse_args()
    dates = a.labels
    u = pd.read_csv(a.merged)
    blocks = []
    for p in (a.prefix0, a.prefix1):
        z = np.load(f"{p}_lc.npz")
        blocks.append(dict(F=z["F"], mjd=z["mjd"]))
    starts = [b["mjd"][0] for b in blocks]
    rows = []
    for r in u.itertuples():
        T, D, cover = [], [], []
        for k, b in enumerate(blocks):
            s = int(getattr(r, f"star{k}"))
            if s < 0:
                continue
            f, m = b["F"][:, s], b["mjd"]
            ok = np.isfinite(f) & (f > 0)
            if ok.sum() < 50:
                continue
            T.append(m[ok])
            D.append(-2.5 * np.log10(f[ok] / np.nanmedian(f[ok])))
            cover.append(k)
        if not T:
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
        flagged1 = "1" in r.kinds
        ok = (snr >= 5) & (aml >= 0.8 * amp) & ((power >= 0.3) | (amp >= 0.1))
        if 1 in cover and not flagged1:
            ok &= power >= 0.3
        depth = np.nanmax(sm)
        flare = -np.nanmin(sm)
        if r.kind == "flare":
            tpk = t[np.nanargmin(sm)]
            ok &= not any(s0 <= tpk < s0 + 1.5 / 24 for s0 in starts)
        if not ok:
            continue
        where = " and ".join(dates[k] for k in cover)
        ktype = str(r.known_type) if isinstance(r.known, str) and r.known else ""
        pulsator = any(x in ktype.lower() for x in ("rrlyr", "cep", "dsct", "rr", "lpv"))
        if ktype and r.kind != "var":
            # A catalogued variable's dip or rise is part of its known variability, not a separate event
            ext = f"fades by up to {depth:.2f} mag" if r.kind == "dip" else f"brightens by up to {flare:.2f} mag"
            cls = f"Varies by {amp:.2f} mag peak to peak; it {ext} from its median (light curve on {where})."
        elif r.kind == "flare":
            cls = (f"Brightens by {flare:.2f} mag with its peak at MJD {t[np.nanargmin(sm)]:.3f}, a flare candidate "
                   f"(light curve on {where}).")
        elif r.kind == "dip":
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
        elif period > 0.9:
            cls = f"Varies by {amp:.2f} mag peak to peak on time scales longer than about a day (light curve on {where})."
        elif pulsator:
            cls = (f"Varies by {amp:.2f} mag peak to peak; the strongest Lomb-Scargle peak is at {period:.4f} d (light "
                   f"curve on {where}).")
        else:
            cls = (f"Varies by {amp:.2f} mag peak to peak; the strongest Lomb-Scargle peak is at {period:.4f} d, so the "
                   f"period is {period:.4f} d or, for an eclipsing binary, {2 * period:.4f} d (light curve on {where}).")
        cls += " " + a.note
        known = ""
        if isinstance(r.known, str) and r.known:
            ids, types = r.known.split(";"), str(r.known_type).split(";")
            parts = [f"{a} ({b.strip()})" for a, b in zip(ids, types)]
            known = ", ".join(parts)
            if np.isfinite(r.known_period):
                known += f", catalogue period {r.known_period:.5g} d"
        rows.append(dict(ra=r.ra, dec=r.dec, star0=int(r.star0) if 0 in cover else -1,
                         star1=int(r.star1) if 1 in cover else -1, cls=cls, known=known, mag=r.mag,
                         period=round(period, 6) if r.kind == "var" and period <= 0.9 else "",
                         amp=round(amp, 4) if r.kind != "dip" else "", depth=round(depth, 4) if r.kind == "dip" else "",
                         kind=r.kind, kinds=r.kinds, snr=round(snr, 1), power=round(power, 3)))
    o = pd.DataFrame(rows)
    o.to_csv(a.out, index=False)
    print(len(u), "merged,", len(o), "pass;", o.kind.value_counts().to_dict(), ";", (o.known != "").sum(), "known")


if __name__ == "__main__":
    main()
