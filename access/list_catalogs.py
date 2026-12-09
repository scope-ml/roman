"""List the per-visit L3 skycell catalogs, or the L2 exposure catalogs, of Roman programs.

    python access/list_catalogs.py m_l3.tsv 1018 --full 8 --full-out m_full.txt
    python access/list_catalogs.py kepler_l3.tsv 1043 1007 --full 8 --full-out kepler_full.txt
    python access/list_catalogs.py j_l3.tsv 1054 --window 61298.8 61299.2 --window 61312.7 61313.3
    python access/list_catalogs.py m_l2.tsv 1018 --level 2 --filter f146 --full-out m_dets.txt

Writes one tab-separated row per catalog, no header: obs_id, t_min, t_max, s_ra, s_dec (MJD;
degrees, the WFI pointing). An obs_id reads r0<program>_p_v<visit>_<skycell>_<filter>, and the
catalog file is <obs_id>_cat.parquet. --full N lists the skycells with at most N fewer catalogs
than the best-covered one, best first, for fetch_slim.py.

With --level 2 a row is one exposure of one detector, r0<program><plan><pass><segment><observation>
<visit>_<exposure>_wfi<NN>_<filter>, and --full-out receives the detectors ordered by their
distance from the field centre (or --centre), for fetch_slim.py.
"""
import argparse
import collections
import pathlib
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mast import tap_rows  # noqa: E402


def summarize_l2(t, args):
    """Exposure and detector counts, and the detectors nearest the centre first."""
    det = np.array([str(o).split("_")[2] for o in t["obs_id"]])
    exps = {str(o).rsplit("_", 2)[0] for o in t["obs_id"]}
    ra, dec = np.asarray(t["s_ra"], float), np.asarray(t["s_dec"], float)
    ra0, dec0 = args.centre if args.centre else (np.median(ra), np.median(dec))
    sep = np.hypot((ra - ra0) * np.cos(np.radians(dec0)), dec - dec0) * 60
    order = sorted(set(det), key=lambda d: np.median(sep[det == d]))
    print(f"{len(t)} catalogs, {len(exps)} exposures, {len(order)} detectors, "
          f"MJD {min(t['t_min']):.3f} to {max(t['t_min']):.3f}")
    print("detectors by distance from the centre (arcmin):",
          ", ".join(f"{d} {np.median(sep[det == d]):.1f}" for d in order))
    line = " ".join(order) + "\n"
    if args.full_out:
        args.full_out.write_text(line)
    else:
        print(line, end="")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("programs", type=int, nargs="+")
    ap.add_argument("--filter", help="one filter only, e.g. f146")
    ap.add_argument("--window", type=float, nargs=2, action="append", metavar=("T0", "T1"),
                    help="keep visits starting in this MJD range; repeatable")
    ap.add_argument("--full", type=int, help="list skycells within this many catalogs of the best covered")
    ap.add_argument("--full-out", type=pathlib.Path, help="file for the --full skycell list (default: print)")
    ap.add_argument("--level", type=int, choices=(2, 3), default=3)
    ap.add_argument("--centre", type=float, nargs=2, metavar=("RA", "DEC"), help="field centre for the L2 detector order")
    args = ap.parse_args()

    # The obs_id prefix selects a program even where CAOM's proposal_id is blank (early September).
    pattern = "r0{p}_p_v%" if args.level == 3 else "r0{p}%"
    progs = " OR ".join("obs_id LIKE '" + pattern.format(p=p) + "'" for p in args.programs)
    where = f"obs_collection='ROMAN' AND calib_level={args.level} AND ({progs})"
    if args.filter:
        where += f" AND obs_id LIKE '%{args.filter.lower()}'"
    if args.window:
        where += " AND (" + " OR ".join(f"t_min BETWEEN {a} AND {b}" for a, b in args.window) + ")"
    t = tap_rows(f"SELECT obs_id, t_min, t_max, s_ra, s_dec FROM dbo.ObsPointing WHERE {where}")
    t.sort(["obs_id"])
    with open(args.out, "w") as fh:
        for r in t:
            fh.write(f"{r['obs_id']}\t{r['t_min']}\t{r['t_max']}\t{r['s_ra']}\t{r['s_dec']}\n")

    if args.level == 2:
        summarize_l2(t, args)
        return
    parts = [str(o).split("_") for o in t["obs_id"]]
    visits = {p[2] for p in parts}
    filters = collections.Counter(p[-1] for p in parts)
    per_sky = collections.Counter(p[3] for p in parts)
    print(f"{len(t)} catalogs, {len(visits)} visits, {len(per_sky)} skycells, MJD {min(t['t_min']):.2f} to {max(t['t_min']):.2f}")
    print("filters:", ", ".join(f"{f} {n}" for f, n in sorted(filters.items())))
    hist = collections.Counter(per_sky.values())
    print("catalogs per skycell (count: skycells):", ", ".join(f"{k}: {hist[k]}" for k in sorted(hist)[-10:]))

    if args.full is not None and per_sky:
        best = max(per_sky.values())
        full = [s for s, n in per_sky.most_common() if n >= best - args.full]
        print(f"{len(full)} skycells with at least {best - args.full} of {best} catalogs")
        line = " ".join(full) + "\n"
        if args.full_out:
            args.full_out.write_text(line)
        else:
            print(line, end="")


if __name__ == "__main__":
    main()
