"""Post variables from the L2 exposure catalogs to a SkyPortal group, such as Fritz's.

    export SKYPORTAL_URL=https://fritz.science SKYPORTAL_TOKEN=...
    python fritz/post_l2.py out/m_picks.csv --dataset m --blocks out/m_b0 out/m_b1 --workers 3 --log posted_m.txt

The table is l2_cuts.py output (ra, dec, star0, star1, cls, known, mag, period, amp, depth). Each
star becomes a source named Roman-Jhhmmss.ss+ddmmss.s (--prefix) in --group with its light curves from both
blocks (fluxes in nJy, zero point 31.4, on --instrument), a comment that opens with the dataset
text and the star's description, and a roman_commissioning annotation. The comment names any other
source within 1.5": another of our L2 stars as a neighbour, anything else as the same star. Names already in --log are
skipped and each new post is appended, so a rerun resumes; a source left half-posted gets only its
missing pieces. Fritz answers HTTP 429 above about three parallel workers; calls then wait and retry, as they do
while the server cannot be reached.
"""
import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

import requests

PHOT = (" Photometry: 0.4\" aperture fluxes from the L2 source catalogs with a zero point per detector and exposure; "
        "points where the aperture and PSF fluxes disagree by more than 0.25 mag are left out.")
PSF = (" Photometry: PSF fluxes from the L2 source catalogs with a zero point per detector and exposure, used for this star "
       "because a neighbour leaks into its 0.4\" aperture by different amounts in different exposures; PSF fluxes run "
       "about 8% above the aperture ones.")
DATASETS = {
    "m13": dict(
        program=1055, label="M13 L2",
        head="{name} in program 1055 (M13): F146 L2 exposures of 66 s every 82 s, 17.7 h on 2026-10-02 and 16.6 h on "
             "2026-11-04 to 05.",
        tail=PHOT + " The scatter per exposure is 0.3% to 0.6% at F146 15 to 19 and 1.2% at 21 on Nov 4 to 5, and "
                    "0.6% to 1.3% at F146 16 to 21 on Oct 2, when the pointing dithered.",
        unknown="Not in Clement's catalogue of M13 variables, the Gaia DR3 variability classes or the ZTF periodic "
                "variables."),
    "m": dict(
        program=1018, label="dataset M L2",
        head="{name} in program 1018 (LMC, dataset M): F146 L2 exposures of 66 s every 117 s, 7.1 h on 2026-11-17 "
             "and 21.2 h on 2026-11-29 to 30.",
        tail=PHOT + " The scatter per exposure is 0.4% to 0.6% at F146 17 to 20, 1.1% at 21 and 2% at 22 on Nov 29 "
                    "to 30; on Nov 17 the pointing dithered by up to 0.6\" and the scatter is about 1.5 times larger.",
        unknown="Not in the OGLE-IV LMC catalogues of eclipsing binaries, RR Lyrae, delta Scuti stars and Cepheids, "
                "nor in the Gaia DR3 variability classes."),
}


def roman_name(ra, dec, prefix="Roman-J"):
    c = SkyCoord(ra, dec, unit="deg")
    return prefix + c.to_string("hmsdms", sep="", precision=2, pad=True).replace(" ", "")[:-1]


def load_blocks(prefixes):
    out = []
    for p in prefixes:
        z = np.load(f"{p}_lc.npz")
        out.append(dict(F=z["F"], E=z["E"], mjd=z["mjd"]))
    return out


def light_curve(blocks, star0, star1):
    rows = []
    for b, star in zip(blocks, (star0, star1)):
        if star < 0:
            continue
        f, e, mjd = b["F"][:, star], b["E"][:, star], b["mjd"]
        ok = np.isfinite(f) & np.isfinite(e) & (e > 0) & (f > 0)
        rows.append(pd.DataFrame(dict(mjd=mjd[ok], flux=f[ok], fluxerr=e[ok])))
    return pd.concat(rows, ignore_index=True)


def session():
    s = requests.Session()
    s.headers["Authorization"] = f"token {os.environ['SKYPORTAL_TOKEN']}"
    return os.environ["SKYPORTAL_URL"].rstrip("/"), s


def call_once(base, s, method, path, **kw):
    r = s.request(method, base + path, timeout=120, **kw)
    out = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"status": r.status_code}
    if out.get("status") != "success":
        raise RuntimeError(f"{method} {path}: {str(out)[:300]}")
    return out.get("data")


def unsent(e):
    # DNS and connect failures happen before the request leaves, so even a POST is safe to repeat
    return isinstance(e, requests.exceptions.ConnectTimeout) or any(
        k in str(e) for k in ("NameResolutionError", "NewConnectionError"))


def call(base, s, method, path, **kw):
    """call_once, waiting and retrying while Fritz answers 429 or cannot be reached (up to 21 min)."""
    for wait in (2, 4, 8, 16, 32, 60, 60, 60, 120, 300, 600):
        try:
            return call_once(base, s, method, path, **kw)
        except RuntimeError as e:
            if "429" not in str(e):
                raise
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
            if method != "GET" and not unsent(e):
                raise
        time.sleep(wait)
    return call_once(base, s, method, path, **kw)


def post_one(r, ds, args, done):
    """Create the source if needed and attach its photometry, comment and annotation."""
    name = roman_name(r.ra, r.dec, args.prefix)
    if args.only and name != args.only:
        return name, "skipped"
    if name in done:
        return name, "done before"
    if not hasattr(local, "session"):
        local.session = session()
    base, s = local.session
    t = light_curve(args.block_data, int(r.star0), int(r.star1))
    found = call(base, s, "GET", "/api/sources", params=dict(ra=r.ra, dec=r.dec, radius=1.5 / 3600, numPerPage=10))["sources"]
    near = [x["id"] for x in found]
    # Our own L2 stars are distinct (picks lie at least 1" apart); any other source this close is the same star
    # from another catalogue, such as the L3 skycells
    others = [x for x in near if x != name and x not in args.ours]
    neighbours = [(x["id"], 3600 * np.hypot((x["ra"] - r.ra) * np.cos(np.radians(r.dec)), x["dec"] - r.dec))
                  for x in found if x["id"] != name and x["id"] in args.ours]
    text = ds["head"].format(name=name) + " " + r.cls
    text += f" Matches {r.known}." if r.known else " " + ds["unknown"]
    if others:
        text += f" Same star as {', '.join(others)}."
    for other, sep in neighbours:
        text += f" Another variable, {other}, lies {sep:.1f}\" away."
    text += ds["tail"].replace(PHOT, PSF) if getattr(r, "flux", "") == "psf" else ds["tail"]
    ann = dict(dataset=ds["label"], program=ds["program"], mag_f146=round(float(r.mag), 3), n_points=len(t))
    if getattr(r, "flux", "") == "psf":
        ann["flux"] = "psf"
    for k in ("period", "amp", "depth"):
        v = getattr(r, k, "")
        if v != "":
            ann[f"{k}_f146"] = round(float(v), 5)
    # SkyPortal fills the light curve's period box from the annotation key "period", in days
    if "period_f146" in ann:
        ann["period"] = ann["period_f146"]
    if r.known:
        ids = re.findall(r"OGLE-LMC-[A-Z0-9-]+|Gaia DR3 \d+", r.known)
        ann["catalog_id"] = ";".join(ids) if ids else r.known
    if args.dry_run:
        return name, f"{len(t)} points, existing {near}\n    {text}\n    {json.dumps(ann)}"
    origin = f"Roman WFI L2 exposure catalogs, program {ds['program']}"
    have_phot = have_comment = have_ann = False
    ann_origin = "roman_commissioning"
    if name not in near:
        call(base, s, "POST", "/api/sources", json=dict(id=name, ra=float(r.ra), dec=float(r.dec), group_ids=[args.group],
                                                        origin="Roman commissioning (scope-ml/roman)"))
    else:
        # A source left half-posted by an interrupted run gets only its missing pieces
        have_phot = any(p.get("origin") == origin for p in call(base, s, "GET", f"/api/sources/{name}/photometry"))
        head = ds["head"].format(name=name)
        have_comment = any(c["text"].startswith(head) for c in call(base, s, "GET", f"/api/sources/{name}/comments"))
        anns = call(base, s, "GET", f"/api/sources/{name}/annotations")
        have_ann = any(a["origin"].startswith("roman_commissioning") and a["data"].get("dataset") == ds["label"]
                       for a in anns)
        # A source keeps one annotation per origin, and a star already posted from the L3 catalogs holds that one
        if any(a["origin"] == "roman_commissioning" for a in anns):
            ann_origin = "roman_commissioning_l2"
    if not have_phot:
        call(base, s, "POST", "/api/photometry", json=dict(
            obj_id=name, instrument_id=args.instrument, mjd=t.mjd.tolist(), flux=t.flux.tolist(), fluxerr=t.fluxerr.tolist(),
            filter=["f146"] * len(t), zp=[31.4] * len(t), magsys="ab", origin=origin, group_ids=[args.group]))
    if not have_comment:
        call(base, s, "POST", f"/api/sources/{name}/comments", json=dict(text=text, group_ids=[args.group]))
    if not have_ann:
        call(base, s, "POST", f"/api/sources/{name}/annotations",
             json=dict(origin=ann_origin, data=ann, group_ids=[args.group]))
    return name, "posted"


local = threading.local()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("picks")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--dataset", choices=DATASETS, required=True, help="text and program of the comment")
    ap.add_argument("--blocks", nargs=2, required=True, help="l2_concat.py prefixes of the two blocks")
    ap.add_argument("--group", type=int, default=2111, help="group id (2111: Roman Commissioning Variables on Fritz)")
    ap.add_argument("--instrument", type=int, default=1201, help="ROMAN instrument id (1201 on Fritz)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, help="post only the first N rows")
    ap.add_argument("--log", help="file of names already posted; each new post is appended")
    ap.add_argument("--prefix", default="Roman-J", help="source name prefix")
    args = ap.parse_args()
    ds = DATASETS[args.dataset]
    args.block_data = load_blocks(args.blocks)
    picks = pd.read_csv(args.picks, dtype={"known": str, "cls": str, "period": str, "amp": str, "depth": str}).fillna({"known": "", "period": "", "amp": "",
                                                                              "depth": ""})
    if args.limit:
        picks = picks.head(args.limit)
    done = set(open(args.log).read().split()) if args.log and os.path.exists(args.log) else set()
    args.ours = done | {roman_name(a, b, args.prefix) for a, b in zip(picks.ra, picks.dec)}
    log = open(args.log, "a") if args.log and not args.dry_run else None
    n = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(post_one, r, ds, args, done) for r in picks.itertuples()]
        for f in as_completed(futs):
            try:
                name, status = f.result()
            except Exception as e:  # keep going; the log lets a rerun pick up what failed
                print("FAILED", str(e)[:300], flush=True)
                continue
            if status == "posted" and log:
                log.write(name + "\n")
                log.flush()
            n += 1
            if args.dry_run or n % 100 == 0 or len(picks) < 50:
                print(n, name, status, flush=True)
    print("finished", n, "of", len(picks))


if __name__ == "__main__":
    main()
