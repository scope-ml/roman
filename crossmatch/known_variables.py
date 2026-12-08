"""Match Roman multi-band objects to known variable stars.

    python crossmatch/known_variables.py known.csv slim/292p46x59y66 slim/292p46x59y65 ...

Each skycell folder needs multiband_stats.parquet from lightcurves/multiband.py. Catalogs:

  ztf     ZTF periodic variables (Chen et al. 2020, J/ApJS/249/18), matched within 1.0"
  kepeb   Kepler eclipsing binaries (Kirk et al. 2016, J/AJ/151/68), matched within 1.5"
  gaia    Gaia DR3 variability classifications, moved to the Roman epoch, matched within 0.3"

Writes one row per match with the catalog's class, period and magnitude next to the Roman
statistics of the object, and prints how many matches stand out in Roman.
"""

import argparse
import io
import pathlib
import sys

import numpy as np
import pandas as pd
import requests
from astropy.io.votable import parse
from scipy.spatial import cKDTree

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lightcurves"))
import align  # noqa: E402

# The CDS main site refuses scripted ASU requests at times; the CfA mirror serves the same tables.
VIZIER = "https://vizier.cfa.harvard.edu/viz-bin/votable"
GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
ROMAN_EPOCH = 2026.85
BANDS = ["f062", "f087", "f106", "f129", "f146", "f158", "f184", "f213"]


def vizier(source, ra, dec, radius_deg):
    params = {"-source": source, "-c": f"{ra} {dec}", "-c.rd": radius_deg, "-out.max": "unlimited",
              "-out.all": "", "-out.add": "_RAJ,_DEJ"}
    r = requests.get(VIZIER, params=params, timeout=300)
    r.raise_for_status()
    vot = parse(io.BytesIO(r.content))
    tables = [t for t in vot.iter_tables() if len(t.array)]
    return tables[0].to_table().to_pandas() if tables else pd.DataFrame()


def ztf(ra, dec, radius):
    t = vizier("J/ApJS/249/18/table2", ra, dec, radius)
    if t.empty:
        return t
    return pd.DataFrame(dict(catalog="ztf", id=t.ID.astype(str), cat_ra=t._RAJ2000, cat_dec=t._DEJ2000,
                             cat_class=t.Type.astype(str).str.strip(), cat_period=t.Per, cat_mag=t.rmag,
                             cat_amp=t.rAmp, radius=1.0))


def kepler_eb(ra, dec, radius):
    t = vizier("J/AJ/151/68/table", ra, dec, radius)
    if t.empty:
        return t
    return pd.DataFrame(dict(catalog="kepeb", id="KIC " + t.KIC.astype(str), cat_ra=t._RAJ2000, cat_dec=t._DEJ2000,
                             cat_class="EB morph " + t.Morph.round(2).astype(str), cat_period=t.Per, cat_mag=t.Kpmag,
                             cat_amp=np.nan, radius=1.5))


def gaia(ra, dec, radius):
    q = ("SELECT g.source_id, g.ra, g.dec, g.pmra, g.pmdec, g.phot_g_mean_mag, c.best_class_name, "
         "e.frequency AS eb_freq, rr.pf AS rr_period, lpv.frequency AS lpv_freq, g.phot_g_mean_mag AS gmag "
         "FROM gaiadr3.vari_classifier_result AS c JOIN gaiadr3.gaia_source AS g ON g.source_id = c.source_id "
         "LEFT OUTER JOIN gaiadr3.vari_eclipsing_binary AS e ON e.source_id = c.source_id "
         "LEFT OUTER JOIN gaiadr3.vari_rrlyrae AS rr ON rr.source_id = c.source_id "
         "LEFT OUTER JOIN gaiadr3.vari_long_period_variable AS lpv ON lpv.source_id = c.source_id "
         f"WHERE 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', {ra}, {dec}, {radius}))")
    r = requests.post(GAIA_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": q},
                      timeout=300)
    r.raise_for_status()
    t = parse(io.BytesIO(r.content)).get_first_table().to_table().to_pandas()
    t.columns = t.columns.str.lower()
    if t.empty:
        return t
    dt = ROMAN_EPOCH - 2016.0
    dec_now = t.dec + t.pmdec.fillna(0) * dt / 3.6e6
    ra_now = t.ra + t.pmra.fillna(0) * dt / 3.6e6 / np.cos(np.radians(dec_now))
    period = (1 / t.eb_freq).fillna(t.rr_period).fillna(1 / t.lpv_freq)
    return pd.DataFrame(dict(catalog="gaia", id="Gaia DR3 " + t.source_id.astype(str), cat_ra=ra_now, cat_dec=dec_now,
                             cat_class=t.best_class_name.astype(str), cat_period=period, cat_mag=t.gmag,
                             cat_amp=np.nan, radius=0.3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("skycells", type=pathlib.Path, nargs="+")
    args = ap.parse_args()

    rows = []
    for cell in args.skycells:
        st = pd.read_parquet(cell / "multiband_stats.parquet").reset_index()
        ra0, dec0 = st.ra.median(), st.dec.median()
        xy = np.column_stack(align.tangent(st.ra.values, st.dec.values, ra0, dec0))
        radius = (np.hypot(*xy.T).max() + 5) / 3600
        known = pd.concat([f(ra0, dec0, radius) for f in (ztf, kepler_eb, gaia)], ignore_index=True)
        if known.empty:
            continue
        kxy = np.column_stack(align.tangent(known.cat_ra.values, known.cat_dec.values, ra0, dec0))
        dist, idx = cKDTree(xy).query(kxy, distance_upper_bound=known.radius.max())
        ok = np.isfinite(dist) & (dist < known.radius.values)
        m = known[ok].assign(skycell=cell.name, sep=dist[ok]).reset_index(drop=True)
        m = pd.concat([m, st.iloc[idx[ok]].reset_index(drop=True)], axis=1)
        rows.append(m)
        print(f"{cell.name}: {len(known)} known variables in the cone, {ok.sum()} matched", flush=True)
    if not rows:
        print("no matches")
        return
    res = pd.concat(rows, ignore_index=True)
    ex = res[[f"rms_excess_{b}" for b in BANDS if f"rms_excess_{b}" in res]]
    res["max_rms_excess"] = ex.max(axis=1)
    res["n_excess3"] = (ex > 3).sum(axis=1)
    res.to_csv(args.out, index=False)

    print(f"\n{args.out}: {len(res)} matches")
    for cat, g in res.groupby("catalog"):
        print(f"  {cat}: {len(g)} matched, {(g.n_excess3 > 0).sum()} with rms > 3x the floor in a filter, "
              f"{(g.n_cand > 0).sum()} var_pipeline candidates in a filter")
    cols = ["catalog", "id", "cat_class", "cat_period", "cat_mag", "skycell", "object", "sep", "n_bands",
            "mag_f146", "max_rms_excess", "n_excess3", "n_cand"]
    print(res.sort_values("max_rms_excess", ascending=False)[cols].head(40).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
