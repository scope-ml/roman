"""Register a Roman catalog to Gaia DR3: offset-histogram peak, then iterative affine fit."""

import io

import numpy as np
import requests
from astropy.io.votable import parse_single_table
from scipy.spatial import cKDTree

GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"


def gaia_cone(ra, dec, radius_deg, gmax=19.5, epoch=2026.71):
    q = (
        "SELECT ra, dec, pmra, pmdec, phot_g_mean_mag FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {radius_deg})) "
        f"AND phot_g_mean_mag < {gmax}"
    )
    r = requests.post(GAIA_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": q}, timeout=300)
    r.raise_for_status()
    t = parse_single_table(io.BytesIO(r.content)).to_table()
    dt = epoch - 2016.0
    pmra = np.nan_to_num(np.asarray(t["pmra"], float))
    pmdec = np.nan_to_num(np.asarray(t["pmdec"], float))
    dec_out = np.asarray(t["dec"], float) + pmdec * dt / 3.6e6
    ra_out = np.asarray(t["ra"], float) + pmra * dt / 3.6e6 / np.cos(np.radians(dec_out))
    return ra_out, dec_out, np.asarray(t["phot_g_mean_mag"], float)


def tangent(ra, dec, ra0, dec0):
    """Gnomonic projection in arcsec."""
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    x = np.cos(dec) * np.sin(ra - ra0) / c
    y = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / c
    return np.degrees(x) * 3600, np.degrees(y) * 3600


def untangent(x, y, ra0, dec0):
    x, y = np.radians(np.asarray(x) / 3600), np.radians(np.asarray(y) / 3600)
    ra0, dec0 = np.radians(ra0), np.radians(dec0)
    rho = np.hypot(x, y)
    c = np.arctan(rho)
    with np.errstate(invalid="ignore", divide="ignore"):
        dec = np.arcsin(np.cos(c) * np.sin(dec0) + np.where(rho > 0, y * np.sin(c) * np.cos(dec0) / rho, 0))
    ra = ra0 + np.arctan2(x * np.sin(c), rho * np.cos(dec0) * np.cos(c) - y * np.sin(dec0) * np.sin(c))
    return np.degrees(ra) % 360, np.degrees(dec)


def shift_peak(a, b, search=30.0, bins=300):
    """Most common offset b - a among pairs closer than `search` arcsec."""
    pairs = cKDTree(a).query_ball_point(b, r=search)
    off = [b[i] - a[js] for i, js in enumerate(pairs) if js]
    if not off:
        # No source within `search` of another: zero contrast marks the catalog as unregistered.
        return np.zeros(2), 0.0
    off = np.vstack(off)
    h, xe, ye = np.histogram2d(off[:, 0], off[:, 1], bins=bins, range=[[-search, search]] * 2)
    k = np.unravel_index(h.argmax(), h.shape)
    pk = np.array([(xe[k[0]] + xe[k[0] + 1]) / 2, (ye[k[1]] + ye[k[1] + 1]) / 2])
    near = np.hypot(*(off - pk).T) < 1.0
    return np.median(off[near], axis=0), h.max() / max(np.median(h), 1)


def fit_affine(src, ref, radii=(1.0, 0.5, 0.25, 0.15)):
    """Affine map src -> ref by iterative nearest-neighbour matching. Returns (apply, rms, n)."""
    tree = cKDTree(ref)
    m = np.eye(3)

    def apply(p):
        return p @ m[:2, :2].T + m[:2, 2]

    for r in radii:
        p = apply(src)
        dist, idx = tree.query(p, distance_upper_bound=r)
        ok = np.isfinite(dist)
        if ok.sum() < 10:
            break
        design = np.column_stack([src[ok], np.ones(ok.sum())])
        coef, *_ = np.linalg.lstsq(design, ref[idx[ok]], rcond=None)
        m = np.eye(3)
        m[:2, :2], m[:2, 2] = coef[:2].T, coef[2]
    p = apply(src)
    dist, idx = tree.query(p, distance_upper_bound=radii[-1])
    ok = np.isfinite(dist)
    rms = float(np.sqrt(np.mean(dist[ok] ** 2))) if ok.any() else np.nan
    return (lambda q, m=m.copy(): q @ m[:2, :2].T + m[:2, 2]), rms, int(ok.sum())


def register(ra, dec, flux, gaia, ra0, dec0, nbright=2000):
    """Corrected (ra, dec) for a catalog, registered to Gaia positions `gaia` = (ra, dec)."""
    x, y = tangent(ra, dec, ra0, dec0)
    gx, gy = tangent(gaia[0], gaia[1], ra0, dec0)
    bright = np.argsort(-flux)[:nbright]
    src = np.column_stack([x[bright], y[bright]])
    ref = np.column_stack([gx, gy])
    shift, contrast = shift_peak(src, ref)
    f, rms, n = fit_affine(src + shift, ref)
    allp = f(np.column_stack([x, y]) + shift)
    ra2, dec2 = untangent(allp[:, 0], allp[:, 1], ra0, dec0)
    return ra2, dec2, dict(shift=shift.round(2).tolist(), contrast=round(float(contrast), 1), rms=round(rms, 3), n=n)
