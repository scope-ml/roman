"""Cross-match var_pipeline statistics with the OGLE-IV LMC variable-star catalogs.

    python crossmatch/ogle_match.py slim/082m68x59y34 ogle

The OGLE directory holds <class>.ident.dat from
https://www.astrouw.edu.pl/ogle/ogle4/OCVS/lmc/<class>/ident.dat for dsct, rrlyr, ecl, cep and
t2cep, and the period tables dsct.dat, ecl.dat, t2cep.dat, RRab.dat, RRc.dat, RRd.dat, cepF.dat
and cep1O.dat, saved under their base names.
"""
import sys
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

d, og = sys.argv[1], sys.argv[2]

ident = []
for t in ['dsct', 'rrlyr', 'ecl', 'cep', 't2cep']:
    for line in open(f'{og}/{t}.ident.dat'):
        p = line.split()
        ident.append((p[0], t, p[1], p[2], p[3]))
ident = pd.DataFrame(ident, columns=['ogle', 'cls', 'sub', 'ra', 'dec'])
ident = ident[~ident.ra.str.startswith('<')]

# Period (days) and I mag from the per-class .dat files
per = {}
def ff(x):
    return np.nan if x == "-" else float(x)


for f, col in [('dsct', 3), ('ecl', 3), ('RRab', 3), ('RRc', 3), ('RRd', 3), ('cepF', 3), ('cep1O', 3), ('t2cep', 3)]:
    for line in open(f'{og}/{f}.dat'):
        p = line.split()
        if p[0].startswith('OGLE'):
            per[p[0]] = (ff(p[1]), ff(p[col]))
ident['I'] = ident.ogle.map(lambda k: per.get(k, (np.nan, np.nan))[0])
ident['P_ogle'] = ident.ogle.map(lambda k: per.get(k, (np.nan, np.nan))[1])

oc = SkyCoord(ident.ra.values, ident.dec.values, unit=(u.hourangle, u.deg))
s = pd.read_parquet(f'{d}/var_stats.parquet')
sc = SkyCoord(s.ra.values, s.dec.values, unit='deg')
box = (abs(oc.ra.deg - s.ra.mean()) < 0.2) & (abs(oc.dec.deg - s.dec.mean()) < 0.08)
ident, oc = ident[box].reset_index(drop=True), oc[box]
print('OGLE variables in box:', len(ident), ident.cls.value_counts().to_dict())

idx, sep, _ = oc.match_to_catalog_sky(sc)
dra = ((sc[idx].ra - oc.ra) * np.cos(oc.dec.rad)).to(u.arcsec).value
ddec = (sc[idx].dec - oc.dec).to(u.arcsec).value
close = sep.arcsec < 1.0
print(f'median offset of <1" matches: dRA {np.median(dra[close]):.3f}" dDec {np.median(ddec[close]):.3f}"')
# Remove the systematic offset, then match tightly
oc2 = SkyCoord(oc.ra + np.median(dra[close]) * u.arcsec / np.cos(oc.dec.rad), oc.dec + np.median(ddec[close]) * u.arcsec)
idx, sep, _ = oc2.match_to_catalog_sky(sc)
m = ident.copy()
m['star'] = s.star.values[idx]
m['sep'] = sep.arcsec
m = m.merge(s, on='star')
print('median sep after shift:', np.median(m.sep[m.sep < 1]))
good = m[m.sep < 0.3].copy()
cand = pd.read_csv(f'{d}/candidates.csv')
good['candidate'] = good.star.isin(cand.star)
good['P_ratio'] = good.period / good.P_ogle
cols = ['ogle', 'cls', 'sub', 'I', 'P_ogle', 'star', 'sep', 'mag', 'amp', 'eta', 'rms_excess', 'period', 'P_ratio', 'candidate']
pd.set_option('display.width', 250)
print(good[cols].sort_values(['cls', 'mag']).to_string(index=False, float_format=lambda x: f'{x:.4g}'))
good[cols].to_csv(f'{d}/ogle_matches.csv', index=False)

# Field coverage: OGLE variables within the Roman star footprint but without a <0.3" match
print('unmatched in footprint:', (m.sep >= 0.3).sum())
print('candidates with OGLE match:', good.candidate.sum(), 'of', len(cand))
