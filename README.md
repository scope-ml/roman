# Roman

Code for building light curves and finding variable stars in the Roman Space Telescope
commissioning data at MAST, and for writing the light curves in the format that
[SCOPE](https://github.com/scope-ml/scope-ml) reads.

| Folder | Contents |
|---|---|
| `access/` | `list_catalogs.py` lists the per-visit skycell catalogs of Roman programs from MAST's CAOM TAP service; `fetch_slim.py` reads only the light-curve columns of those catalogs with HTTP range requests; `fetch_catalogs.py` downloads whole catalogs; `l2_cutout.py` cuts a square around a sky position out of L2 images with range reads; `mast.py` holds the MAST calls they share; with `--level 2`, `list_catalogs.py` lists the per-exposure L2 catalogs |
| `lightcurves/` | `var_pipeline.py` registers the visits of one skycell in one filter, removes a zero-point map per visit and computes variability statistics; `export_scope.py` writes the light curves as a SCOPE input table; `export_l2_scope.py` writes L2 light curves in the same layout; `process_skycells.sh` runs both on each skycell once its catalogs are on disk; `multiband.py` runs `var_pipeline.py` per filter and matches stars across filters; `cutout_photometry.py` measures a bright, partly saturated point source in L2 cutouts; `forced_photometry.py` measures aperture flux at a fixed position in L2 cutouts; `align.py` holds the registration code; `l2_lc.py`, `l2_find.py`, `l2_detector.sh` and `l2_concat.py` build light curves from the L2 exposure catalogs and find candidates in them |
| `crossmatch/` | `ogle_match.py` matches the statistics to the OGLE-IV LMC variable-star catalogs; `known_variables.py` matches multi-band or single-filter results to ZTF periodic variables, Kepler eclipsing binaries, Gaia DR3 variability classes and, with `--ogle`, OGLE-IV LMC variables; `l2_known.py` collects the known variables around a field centre and `l2_merge.py` joins the L2 candidates of two blocks and matches them to those |
| `vetting/` | `catalog_checks.py` compares each variable candidate with nearby constant stars, the other stars of its skycell and its duplicates in other skycells; `dip_timing.py` shows when a field's candidates dip; `l2_dip_cutouts.py` cuts L2 images over a candidate's dips without a MAST query; `l2_differential.py` measures the candidate against the stars beside it in those cutouts; `q_vetted.csv` lists the eight dataset Q candidates that passed; `l2_quality.py`, `l2_blend.py` and `l2_cuts.py` score the L2 candidates, test them for blends and apply the posting cuts |
| `plots/` | `var_plots.py`, which plots scatter against magnitude and the light curves of the candidates; `lightcurve_plot.py`, which plots a `cutout_photometry.py` light curve and its spectral energy distribution; `forced_plot.py`, which plots `forced_photometry.py` light curves of several transients; the SN 2026ahvu light curve, the ATLAS detections drawn with it, and its figure; the RAPID transients and their figure; the L2 differential photometry of the vetted dataset Q candidates, per exposure and summarised, and its figure; `l2_grid.py`, which plots both blocks of the L2 candidates |
| `fritz/` | `post_l2.py`, which posts the selected L2 variables with their light curves to a Fritz group |
| `classifier/` | `training_set.py`, which pairs the dataset M eye labels with a sample of non-variable stars; `train_baseline.py`, which trains XGBoost on their SCOPE features and scores it against the eye labels and OGLE; `predict.py`, which applies a trained model to a feature table; `vet_local.py`, which tests its picks against the quiet stars around them and against brighter neighbours; `post_predictions.py`, which posts its predictions to a SkyPortal group |

## Data

MAST made the Roman commissioning data public on 2026-12-08: calibrated exposures (L2) and
per-visit skycell coadds (L3), each coadd with a source catalog `<obs_id>_cat.parquet`. A
skycell is 5000 × 5000 pixels at 0.055″, and an `obs_id` reads
`r0<program>_p_v<visit>_<skycell>_<filter>`. The catalogs hold PSF, aperture, Kron and segment
fluxes in nJy with their flags, and the file metadata holds the visit time
(`roman.meta.coadd_info.time_mean`). These programs are time series:

| Program | Field | Filters and epochs |
|---|---|---|
| 1018 (dataset M) | LMC, RA 80.2, Dec −69.5 | F146: 36 visits on 2026-11-17 and up to 312 on Nov 29 to 30 at a median spacing of 1.95 min; 13 skycells have at least 340 of the 348 visits |
| 1054 (dataset J) | Six Galactic Bulge fields | F146 on Sep 15 and Sep 29 to 30, up to 30 visits per skycell, with a few visits in F087 and F213 |
| 1043 and 1007 | Kepler field, RA 294.2, Dec +46.4 | All eight filters: 1043 has about 17 epochs per filter between Sep 20 and Nov 30, and 1007 another 17 within 1.4 h on Nov 14 to 15; 23 skycells have nearly every visit |
| 1087 (dataset E) | Kepler field | F146: 488 visits that tile about 30,000 skycells, at most 6 visits per skycell |
| 1006 and 1008 (dataset Q) | LMC, over dataset M | All eight filters: 1006 has about 93 exposures each within 13 h on Nov 9 to 10, and 1008 five coadds of four dithered exposures each on Oct 24 |
| 1055 | Globular cluster M13 | F146: about 1,470 exposures between Oct 2 and Nov 5 |

[LSDB](https://data.lsdb.io) serves the catalogs of programs 1087 and 1006 as HATS tables, one
row per detection.

## Access

MAST serves Roman flight products only through `retrieve_product`, which answers with a
pre-signed URL into a private S3 bucket; anyone holding that URL can read the file, so the
scripts never print or log it. CAOM TAP lists the products; it truncates results without
`MAXREC`, and the early September products have a blank `proposal_id`, so `list_catalogs.py`
selects programs by the `obs_id` prefix. On 2026-12-08 MAST first took 65 to 110 s to issue
each signed URL, then 1 to 2 s; with 8 workers `fetch_slim.py` then read about 5,400 catalogs per
hour, 1.6 MB of each 15.8 MB dataset M catalog. Retries handle the occasional HTTP 503.

## Running

Install with [uv](https://docs.astral.sh/uv/) and build the dataset M light curves:

```
uv sync
uv run python access/list_catalogs.py m_l3.tsv 1018 --full 8 --full-out m_full.txt
uv run python access/fetch_slim.py m_l3.tsv slim $(cat m_full.txt) --workers 8 > fetch.log
PREFIX=roman_m lightcurves/process_skycells.sh .venv/bin/python m_l3.tsv slim scope fetch.log $(cat m_full.txt)
uv run python plots/var_plots.py slim/082m68x59y34 --block-start 61365
```

Build the Kepler-field light curves in all eight filters (programs 1043 and 1007):

```
uv run python access/list_catalogs.py k_l3.tsv 1043 1007 --full 8 --full-out k_full.txt
uv run python access/fetch_slim.py k_l3.tsv slim $(cat k_full.txt) --workers 8 > fetch.log
mkdir -p scope && cat k_full.txt | xargs -P 8 -n 1 sh -c 'uv run python lightcurves/multiband.py slim/$0 scope/roman_kepler_$0.parquet > slim/$0/multiband.log 2>&1'
uv run python crossmatch/known_variables.py known.csv slim/*/
```

Dataset Q (programs 1006 and 1008) runs the same way: list programs 1006 and 1008, keep the
skycells with at least 600 program 1006 catalogs, add `--min-period 0.03` to `multiband.py`, and add `--ogle ogle` to
`known_variables.py`, where `ogle/` holds the files that `ogle_match.py` describes. For M13
(program 1055), list with `--filter f146`, keep the skycells with at least 120 visits, run
`process_skycells.sh`, and pass the skycell folders to `known_variables.py`, which then reads
`var_stats.parquet`.

Cut SN 2026ahvu out of the 285 program 1089 images that cover it (TNS AstroNote 2026-361):

```
uv run --group images python access/l2_cutout.py cutouts 55.481296 -47.227608 $(cat l2_ids.txt)
```

where `l2_ids.txt` lists the level 2 `obs_id` values from `dbo.ObsPointing` whose `s_region`
contains the position. A calibrated image is a 207 MB ASDF file with its arrays lz4-compressed
in 4 MB chunks; `l2_cutout.py` reads the YAML tree and any blocks the WCS uses, and the chunks
that hold the cutout's rows, about 17 MB, and writes FITS files with SCI, ERR and DQ extensions and a SIP
WCS fitted to the gwcs. Then

```
uv run --group images python lightcurves/cutout_photometry.py cutouts sn2026ahvu
```

writes the photometry of each exposure and the median per filter and epoch. Pixels flagged
SATURATED but not DO_NOT_USE hold count rates fitted to the resultants before saturation and
are used as they are. Where pixels saturated within the first resultant leave the core blank,
the flux 8 to 30 pixels out is divided by the fraction of the light found there in complete
exposures of the same filter, which varies by about 8% between epochs. The `images` dependency
group adds `roman_datamodels`, `lz4` and `photutils`. Plot the light curve with the ATLAS
detections in Fritz:

```
uv run python plots/lightcurve_plot.py plots/sn2026ahvu_lightcurve.csv plots/sn2026ahvu_lightcurve.png \
    --compare plots/sn2026ahvu_atlas.csv --t0 61362.207 --title "SN 2026ahvu"
```

![SN 2026ahvu light curve](plots/sn2026ahvu_lightcurve.png)

The 14 transients RAPID reported in TNS AstroNote 2026-359 (`plots/rapid_transients.csv`)
are covered by 1,875 images in programs 1007, 1043, 1049, 1062 and 1087. Cut each one out
with `--half 64` and measure its aperture flux at the RAPID position:

```
uv run --group images python access/l2_cutout.py cutouts/AT2026amqr 294.525417 46.209622 $(cat l2_AT2026amqr.txt) --half 64
uv run --group images python lightcurves/forced_photometry.py cutouts/AT2026amqr phot/AT2026amqr
uv run python plots/forced_plot.py plots/rapid_transients.csv phot plots/rapid_lightcurves.png
```

The flux within 2.5 pixels (0.28″) includes the host galaxy, so a transient's flux is the
change from the epochs before it. Between the first night and the discovery visit, the change
matches RAPID's discovery magnitudes to a median of 0.18 mag, the aperture flux fainter.

![RAPID transient light curves](plots/rapid_lightcurves.png)

Check whether the dips of variable candidates belong to the stars, here the eight dataset Q
candidates in `vetting/q_vetted.csv`, where `q/` is the dataset Q folder of the release with its
SCOPE tables in `q/scope/` and the statistics, candidates and registration of every skycell:

```
uv run python vetting/catalog_checks.py q/scope q/q_stats.parquet vetting/q_vetted.csv q_checks --exclude q/q_candidates.csv --slim slim
uv run python vetting/dip_timing.py q/scope q/q_stats.parquet q/q_candidates.csv q_dip_timing.png --registration q/q_registration.csv
uv run --group images python vetting/l2_dip_cutouts.py q/scope q/q_stats.parquet vetting/q_vetted.csv cutouts
uv run python vetting/l2_differential.py q/scope q/q_stats.parquet vetting/q_vetted.csv cutouts plots/q_l2_differential
```

A dip is a visit more than 0.25 mag below the star's median in that filter. A dip in the data
would show in the median of the 30 nearby constant stars that `catalog_checks.py` picks, which
for these eight moves by at most 0.004 mag at the dip visits, or in many stars of the skycell at
once, where one to nine of 23,000 to 36,000 stars dip with them. `l2_dip_cutouts.py` builds each
level 2 `obs_id` from the visit (`r01006<visit>_0001_wfi<NN>_<filter>`) and finds the detector
by trying all 18, and `l2_differential.py` sums the flux within 2.5 pixels of the candidate and
of the stars 0.7″ to 2.2″ from it. Relative to those stars the eight light curves follow the
catalog's with correlation 0.94 to 0.99 and their dips come back within 0.06 mag, while the
stars move by at most 0.04 mag, on two to 11 detectors per candidate.
`dip_timing.py` finds more candidates dipping in the second half of program 1006 than in the
first, because in F106 to F184 the second block is the shorter one and a star whose level
differs between the halves has its median set by the longer block; in F213, where the first
block is the shorter, the dips lean toward the first half.

![Dataset Q candidates in L2 differential photometry](plots/q_l2_differential.png)

`process_skycells.sh` can run alongside `fetch_slim.py`, since it waits for each skycell's
catalogs. `list_catalogs.py --filter f146 --window T0 T1` restricts the list to one filter and
to visits starting between two MJDs, for example dataset J's two blocks
(`--window 61298.8 61299.2 --window 61312.7 61313.3`).

## Outputs

`var_pipeline.py` takes the visit with the most detections at S/N above 20 as reference,
matches every other visit to it with an offset search and an affine fit, and divides each
visit's fluxes by the median flux ratio to the reference on a grid of about 50 stars per cell.
A visit is left out when it matches fewer than 30% of the median visit's stars or its
zero-point scatter is over 3 times the median; this drops the first two Kepler-field visits of
program 1043 (Sep 20 and 21), whose stars are blurred in all eight filters. The stars are those
of the reference visit plus stars that fall in its chip gaps but appear in at least `--min-frac`
of the used visits, and a star needs that same fraction of epochs (70% by default) to be kept.
It writes into the skycell folder:

| File | Contents |
|---|---|
| `registration.csv` | per visit: MJD, shift, affine residual, number of matched stars, zero-point scatter and whether it was used |
| `var_stats.parquet` | per star: position, median magnitude, robust rms, median quoted error, von Neumann η, 5 to 95% amplitude, Lomb–Scargle period up to 2 d, and the rms over the median rms at that magnitude |
| `lc.npz` | flux and error per visit and star |
| `candidates.csv` | stars with rms more than 4 times the median at their magnitude, η < 0.5 and amplitude above 0.05 mag |

`process_skycells.sh` uses the 0.4″ aperture flux (`--flux aper04_flux`), which scatters less
than the PSF flux in dataset M. `export_scope.py` writes one row per star and visit in SCOPE's
Rubin DP2 layout: `diaObjectId` (the star's row in the reference catalog, unique within a
skycell), `visit`, `detector` (0), `band`, `expMidptMJD`, `psfFlux` and `psfFluxErr` in nJy,
`ra`, `dec`, the DP2 flag columns (all false, since `var_pipeline.py` keeps only
`psf_flags == 0` and `image_flags == 0`), and `romanVisit` and `skycell` for tracing a row back
to MAST. SCOPE computes features from one file with

```
ROMAN_DATA_PATH=roman_m_082m68x59y34_f146.parquet generate-features-rubin --release roman --all-objects --doCPU
```

with scope-ml's Roman reader, merged in scope-ml/scope-ml#596.

`multiband.py` runs `var_pipeline.py` in `<skycell>/<filter>/` for each filter with
`--min-frac 0.4`, because the dithers of program 1007 put many stars in chip gaps, then matches
stars across filters within 0.15″. It writes one SCOPE table per skycell with one `diaObjectId`
per object across filters and a `program` column, `multiband_stats.parquet` with the statistics
of every filter (`mag_f146`, `rms_excess_f213`, ...), and `multiband_candidates.csv`. A
candidate is a `var_pipeline.py` candidate in at least two filters, or has Lomb–Scargle periods
that agree within 1% in at least three filters and rms over twice the floor in at least two.
`--min-period` drops short periods from that rule: in dataset Q, which observes each filter
for 1.5 h at a time, most agreeing periods with every period allowed were 16 to 32 minutes,
most likely from the dither pattern, so dataset Q uses `--min-period 0.03`.

`var_pipeline.py` treats a catalog with no detections, which MAST serves with only an
`image_flags` column, as an empty visit, and leaves out a visit with no star near the
reference's. `known_variables.py` queries each catalog once for the whole field when the
skycells fit within 1°.

## Variable stars from the L2 exposure catalogs

Each calibrated exposure of each detector has its own source catalog, `<obs_id>_cat.parquet`,
with the columns of the skycell catalogs; the `obs_id` reads
`r0<program><plan><pass><segment><observation><visit>_<exposure>_wfi<NN>_<filter>`. Light curves
from them have one point per 66 s exposure, every 82 s in M13 (program 1055) and every 117 s in
dataset M, and scatter less than those from the skycell catalogs: in dataset M on Nov 29 to 30,
0.39% at F146 17, 0.46% at 18, 0.59% at 19 to 20, 1.1% at 21 and 2.0% at 22; in M13 on Nov 4 to
5, 0.27% at F146 15 to 1.2% at 21. Build the dataset M light curves, one detector and block at a
time, and select the variables:

```
uv run python access/list_catalogs.py m_l2.tsv 1018 --level 2 --filter f146 --full-out m_dets.txt
uv run python access/fetch_slim.py m_l2.tsv l2 $(cat m_dets.txt) --workers 8 > fetch_l2.log
mkdir -p out
for d in $(cat m_dets.txt); do echo "out/m_b0_$d 61361.6 61362.0 $d"; echo "out/m_b1_$d 61373.9 61375.0 $d"; done |
    xargs -P 4 -L 1 lightcurves/l2_detector.sh .venv/bin/python m_l2.tsv l2
uv run python lightcurves/l2_concat.py out/m_b0 out/m_b1 --b0 out/m_b0_wfi??_lc.npz --b1 out/m_b1_wfi??_lc.npz
uv run python vetting/l2_blend.py out/m_b0
uv run python vetting/l2_blend.py out/m_b1
uv run python crossmatch/l2_known.py known_m.csv 80.1835 -69.5507 --radius 0.5 --ogle ogle --gaia
uv run python crossmatch/l2_merge.py out/m out/m_b0 out/m_b1 --known known_m.csv --centre 80.1835 -69.5507 --per-page 0
uv run python vetting/l2_cuts.py out/m.csv out/m_b0 out/m_b1 out/m_picks_aperture.csv --labels "Nov 17" "Nov 29 to 30"
uv run python vetting/l2_psf.py out/m.csv out/m_b0 out/m_b1 out/m_best --picks out/m_picks_aperture.csv --keep-aperture vetting/m_keep_aperture.csv
uv run python vetting/l2_cuts.py out/m.csv out/m_best_b0 out/m_best_b1 out/m_picks.csv --labels "Nov 17" "Nov 29 to 30"
uv run python plots/l2_grid.py out/m_picks.csv out/m_picks out/m_best_b0 out/m_best_b1 8
```

and post them to Fritz group 2111 (Roman Commissioning Variables) with a SkyPortal token in the
environment:

```
SKYPORTAL_URL=https://fritz.science SKYPORTAL_TOKEN=... uv run python fritz/post_l2.py out/m_picks.csv --dataset m --blocks out/m_best_b0 out/m_best_b1 --workers 3 --log posted_m.txt
```

The M13 blocks are MJD 61315.1675 to 61316 and 61348.474 to 61350. Each fits in memory with all
18 detectors, so `l2_lc.py` runs once per block without `--dets`, and the known variables are
`l2_known.py known_m13.csv 250.4229 36.4613 --radius 0.4 --ztf --gaia` plus Clement's catalogue,
which `l2_merge.py --known` reads from a table with `id`, `ra`, `dec`, `type` and `period`.

`l2_lc.py` takes the exposure with the most detections, adds stars that four exposures far from
it in the dither pattern detect and it misses, and matches each exposure's detections to those
stars by mutual nearest neighbour within 0.1″ after a shift per detector. It keeps detections with
`image_flags` bits 1, 2, 12 and 30, since nearly every star brighter than F146 20 carries bit 2
and their aperture sums still follow the star, fits a zero point per detector and exposure to
stars of S/N above 50, and leaves out points where the 0.4″ aperture and PSF fluxes disagree by
more than 0.25 mag, which removes pixels flipping between two levels and deblends that change
with the pointing. `l2_find.py` removes each star's median per 0.05″ cell of pointing offset,
since the Nov 17 block of dataset M dithers at random by up to 0.6″ and Nov 29 to 30 repeats 26
pointings, then flags dips and flares in bins of 10 exposures, variables by binned rms and von
Neumann η, and periodic stars: Lomb-Scargle power of at least 0.4 on one grid of 1 to 60 cycles
a day, at a period giving at least two cycles in the block, and a smoothed amplitude at least 3
times the point-to-point noise. The periodic test adds 1,038 dataset M candidates to the 30,744
of the other tests, mostly variables of 0.05 to 0.2 mag that the binned rms misses and
eclipsing binaries and RR Lyrae stars whose fast edges fail the outlier test. Fainter periodic
stars reach powers of only 0.25 to 0.4, so a star with power of at least 0.25 also counts as
periodic when its light curve folded at that period has a peak to peak at least 18 times its
uncertainty, scatters about the folded curve by at most 1.3 times the point-to-point noise,
repeats in both halves of the block when the period is under a quarter of it, and peaks at a
period few other stars on the detector share: about 180 stars a detector peak near 4.45 h, and
more at 12 to 28 h. Periodic stars stay candidates when a brighter star lies within 0.5″. These
add 223 and 77 rows, for 32,082 candidate rows and 19,511 distinct stars. `l2_quality.py` scores
how often a dip or flare returns to baseline inside the event (flip) and the scatter about a
9-point running median (rough_x); `l2_blend.py` drops candidates with flip of 0.08 or more,
rough_x of 3 or more unless they pass the folded test (237 do), or a neighbour within 2.5″ on the
same detector whose light curve correlates with r above 0.6 and changes by more flux, which
removes blends and the crosstalk copies of bright stars, at about 1.6% of their flux change.
`l2_cuts.py` then keeps 9,248 of the 19,511 merged dataset M candidates. On WFI02 candidates labelled
by eye these cuts keep 41 of 44 real variables and 2 of 31 artifacts, and about 52 of 60 picks on
WFI13 look clear. It keeps 1,442 more on a periodic route: Lomb-Scargle power of at least 0.4 on
Nov 29 to 30 alone at a period giving at least two cycles there, power of at least 0.3 over both
blocks and an amplitude at least 3 times the noise. These are mostly F146 21 to 22 with amplitudes
near 0.07 mag; of 46 checked by eye, 45 vary at that period, and 65 of the 68 that Atal Agrawal's
period search also found have his period within 2% (two more at half or twice it). Of a random 30
of the stars the periodic test in `l2_find.py` added to either route, 28 vary at their period.
A folded route keeps 422 more that pass the folded test in either block; of a random 40, by eye,
27 clearly vary at the listed period, 10 probably do and 3 jump between two flux levels. At power
0.2 and a folded peak to peak of 10 times its uncertainty, 15 of a random 40 were constant or such
artifacts. `vetting/periods.py` refines the period of the 405 folded-route stars that OGLE-IV does
not list as pulsators: a 3-harmonic fit within 15% of the single-sine period P1 on the block with
more points, then a 6-harmonic fit near 2 P1 when that block covers at least 1.4 cycles of it. It
sorts them by shape. For 18, alternate minima at 2 P1 differ by an F-test of the odd harmonics and
by at least 5 sigma at the two minima; they are posted as eclipsing binaries at 2 P1. By eye, 11
are eclipsing binaries with minima of different depth, 1 is one with equal minima, 2 jump between
two flux levels and 4 are unclear. For 144 the
star spends at most 0.4 of the cycle fainter than its mid level, so the minima are narrow; they
are posted as eclipsing binary candidates at 2 P1, or P1 if only one eclipse per orbit shows.
Fourteen brighten faster than they fade, as pulsating stars do, and 229 are close to sinusoidal;
both keep P1. Atal's search gives P1 for 14 of the 16 narrow-minimum stars it shares with ours;
for 25 of the other 38 shared stars the refined period lies within 2% of his, with a median
difference of 0.4% against 0.6% for the single-sine period. Of the 122 stars that Atal's search
found, that we lacked and that look real by eye, the pipeline now keeps 41, along with 2 of 43
that look plausible, 1 of 18 that look constant and none of 19 that jump between two levels. The
76 flares that pass were checked by eye: 22 went to Fritz as flares, 25 as variables and 29 not
at all. Fritz group 2111 holds 11,083 dataset M stars, posted with `--dataset m`: 8,974 on
2026-12-09, then on 2026-12-10 1,214 from the periodic route, 253 that the periodic test added
and 642 more, 421 of them on the folded route and 116 of the rest with a brighter star within
0.5″. The comments and annotations of the 421 folded-route stars now carry the refined period,
with its shape in the annotation key `period_shape`. A comment names another of our L2 stars
within 1.5″ as a neighbour, and any other source that close as the same star. The 19 M13
variables went with `--dataset m13`.

In crowded parts of dataset M a neighbour inside the 0.4″ aperture leaks into it by different
amounts from exposure to exposure, which splits a light curve into offset groups. `l2_lc.py`
therefore also saves the PSF fluxes and errors on the same zero points, and `l2_psf.py` switches a
pick to them when its PSF scatter about a 9-point running median is under 0.7 of the aperture's in
some block and under 0.8 over both blocks. On WFI01 at F146 22 to 23 the point-to-point scatter is
0.015 mag in PSF flux against 0.12 mag in the aperture; at F146 18 to 19 the two agree, and PSF
fluxes run about 8% above the aperture ones. Of the 11,112 picks, 2,445 switch. A neighbour's signal
can pass the folded test in the aperture, so each switched star's PSF light curve takes it again,
with power of at least 0.15 and a folded peak to peak at least 8 times its uncertainty: of the 62
folded-route stars that switch, these keep 21 of the 24 that still vary in PSF flux by eye and 3 of
the 38 that are constant or jump between two levels, where the original thresholds keep 4 of the
24. A neighbour's signal can also leak into the PSF fit, leaving a copy of about a quarter of it in
step with the aperture signal. `l2_psf.py` flags a switched star whose Nov 29 to 30 PSF light curve
(Nov 17 when it lacks one) keeps less than half the aperture's variation, both folded at the PSF
period and as the spread of its running median; on 45 switched stars checked by eye this flags 30
of the 31 leaks and 1 of the 11 that vary themselves, and `vetting/m_leak_eye.csv` corrects those
two. It flags 156 switched stars, 124 of which also fail the cuts on PSF fluxes, and `l2_cuts.py`
leaves them out. `l2_cuts.py` on the new light curves keeps 10,908 stars, 2,227 of them on PSF
fluxes. Of the 186 switched stars that fail the cuts, 14 still vary in PSF flux by eye and keep their
aperture fluxes (`vetting/m_keep_aperture.csv`); the other 172 vary by less than half as much in PSF
flux (163) or by eye show little of the aperture signal (9). With the 32 leaks, 204 stars take most
of their variation from a neighbour. On 2026-12-10 the 2,219 posted stars on PSF fluxes got PSF
photometry, a comment with the new description and the annotation key `flux` in Fritz group 2111
and orcus group 107, and the 191 posted neighbour cases got PSF photometry, a comment saying so and
the annotation key `variability_from_neighbour`. The same day the sources on Fritz and orcus were renamed from
`RomanJhhmmss.ss+ddmmss.s` to `Roman-Jhhmmss.ss+ddmmss.s` in the database, with the old names kept
as aliases.

## Eye labels of dataset M

Claude (AI) labelled by eye, on 2026-12-10, 10,801 of the 10,908 dataset M picks (all but the 63
flares and 44 others) and 66 stars that switched to PSF fluxes and then left the picks.
`eyelabels/m_eye_labels.csv` holds one row per star: the source name, the
sheet set, sheet and panel, F146, the flux used, a class in the SCoPe light-curve taxonomy, a
confidence, the period in hours that the label stands for, a note, any intrinsic classes, and for
the 304 stars tested for blending the PSF to aperture amplitude ratio and the blend probability. The
same labels are on orcus group 107 as classifications with origin `claude eye-label 2026-12-10` (ml,
probability 0.9, 0.7 or 0.5 for high, medium or low confidence, without votes) and an annotation
`roman_eye_2026_12_10`. Beside the shape class, 1,693 stars carry an intrinsic SCoPe class: the OGLE
δ Scuti (221), RR Lyrae (498 ab, 231 c, 20 d), Cepheid (4 F, 13 overtone) and type II Cepheid (2 BL Her,
4 W Virginis) matches at 0.9, and the uncatalogued δ Scuti (675), RR Lyrae (11) and Cepheid (14)
candidates at 0.5.

| Sheets | Stars | Selection | Labels |
|---|---|---|---|
| dip | 2,193 | cuts-route dips | 2,007 EA, 128 EB, 33 EW, 3 blend, 22 other |
| per | 1,111 | periodic route without a label | 884 sinusoidal, 54 sawtooth, 91 EA, EB or EW, 82 other |
| cut | 7,170 | other cuts-route variables, flares left out | 2,581 sinusoidal, 1,107 EW, 1,085 long timescale, 919 EA, 838 sawtooth, 461 EB, 179 other |
| psf, ap, fold | 393 | stars switched to PSF fluxes and folded-route stars | from the PSF review |

Each sheet holds ten stars with four plots each. A dip sheet shows the light curve with a running
median, a 4 h zoom on the deepest point with the other flux in orange (aperture for a star on PSF
fluxes, PSF otherwise), the fold at the best box-least-squares period and its periodogram. The
other sheets show the light curve, the fold at the Lomb-Scargle period with the other flux in
orange, the fold at twice that period and the periodogram. Each block is normalised to its own
median, so an eclipse or part of a cycle in the 7 h of Nov 17 can move its baseline against Nov 29
to 30 in the plot, and a real offset between the visits does not show. Helpers labelled the 7,170
cuts-route stars 400 at a time from `eyelabels/brief.md`.

`eyelabels/clean_notes.py` then holds the notes to what the sheets and the catalogues support. A
note comparing the Nov 17 level with Nov 29 to 30 says that level is not comparable; notes naming
another panel go, since the stars that share a period are 5 to 48 arcmin apart and share it
through the Lomb-Scargle frequency grid. "RR Lyrae candidate" stays only at F146 18.8 to 20.6 (OGLE:
19.3 to 20.05), unless OGLE lists the star as an RR Lyrae.

`eyelabels/variable_types.py` sets the δ Scuti tags from the light curve's shape and period, whatever
the magnitude, for the 2,932 tagged stars that OGLE does not list as δ Scuti. It measures the
fraction of the cycle spent brightening (0.33 for OGLE's δ Scuti, 0.50 for a sinusoid) and whether
alternate cycles differ at twice the period in the 21 h of Nov 29 to 30, which a pulsator at P cannot
do. A sawtooth (rise fraction under 0.4) with a period under 6 h, or any shape under 2.5 h (too
short for a contact binary at 2P), stays a "delta Scuti candidate": 676 stars, among them 108 of
the 1,338 fainter than F146 22, and 211 of the 221 OGLE δ Scuti pass the same test. Of the 203 stars
whose halves differ at 2P, checked by eye, 121 read "unequal halves at 2P, EW more likely"; the
other 82, noise or low amplitude, join the 2,053 symmetric sinusoids that the light curve cannot
place, and all 2,135 read "delta Scuti or EW at 2P". Their note adds whether the star lies on the δ Scuti
period-luminosity relation, within 1 mag of slope −2.89 through OGLE's δ Scuti (387 stars), or below
it (1,748): a δ Scuti 2 mag under the relation would need about 2 mag of F146 extinction, and the
stars below it continue the sequence of stars labelled EW.

`eyelabels/blends.py` tests the 304 dip, periodic and cuts stars that were labelled blend because the
PSF light curve varied less than the aperture one. It fits the star's aperture variation and measures
the same shape in the PSF flux: a star that varies itself sits at the centre of its PSF and gives the
same fractional amplitude in both (median ratio 1.03 for 150 OGLE variables), while light from an
unresolved or misassigned neighbour enters the aperture more than the PSF fit. The 304 give a median
of 0.24. 296 stay blends, with the class blend beside their shape class at 0.9 (ratio under 0.5 at
3σ, 260 stars), 0.7 (under 0.8, 31) or 0.5 (near 0.8 or too noisy to tell, 5). For 15 of them a
catalogued star 3 to 30 arcsec away carries the same variation more strongly, 13 of them labelled
stars themselves, and the note names it. Three vary as much in PSF flux as in aperture flux (ratios
1.06 to 1.18) and lose the blend class. In five more, all Nov 17 only, the same fade or step shows
in 10 to 349 stars within 30 arcsec: these are labelled ccd artifact. Helpers labelled the shapes of
the 304 from their aperture light curves (`eyelabels/brief_blend.md`): 105 sinusoidal, 102 EW,
66 EA, 8 EB and 15 others among the 296 blends.

The catalogue matches bear the labels out. Of the dips, 131 of the 134 OGLE eclipsing binaries are
labelled EA, EB or EW. Of the periodic stars, the seven OGLE δ Scuti and two RRc stars are labelled
δ Scuti or RR Lyrae candidates, with periods within 1% of OGLE's. Of the cuts-route stars, 664 of
the 739 OGLE RR Lyrae and 199 of the 204 δ Scuti stars are labelled sawtooth or sinusoidal (434 of
569 and 201 of 204 within 5% of the catalogue period), and 404 of the 529 eclipsing binaries EA, EB
or EW; 84 of the 111 others with a period have OGLE periods over 1.2 d, longer than the data span.
Fifteen cuts-route stars were never posted as sources and have labels only in the table.

```
uv run python eyelabels/sheets.py var out/m_picks.csv out/m_best out/m cut_names.txt eye/cut --sheets 0 180
uv run python eyelabels/merge.py cut eye labels_part_*.csv
uv run python eyelabels/clean_notes.py cut eye out/m_picks.csv > changed.txt
uv run python eyelabels/variable_types.py measure eye out/m_picks.csv out/m_best shape_stats.csv
uv run python eyelabels/variable_types.py retag eye out/m_picks.csv shape_stats.csv --not-unequal eye/not_unequal.txt > retagged.txt
uv run python eyelabels/blends.py measure eye out/m_picks.csv out/m out/m
uv run python eyelabels/sheets.py var out/m_picks.csv out/m_best out/m eye/blend_shape/var_names.txt eye/blend_shape/var
uv run python eyelabels/sheets.py dip out/m_picks.csv out/m_best out/m eye/blend_shape/dip_names.txt eye/blend_shape/dip
uv run python eyelabels/blends.py merge eye eye/blend_shape > relabelled.txt
uv run python eyelabels/ogle_check.py cut eye out/m_picks.csv
SKYPORTAL_URL=https://orcusgate.org SKYPORTAL_TOKEN=... uv run python eyelabels/post_orcus.py cut eye --shard 0 6 --skip eye/cut_not_on_orcus.txt
SKYPORTAL_URL=https://orcusgate.org SKYPORTAL_TOKEN=... uv run python eyelabels/post_orcus.py cut eye --update-notes changed.txt
SKYPORTAL_URL=https://orcusgate.org SKYPORTAL_TOKEN=... uv run python eyelabels/post_orcus.py cut eye --relabel relabelled_cut.txt
SKYPORTAL_URL=https://orcusgate.org SKYPORTAL_TOKEN=... uv run python eyelabels/post_orcus.py types eye --shard 0 3 --names delta_scu_posted.txt
uv run python eyelabels/table.py eye eyelabels/m_eye_labels.csv
```

## Baseline classifier

`classifier/training_set.py` takes the eye-labelled stars of dataset M and 6,000 stars more than
1" from every candidate, drawn to match the labelled stars in F146 and in whether Nov 29 to 30
covers them; each labelled star keeps its eye class, its `blends.py` blend probability and the
OGLE-IV type of a catalogue match. `lightcurves/export_l2_scope.py` writes their L2 light curves in
SCOPE's DP2 layout, and SCOPE's `generate-features-rubin --release roman` computes the features,
with a cap of 48 cycles per day that keeps the 23.5 min dither period and the exposure spacing out
of the period search; the shortest eye-labelled period is 0.79 h. `classifier/train_baseline.py`
trains XGBoost on the features, predicts each star with the fold model that did not train on it,
and scores the predictions against the eye labels and, for the OGLE matches, against the OGLE
type, which the eye labels did not use. It runs in SCOPE's environment, which has XGBoost and
scikit-learn. `export_l2_scope.py --all-stars` writes all 261,475 dataset M stars, 10,000 to a
file with `--stars-per-file`, since `generate-features-rubin` reads a whole file into memory.

Over five folds the classifier gives the eye label for 88.9% of 16,791 stars, with a macro F1 of
0.85 over the seven main classes (EA, EB, EW, sinusoidal, sawtooth, long timescale and
non-variable) and 0.69 with the 40 ccd artifacts and 239 periodic stars included; it calls 0.5% of
the labelled variables and 1.1% of the non-variable sample the other way. Its errors follow the eye
labels' own uncertainty: macro F1 is 0.78 on high-confidence labels, 0.60 on medium and 0.41 on
low, and medium-confidence labels account for 513 of the 621 stars traded between EW and
sinusoidal. Against OGLE-IV, 86.7% of the 1,681 matches get a class that agrees with their OGLE
type, the same share as the eye labels: 98.7% of the δ Scuti stars, 90.1% of the RR Lyrae stars and
80.8% of the eclipsing binaries. The binaries it calls long timescale have a median OGLE period of
4.0 d, beyond the span of a block, and the 50 RR Lyrae stars it calls long timescale have only the
0.29 d of Nov 17; the eye labels call 80% and 90% of them long timescale too. The features with the
most weight are the Fourier-fit power at the best period (`family_best_f1_power`, `f1_power_MHF`,
`f1_power_LS`), then the relative harmonic amplitudes and the MHF period. Over 16,801 stars, the
features took 51 min on 8 cores, about 0.18 s per star.

`classifier/post_predictions.py` posts the out-of-fold predictions to the eye-labelled stars on
orcus: every class with probability of at least 0.1, in the SCoPe taxonomy, marked ml, with origin
"scope xgboost baseline 2026-12-11" and without the poster's vote.

`classifier/disagreements.py` reads the group back from orcus and lists the stars whose eye-label
class differs from the baseline's most probable class, with links to orcus and Fritz and the net
votes on each label, so a rerun shows which stars have been reviewed.
`classifier/label_disagreements.csv` is its output for Dec 12: 1,791 of the 10,770 stars that carry
both labels. Priority 1 holds the 171 stars where a high-confidence eye label meets a baseline
probability of at least 0.7, led by EW against sinusoidal (47), EB against EW (45) and EA against
EB (41); over the whole list EW against sinusoidal accounts for 618.

`classifier/predict.py` applies a trained model to a feature table and writes each star's predicted
class and class probabilities; it runs in SCOPE's environment too. The features must come from the
same light curves as the training features. Atal's features for dataset M use one observing block
per star, and on them the model trained on ours gives the eye label for 76.9% of the training stars;
the same baseline retrained on his features gives it for 88.9% out of fold. Over all 261,475 stars
the retrained model calls 17,370 variable, 6,645 of them outside the eye-labelled set.
`post_predictions.py --origin` posts such predictions under the name of the model that made them.

`classifier/vet_local.py` checks picks against two sources of false variability. Crowded star
clusters in dataset M drift together on Nov 17: around 05:21:21 -69:28:25 the stars the model
calls non-variable change by a median 0.064 mag over the block, against 0.012 mag a few arcminutes
away. A pick is shared when its smoothed trend follows the median of those quiet stars within 30"
and 1 mag, and it leaks when a brighter-varying star on the same detector within 2.5" correlates
with it. Of the 1,601 posted Nov 17-only stars, 12 are shared; of the 721 Nov 17-only picks held
back for a period near 3.4 h (the longest a 7.1 h block allows, so any slow trend lands there),
152 are shared and 269 leak.

```
uv run python classifier/training_set.py eyelabels/m_eye_labels.csv out/m_picks.csv out/m out/m.csv stars.csv
uv run python lightcurves/export_l2_scope.py out/m_best train.parquet --stars stars.csv
ROMAN_DATA_PATH=train.parquet generate-features-rubin --release roman --all-objects --doCPU --max-freq 48 --dirname features --filename train
python classifier/train_baseline.py stars.csv features/train.parquet clf
SKYPORTAL_URL=https://orcusgate.org SKYPORTAL_TOKEN=... uv run python classifier/post_predictions.py clf/predictions.csv --shard 0 3
SKYPORTAL_URL=https://orcusgate.org SKYPORTAL_TOKEN=... uv run python classifier/disagreements.py classifier/label_disagreements.csv --predictions clf/predictions.csv
uv run python lightcurves/export_l2_scope.py out/m_best roman_m_l2_f146.parquet --all-stars out/m --stars-per-file 10000
python classifier/predict.py clf roman_M_features.parquet predictions_all.csv
uv run python classifier/vet_local.py predictions_all.csv roman_m_l2_f146_stars.csv out/m_best out/m picks.csv picks_local.csv
```

## Known limits in the Kepler field

In each filter the scatter rises toward bright stars: in F146 it is 1.3% at magnitude 21, 2% at
20, 3% at 19 and 4.5% to 5.5% at 16 to 18, against quoted errors of 0.1% to 0.5%. The von
Neumann η stays near 2 at every magnitude and the scatter is the same between consecutive 1007
visits 6 minutes apart, so it is noise from visit to visit, most likely from stars saturating
within the 240 s ramps. The 0.4″ aperture flux scatters up to 40% less than the PSF flux. Stars
brighter than about F146 16, which include most Kepler targets, are flagged or missing.

## Known limits in dataset M

The quoted errors are about 2.2 times smaller than the measured scatter, whose floor is 1.1% at
F146 20 to 21 and 1.5% to 2.5% at F146 21 to 23. Stars of F146 18 to 19.5, the LMC red clump,
scatter by 4% to 6%; the Nov 17 block is 2 to 3 times noisier than Nov 29 to 30 for stars
brighter than F146 21, and median magnitudes shift between the blocks by up to 3%, since the
detectors dried out between them. Neighbouring skycells overlap, so a star near a skycell edge
can appear in two files under different ids.

## Citation

If you use the labels or periods, please cite this repository and Atal Agrawal et al., "The Roman Source Classification
Project: V. Period Estimation and Recognition of Variable Stars in the Commissioning Data", in preparation.
