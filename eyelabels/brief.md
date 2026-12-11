# Eye-labelling Roman variables from sheets

The brief given to each labeller (Claude helpers, 400 stars each) for the cuts-route sheets drawn by
`sheets.py var`. `clean_notes.py` applies the note rules marked (*) to labels written before they were added.

The stars are variables in Roman dataset M (the LMC), observed on two days: Nov 17 (7 h) and
Nov 29 to 30 (21 h). Each sheet `EYE_DIR/cut_NN.png`
(NN = 01 to 717) holds ten stars, two per row, four panels each:

1. Light curve: magnitude change against hours. Nov 17 in blue (0 to 7 h), Nov 29 to 30 in black
   from 8 h. Down is fainter (the y axis is inverted). Some stars have only one block.
2. Fold at the period P in the panel title (the strongest Lomb-Scargle peak), with the other flux
   in orange: PSF flux for a star measured in aperture flux, aperture flux for a PSF star.
3. Fold at 2P.
4. Lomb-Scargle periodogram against period in hours (red line P, blue line 2P). The search stops
   at 48 h, so a fold at 48 h means no period was found: judge that star from the light curve.

The first panel title gives the panel number (#N), F146 magnitude, peak-to-peak amplitude and
the flux used. Panel N is on sheet N // 10 + 1.

## Label rows

One row per star, six comma-separated fields, no header:

    cut,<panel>,<class>,<confidence>,<period>,<note>

- class, one of:
  - `sawtooth`: fast rise and slow decline (RRab and Cepheid shape, also high-amplitude delta Scuti).
  - `sinusoidal`: smooth, nearly symmetric variation at P; the two cycles in the 2P fold look the same.
  - `EW`: contact binary. The 2P fold shows two minima per cycle that are sharper than the rounded
    maxima, or of slightly different depth; continuous variation.
  - `EB`: clearly unequal minima with continuous variation and rounded maxima.
  - `EA`: eclipses on a flat baseline (one eclipse is enough).
  - `long timescale`: a slow trend, hump or fade over hours to days, no repeating cycle inside the data.
  - `blend`: the orange flux shows no variation or about half or less of it (the signal comes from a neighbour).
  - `ccd artifact`: a step, jump or block offset makes the signal, or sharp-edged one-block features.
  - `periodic`: clearly periodic but too noisy to judge the shape; if weak, low confidence and note "weak".
  - `dipping`: irregular dips that are not eclipses.
- confidence: `high` when the shape is clear and the orange flux agrees; `medium` when noisy or
  only partly covered; `low` when weak or ambiguous.
- period: `alternative` when 2P is the true period (EW, EB, and EA with two equal eclipses per 2P
  cycle), else `posted`.
- note: a few words with amplitude, period and shape cues. No commas anywhere (use semicolons).
  Add:
  - "RR Lyrae candidate" for sawtooth with amplitude of about 0.2 mag or more and P of 8 to 20 h, or
    sinusoidal with amplitude 0.1 mag or more at 6 to 10 h, in stars of F146 18.8 to 20.6 (*)
    (OGLE's LMC RR Lyrae lie at F146 19.3 to 20.05); "too faint for RR Lyrae" when that shape is at F146 21 or fainter.
  - "delta Scuti candidate" for sinusoidal or sawtooth with P under 6 h brighter than F146 22; "too faint for
    delta Scuti" at F146 22 or fainter, adding "could be EW at 2P" for a sinusoid with P of 2.5 h or more (*).
  - "Cepheid candidate" for a sawtooth or smooth variation longer than a day in a star of F146 18 or brighter.
  - "Nov 17 only" or "Nov 29 to 30 only" when only one block has data.
  - "Nov 17 out of phase" only when the blue points clearly follow their own curve offset in phase.
  - Each block is normalised to its own median, so do not compare the Nov 17 level with Nov 29 to 30
    or call such an offset calibration; write "Nov 17 level not comparable" if it matters (*).
  - Do not name other panels: stars sharing a period are arcminutes apart and share it through the
    Lomb-Scargle frequency grid (*).

Decide by eye from the plots only; do not look up catalogues.

## Worked examples (sheets 1 and 2)

    cut,0,EB,high,alternative,minima 0.2 and 0.1 mag deep alternating with rounded maxima; period 13.3 h; Nov 29 to 30 only
    cut,1,blend,medium,posted,0.12 mag at 3.85 h in aperture flux; PSF flux much flatter
    cut,2,long timescale,medium,posted,rises and fades by 0.06 mag over 20 h; Nov 29 to 30 only
    cut,3,EW,high,alternative,V-shaped minima 0.45 mag deep and rounded maxima; period 9.45 h
    cut,4,sinusoidal,medium,posted,0.06 mag at 1.05 h; delta Scuti candidate
    cut,8,EA,high,posted,one eclipse 0.55 mag deep on a flat baseline; Nov 17 only
    cut,9,long timescale,high,posted,fades by 0.10 mag over 20 h; Nov 29 to 30 only
    cut,12,sinusoidal,medium,posted,0.10 mag at 3.9 h; minima sharper than maxima; could be EW at 7.9 h
    cut,13,EA,medium,posted,narrow dips 0.03 mag deep on a curved baseline
    cut,14,sawtooth,high,posted,fast rise and slow decline of 0.33 mag at 12.7 h; RR Lyrae candidate
    cut,16,EW,medium,alternative,minima sharper than maxima 0.26 mag deep; period 8.9 h; too faint for RR Lyrae
    cut,18,sawtooth,high,posted,rise of 0.4 mag in 1 h then slow decline; RR Lyrae candidate; Nov 17 only

## Method

- Read two sheets per message with the Read tool, then append their 20 rows to your output file
  with a shell heredoc. If a sheet file does not exist yet, it is still being drawn: wait for it
  with `until [ -f FILE ]; do sleep 10; done` and go on.
- Do not edit any other file, post anything anywhere, commit, or ask questions.
- When done, check with python that each panel of your range appears exactly once and every line
  has six fields; fix any that do not.
- Report: counts by class and confidence, counts by period, and up to five standout stars
  (panel, F146, P, why): unusual shapes, very large amplitudes, Cepheids, flare-like brightenings,
  or anything that looks instrumental.
