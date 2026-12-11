# Shapes of the blends

The brief given to the Claude helpers who labelled the shapes of the blends on the sheets drawn for
`blends.py merge` (`sheets.py var` and `sheets.py dip` on the blends' names).

These 303 stars were labelled `blend`: their PSF light curve (orange in the fold or zoom panel) carries
about a quarter of the aperture variation, so the varying star is an unresolved or neighbouring star.
They keep `blend` as a second class. Label the shape of the black and blue aperture light curve; ignore
the orange flux except to mention it in the note.

## Variable sheets (`var_NN.png`, NN = 01 to 24)

Read `eyelabels/brief.md` first: the panels, classes, confidence, period
and note rules are the same, with these changes.

- Rows start with `var` and use the panel number in the panel title (#N): `var,<panel>,<class>,<confidence>,<period>,<note>`.
  Sheets 1 to 12 hold panels 0 to 118; sheets 13 to 24 hold panels 120 to 239.
- Do not use the class `blend`. Use `ccd artifact` only for steps or block offsets, as in the brief.
- Confidence describes the shape in the aperture flux; the weak orange flux does not lower it.
- Do not add "RR Lyrae candidate", "too faint for RR Lyrae", "delta Scuti candidate" or "Cepheid candidate":
  the varying star's brightness is unknown, so the magnitude rules do not apply.
- Do add "Nov 17 only", "Nov 29 to 30 only", "could be EW at X h" and the other shape cues.

## Dip sheets (`dip_NN.png`, NN = 01 to 07, panels 0 to 63)

Each star has four panels: the light curve with a running median in red (Nov 17 blue, Nov 29 to 30 black
from 8 h); a zoom on the deepest dip with the PSF flux in orange; the fold at the best box-search (BLS)
period; and the BLS signal-to-noise against period. The BLS fold is often noise: trust it only when it
shows two or more separate dips lining up.

- Rows: `dip,<panel>,<class>,<confidence>,<period>,<note>` with period always `none`.
- Classes: `EA` (an eclipse on a flat baseline; one is enough), `EB`, `EW`, `long timescale` (a slow
  fade or rise with no repeating dip), `ccd artifact` (a step, block offset or sharp-edged one-block
  feature), `dipping` (irregular dips that are not eclipses), `sawtooth`, `sinusoidal`.
- Notes as in the brief: depth, duration, shape (V-shaped, flat-bottomed, ingress or egress only), a
  second eclipse and its time if seen, block coverage. No commas.

## Method

- Read two sheets per message with the Read tool, then append their rows to your output file with a shell heredoc.
- Do not edit any other file, post anything anywhere, commit, or ask questions.
- When done, check with python that each panel of your range appears exactly once and every line has six
  fields; fix any that do not.
- Report counts by class and confidence, and up to five standout stars (panel, why).
