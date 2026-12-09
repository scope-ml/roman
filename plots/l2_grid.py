"""Grid of merged candidates, both blocks side by side on one axis (hours from each block start).

    python plots/l2_grid.py out/m.csv out/m out/m_b0 out/m_b1 [gap_hours]

Writes <out>_gNN.png, 30 stars a page, the second block shifted by gap_hours (default 19).
"""
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PER_PAGE = 30


def main():
    u = pd.read_csv(sys.argv[1])
    out = sys.argv[2]
    gap = float(sys.argv[5]) if len(sys.argv) > 5 else 19
    blocks = []
    for p in sys.argv[3:5]:
        z = np.load(f"{p}_lc.npz")
        blocks.append((z["F"], z["mjd"]))
    for page in range(int(np.ceil(len(u) / PER_PAGE))):
        sub = u.iloc[page * PER_PAGE:(page + 1) * PER_PAGE]
        fig, axs = plt.subplots(6, 5, figsize=(20, 14))
        for ax, (j, r) in zip(axs.flat, sub.iterrows()):
            for k, (F, mjd) in enumerate(blocks):
                s = int(r[f"star{k}"])
                if s < 0:
                    continue
                f = F[:, s]
                dm = -2.5 * np.log10(np.clip(f / np.nanmedian(f), 1e-3, None)) * 1000
                ax.plot((mjd - mjd[0]) * 24 + k * gap, dm, ".", ms=1, color=f"C{k}")
            lo, hi = ax.get_ylim()
            ax.set_ylim(max(lo, hi), min(lo, hi))
            ax.axvline(gap - 0.5, color="0.8", lw=0.5)
            known = r.known if isinstance(r.get("known"), str) else ""
            period = r.get("period", np.nan)
            ax.set_title(f"{j} {r.ra:.5f} {r.dec:+.5f} m={r.mag:.1f} {r.get('kinds', '')}\nP={period} {known}", fontsize=7)
            ax.tick_params(labelsize=6)
        for ax in axs.flat[len(sub):]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(f"{out}_g{page:02d}.png", dpi=72)
        plt.close(fig)


if __name__ == "__main__":
    main()
