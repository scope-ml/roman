"""Cut a square around a sky position out of Roman L2 cal images on MAST with range reads.

    uv run --group images python access/l2_cutout.py cutouts 55.481296 -47.227608 $(cat l2_ids.txt)

Each cal.asdf stores its arrays as lz4 blocks of 4 MB chunks, so a cutout needs the YAML
tree (for the WCS) and the chunks that hold its rows, about 17 MB of a 207 MB file.
Writes OUTDIR/<obs_id>.fits with SCI, ERR and DQ extensions and a SIP WCS fitted to the gwcs.
"""
import argparse
import concurrent.futures as cf
import io
import pathlib
import re
import struct
import sys

import asdf
import lz4.block
import numpy as np
import requests
import roman_datamodels  # noqa: F401  (registers the Roman tags)
from astropy.io import fits

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import mast  # noqa: E402

ARRAYS = {"data": ("SCI", np.float32), "err": ("ERR", np.float16), "dq": ("DQ", np.uint32)}
CHUNK = 1 << 22


def ranged(f, a, n):
    return f._get(f"bytes={a}-{a + n - 1}").content


def block_rows(f, offset, dtype, shape, y0, y1):
    """Rows y0:y1 of an lz4-compressed ASDF block starting at `offset`."""
    hdr = ranged(f, offset, 6 + 48)
    hsize = struct.unpack(">H", hdr[4:6])[0]
    _, comp, _, used, size = struct.unpack(">I4sQQQ", hdr[6:38])
    assert comp.rstrip(b"\0") == b"lz4", comp
    item = np.dtype(dtype).itemsize
    per = CHUNK // item
    rowlen = shape[1]
    k0, k1 = (y0 * rowlen) // per, (y1 * rowlen - 1) // per
    pos, end, k, out = offset + 6 + hsize, offset + 6 + hsize + used, 0, []
    while pos < end and k <= k1:
        n = struct.unpack(">I", ranged(f, pos, 4))[0]
        if k >= k0:
            out.append(np.frombuffer(lz4.block.decompress(ranged(f, pos + 4, n)), dtype=dtype))
        pos, k = pos + 4 + n, k + 1
    flat = np.concatenate(out)
    start = y0 * rowlen - k0 * per
    return flat[start:start + (y1 - y0) * rowlen].reshape(y1 - y0, rowlen)


def cutout(obs_id, ra, dec, half, outdir):
    s = requests.Session()
    f = mast.RangeFile(mast.signed_url(f"{obs_id}_cal.asdf", s), s)
    # Read the YAML tree in pieces until its end marker; some programs' trees exceed 1 MB.
    head = b""
    while (end := head.find(b"\n...\n")) < 0:
        if len(head) > 20_000_000:
            raise ValueError("no end of the ASDF tree in the first 20 MB")
        head += ranged(f, len(head), 300000)
    end += 5
    tail = f._tail.decode(errors="replace")
    index = [int(x[2:]) for x in tail[tail.find("#ASDF BLOCK INDEX"):].splitlines() if x.startswith("- ")]
    text = head[:end].decode(errors="replace")
    # Some files store the WCS distortion coefficients in small blocks right after the tree.
    w = text[text.find("\n    wcs: "):]
    w = w[:re.search(r"\n {0,4}\w", w[10:]).start() + 10]
    nblk = max((int(x) + 1 for x in re.findall(r"source: (\d+)", w)), default=0)
    stop = end if nblk == 0 else index[nblk] if nblk < len(index) else f.size
    if len(head) < stop:
        head += ranged(f, len(head), stop - len(head))
    with asdf.open(io.BytesIO(head[:stop]), lazy_load=True, memmap=False) as af:
        node = af.tree["roman"]
        wcs = node["meta"]["wcs"]
        x, y = wcs.invert(ra, dec)
        meta = node["meta"]
        sources, shape = {}, None
        for k in ARRAYS:
            m = re.search(rf"\n  {k}: !core/ndarray-[\d.]+\n    source: (\d+)\n.*?shape: \[(\d+), (\d+)\]", text, re.S)
            sources[k], shape = int(m.group(1)), (int(m.group(2)), int(m.group(3)))
        ex, ph = meta["exposure"], meta["photometry"]
        t0, t1 = ex["start_time"].mjd, ex["end_time"].mjd
        info = dict(OBS_ID=obs_id, FILTER=str(meta["instrument"]["optical_element"]), DETECTOR=str(meta["instrument"]["detector"]),
                    MJD_STRT=t0, MJD_END=t1, MJD_MID=(t0 + t1) / 2, EXPTIME=float(ex["exposure_time"]),
                    MA_TABLE=str(ex["ma_table_name"]), NRESULT=int(ex["nresultants"]), FRAMTIME=float(ex["frame_time"]),
                    BUNIT="DN/s", PHOTMJSR=float(ph["conversion_megajanskys"]), PIXAR_SR=float(ph["pixel_area"]))
        if not (np.isfinite(x) and np.isfinite(y)):
            return obs_id, "off detector", None
        xc, yc = int(round(x)), int(round(y))
        x0, x1 = max(xc - half, 0), min(xc + half + 1, shape[1])
        y0, y1 = max(yc - half, 0), min(yc + half + 1, shape[0])
        sip = wcs.to_fits_sip(bounding_box=((x0, x1 - 1), (y0, y1 - 1)), max_pix_error=0.01, degree=None, verbose=False)
    sip["CRPIX1"] -= x0
    sip["CRPIX2"] -= y0
    hdus = [fits.PrimaryHDU(header=fits.Header({**info, "RA_TARG": ra, "DEC_TARG": dec, "X0": x0, "Y0": y0,
                                                "XPIX": x - x0, "YPIX": y - y0}))]
    for k, (name, dt) in ARRAYS.items():
        rows = block_rows(f, index[sources[k]], dt, shape, y0, y1)[:, x0:x1]
        h = fits.ImageHDU(rows.astype(np.float32) if dt == np.float16 else rows, header=sip, name=name)
        hdus.append(h)
    fits.HDUList(hdus).writeto(outdir / f"{obs_id}.fits", overwrite=True)
    return obs_id, f"x={x:.1f} y={y:.1f} {f.nbytes / 1e6:.1f} MB", info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir", type=pathlib.Path)
    ap.add_argument("ra", type=float)
    ap.add_argument("dec", type=float)
    ap.add_argument("obs_ids", nargs="+")
    ap.add_argument("--half", type=int, default=128)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    todo = [o for o in args.obs_ids if not (args.outdir / f"{o}.fits").exists()]
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(cutout, o, args.ra, args.dec, args.half, args.outdir): o for o in todo}
        for fu in cf.as_completed(futs):
            try:
                o, msg, _ = fu.result()
                print(o, msg, flush=True)
            except Exception as e:
                print(futs[fu], "FAILED", type(e).__name__, str(e)[:200], flush=True)


if __name__ == "__main__":
    main()
