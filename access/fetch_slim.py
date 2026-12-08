"""Fetch the light-curve columns of Roman visit catalogs into slim local Parquet files.

    python access/fetch_slim.py m_l3.tsv slim $(cat m_full.txt) --workers 8

Reads `obs_id` (first tab-separated column of a list_catalogs.py table) for the requested
skycells and writes `<outdir>/<skycell>/<obs_id>_cat.parquet` with only COLUMNS plus the file
metadata, which carries roman.meta.coadd_info.time_mean for var_pipeline.py. Skycells are
fetched in the order given, so each can be processed as soon as it is complete.
"""
import argparse
import concurrent.futures as cf
import pathlib
import sys
import time

import pyarrow.parquet as pq
import requests

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mast import read_columns  # noqa: E402

COLUMNS = ["ra_psf", "dec_psf", "aper04_flux", "aper04_flux_err",
           "psf_flux", "psf_flux_err", "psf_flags", "image_flags"]


def slim(obs_id, out):
    table, nbytes = read_columns(f"{obs_id}_cat.parquet", COLUMNS, requests.Session())
    tmp = out.with_suffix(".part")
    pq.write_table(table, tmp)
    tmp.rename(out)
    return nbytes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tsv")
    ap.add_argument("outdir", type=pathlib.Path)
    ap.add_argument("skycells", nargs="+")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    todo = []
    for line in open(args.tsv):
        obs_id = line.split("\t")[0].strip()
        sky = next((c for c in args.skycells if f"_{c}_" in obs_id), None)
        if sky:
            out = args.outdir / sky / f"{obs_id}_cat.parquet"
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                todo.append((obs_id, out))
    # One skycell at a time, so each can be processed as soon as it is complete
    todo.sort(key=lambda item: (args.skycells.index(item[1].parent.name), item[0]))
    print(f"{len(todo)} catalogs to fetch for {len(args.skycells)} skycells", flush=True)

    def one(item):
        t = time.time()
        try:
            return item[0], slim(*item), time.time() - t
        except Exception as e:  # keep going; a rerun picks up what failed
            return item[0], e, time.time() - t

    failed, nbytes, t0 = 0, 0, time.time()
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for k, (obs_id, res, dt) in enumerate(ex.map(one, todo), 1):
            if isinstance(res, Exception):
                failed += 1
                print(f"FAIL {obs_id}: {type(res).__name__}", flush=True)
            else:
                nbytes += res
            if k <= 16 or k % 50 == 0 or k == len(todo):
                rate = k / (time.time() - t0) * 3600
                print(f"{k}/{len(todo)} done, {failed} failed, {nbytes / 1e9:.2f} GB, {rate:.0f} catalogs/h, last {dt:.0f} s", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
