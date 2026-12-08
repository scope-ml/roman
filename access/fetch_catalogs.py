"""Download whole `<obs_id>_cat.parquet` files for the skycells named, from a list_catalogs.py table.

    python access/fetch_catalogs.py m_l3.tsv catalogs 082m68x59y34 --workers 4

Writes `<outdir>/<skycell>/<obs_id>_cat.parquet`. fetch_slim.py reads only the light-curve
columns, about a tenth of each file, and suits most uses.
"""
import argparse
import concurrent.futures as cf
import pathlib
import sys
import time

import requests

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mast import download  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tsv")
    ap.add_argument("outdir", type=pathlib.Path)
    ap.add_argument("skycells", nargs="+")
    ap.add_argument("--workers", type=int, default=4)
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
    print(f"{len(todo)} catalogs to fetch", flush=True)

    def one(item):
        t = time.time()
        try:
            return item[0], download(f"{item[0]}_cat.parquet", item[1], requests.Session()), time.time() - t
        except Exception as e:  # keep going; a rerun picks up what failed
            return item[0], e, time.time() - t

    failed = 0
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for k, (obs_id, res, dt) in enumerate(ex.map(one, todo), 1):
            if isinstance(res, Exception):
                failed += 1
                print(f"FAIL {obs_id}: {type(res).__name__}", flush=True)
            if k % 25 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} done, {failed} failed, last {dt:.0f} s", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
