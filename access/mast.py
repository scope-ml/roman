"""MAST access for Roman flight products: CAOM TAP queries, signed URLs, range reads and downloads.

retrieve_product answers with a redirect to a pre-signed S3 URL in a private bucket. The URL
works for anyone who holds it, so it is never printed or logged. S3 honours Range on GET (not
HEAD), which lets pyarrow read a Parquet footer and only the column chunks it needs.
"""
import io
import time

import pyarrow.parquet as pq
import requests

TAP = "https://mast.stsci.edu/vo-tap/api/v0.1/caom/sync"
RETRIEVE = "https://mast.stsci.edu/search/roman/api/v0.1/retrieve_product"


def tap_rows(query, maxrec=500000):
    """Run an ADQL query on MAST's CAOM TAP service and return an astropy Table."""
    from astropy.io.votable import parse_single_table

    # Without MAXREC the service truncates and reports QUERY_STATUS=OVERFLOW.
    r = requests.post(TAP, data={"LANG": "ADQL", "MAXREC": str(maxrec), "QUERY": query}, timeout=600)
    r.raise_for_status()
    return parse_single_table(io.BytesIO(r.content)).to_table()


def signed_url(filename, session, tries=4):
    for k in range(tries):
        try:
            r = session.get(RETRIEVE, params={"product_name": filename}, allow_redirects=False, timeout=120)
            if r.status_code in (301, 302, 303, 307, 308) and "Location" in r.headers:
                return r.headers["Location"]
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1))
    raise IOError(f"no signed URL for {filename}")


class RangeFile(io.RawIOBase):
    """Seekable read-only file over a URL that honours Range on GET."""

    def __init__(self, url, session, tries=4):
        self.url, self.s, self.tries, self.pos, self.nbytes = url, session, tries, 0, 0
        r = self._get("bytes=-65536")
        self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])
        self._tail, self._tail_start = r.content, self.size - len(r.content)

    def _get(self, rng):
        for k in range(self.tries):
            try:
                r = self.s.get(self.url, headers={"Range": rng}, timeout=120)
                if r.status_code == 206:
                    self.nbytes += len(r.content)
                    return r
            except requests.RequestException:
                pass
            time.sleep(2 * (k + 1))
        raise IOError(f"range request failed ({rng})")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        if self.pos >= self._tail_start:
            data = self._tail[self.pos - self._tail_start:end - self._tail_start]
        else:
            data = self._get(f"bytes={self.pos}-{end - 1}").content
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def read_columns(filename, columns, session=None):
    """Return (table, bytes transferred) for the named columns of one MAST Parquet product.

    The table keeps the file's key-value metadata, which holds the visit time
    (roman.meta.coadd_info.time_mean) of a skycell catalog.
    """
    s = session or requests.Session()
    f = RangeFile(signed_url(filename, s), s)
    pf = pq.ParquetFile(f, pre_buffer=True)
    table = pf.read(columns=columns).replace_schema_metadata(pf.schema_arrow.metadata)
    return table, f.nbytes


def download(filename, out, session=None, magic=b"PAR1"):
    """Download one MAST product to `out`; return its size in bytes.

    `magic` is the expected start of the file (Parquet by default; b"#ASD" for ASDF).
    """
    s = session or requests.Session()
    url = signed_url(filename, s)
    tmp = out.with_suffix(out.suffix + ".part")
    with s.get(url, timeout=300, stream=True) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    with open(tmp, "rb") as fh:
        if fh.read(len(magic)) != magic:
            tmp.unlink()
            raise IOError(f"{filename}: unexpected file type")
    tmp.rename(out)
    return out.stat().st_size
