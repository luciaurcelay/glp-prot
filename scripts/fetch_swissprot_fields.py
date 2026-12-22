#!/usr/bin/env python3
"""Download arbitrary UniProtKB fields for a query, paginated and resumable.

`/uniprotkb/stream` truncates silently on large field sets (the 19 extra per-residue
feature columns died at 7.7 MB of a ~200 MB body, leaving an unreadable gzip), so this
pages `/uniprotkb/search` with the cursor from the `Link` header, the same mechanism
`swissprot_labels.fetch_uniprot_annotated_tsv` uses — one retry-able HTTP call per 500
proteins instead of one 30-minute stream.

Resumable: rows are appended to <dest>.part and the next cursor to <dest>.cursor, so a
re-run continues instead of restarting. Writes a plain TSV, gzipping once at the end.

Stdlib only — runs on a login or CPU node without the project venv.
"""
import argparse
import gzip
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://rest.uniprot.org/uniprotkb/search"


def get_page(url, attempts=6):
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "glp-plm/0.1"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                return resp.read().decode("utf-8"), resp.headers.get("Link", "")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if i == attempts - 1:
                raise
            wait = 5 * 2 ** i
            print(f"[fetch] {type(e).__name__}: {e}; retry in {wait}s", flush=True)
            time.sleep(wait)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True, help="output .tsv.gz")
    ap.add_argument("--fields", required=True, help="comma-separated UniProt field names")
    ap.add_argument("--query", default="(reviewed:true)")
    ap.add_argument("--page-size", type=int, default=500)
    args = ap.parse_args()

    dest = Path(args.dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[fetch] {dest} already present — nothing to do")
        return
    part, cursor_file = dest.with_suffix(dest.suffix + ".part"), dest.with_suffix(dest.suffix + ".cursor")

    url = BASE + "?" + urllib.parse.urlencode(
        {"format": "tsv", "fields": args.fields, "query": args.query, "size": str(args.page_size)})
    n_rows = 0
    if cursor_file.exists() and part.exists():
        url = cursor_file.read_text().strip()
        n_rows = sum(1 for _ in part.open()) - 1
        print(f"[fetch] resuming at {n_rows:,} rows", flush=True)
        if not url:
            sys.exit("cursor file is empty but no final gzip exists — delete .part and restart")

    t0, next_log = time.time(), 50_000
    with part.open("a") as out:
        while url:
            body, link = get_page(url)
            lines = body.splitlines()
            if not lines:
                break
            if n_rows == 0 and out.tell() == 0:
                out.write(lines[0] + "\n")          # header, once
            for line in lines[1:]:
                out.write(line + "\n")
            n_rows += len(lines) - 1
            m = re.search(r'<([^>]+)>;\s*rel="next"', link)
            url = m.group(1) if m else None
            out.flush()
            os.fsync(out.fileno())
            cursor_file.write_text(url or "")
            if n_rows >= next_log:
                print(f"[fetch] {n_rows:,} rows  {(time.time()-t0)/60:.1f} min", flush=True)
                next_log += 50_000

    print(f"[fetch] {n_rows:,} rows downloaded; gzipping", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".gztmp")
    with part.open("rb") as fin, gzip.open(tmp, "wb") as fout:
        shutil.copyfileobj(fin, fout, 1 << 20)
    with gzip.open(tmp) as f:                        # verify before committing
        while f.read(1 << 24):
            pass
    tmp.rename(dest)
    part.unlink()
    cursor_file.unlink(missing_ok=True)
    print(f"[fetch] wrote {dest} ({dest.stat().st_size/2**20:.1f} MB, {n_rows:,} rows)")


if __name__ == "__main__":
    main()
