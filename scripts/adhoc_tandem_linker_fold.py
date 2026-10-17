#!/usr/bin/env python
"""Ad hoc: fold seq-GGGGG-seq tandem constructs with ESMFold2 to probe whether a coiled-coil
steered/pepcoil-hit sequence packs against a second copy of itself (the classic AF2-monomer
"linker trick" for approximating a homodimer, since this ESMFold2 build's
prepare_protein_features is hardcoded single-chain -- no native multimer input).

Run in the ESMFold2 venv (Python 3.12), via submit_adhoc_tandem_linker_fold.sh.
"""
import csv
import hashlib
import sys
import time
from pathlib import Path

import torch
from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model

LINKER = "G" * 25

# (label, sequence) -- 4 corrected pepcoil hits (alpha 2-5) picked for high pLDDT + high
# pepcoil probability, plus 2 controls: a "straight rod" corrected hit (low geometric bend,
# sample 1958) and a naive pepcoil miss (sample 1801) as a non-coiled-coil-sequence baseline.
TARGETS = [
    ("corr_329_a4",  "MSAQFIIVELQQQVQQLKQELSRQQVKLYRLHKQLQAQL"),
    ("corr_1718_a3", "MARGQQQAELQQRQQAAQQQLQALQKQLLTMRLQKRQLA"),
    ("corr_1955_a5", "TQRQQAQDVQQVARQLQRVEQQFQQQQRRLQHLMANPANI"),
    ("corr_1982_a5", "QNQAQKAQGKALRNRAARLLQNLQALNAALQQQTTL"),
    ("corr_1958_a5_straight", "QAQQQLDVAMEMKTLQQQTQALRQMSEHYYNQL"),
    ("naive_1801_a5_miss", "MQARDLARQLTSQAKAFKRRLELNAGQSQAIM"),
]

OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("adhoc_tandem_linker_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sha1(s):
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def main():
    print(f"[tandem] torch {torch.__version__} cuda={torch.cuda.is_available()}", flush=True)
    t0 = time.time()
    model = ESMFold2Model.from_pretrained("biohub/ESMFold2")
    if torch.cuda.is_available():
        model = model.cuda()
    model = model.eval()
    print(f"[tandem] loaded in {time.time()-t0:.1f}s", flush=True)

    rows = []
    for label, seq in TARGETS:
        for kind, construct in (("monomer", seq), ("tandem", seq + LINKER + seq)):
            t1 = time.time()
            try:
                with torch.no_grad():
                    out = model.infer_protein(construct, num_loops=3, num_sampling_steps=20)
                pdb_text = model.output_to_pdb(out)
                pdb_path = OUT_DIR / f"{label}__{kind}.pdb"
                pdb_path.write_text(pdb_text)

                def scalar(key, scale=1.0):
                    try:
                        v = out[key]
                        return float(v.float().mean()) * scale if v is not None else None
                    except Exception:
                        return None

                rec = {
                    "label": label, "kind": kind, "length": len(construct),
                    "plddt": scalar("plddt", 100.0), "ptm": scalar("ptm"),
                    "seq_sha1": sha1(construct), "elapsed_s": time.time() - t1,
                    "pdb_path": str(pdb_path),
                }
                print(f"[tandem] {label} {kind}: pLDDT={rec['plddt']:.1f} pTM={rec['ptm']:.3f} "
                      f"({rec['elapsed_s']:.1f}s) -> {pdb_path}", flush=True)
            except Exception as e:
                rec = {"label": label, "kind": kind, "length": len(construct),
                       "plddt": None, "ptm": None, "seq_sha1": sha1(construct),
                       "elapsed_s": time.time() - t1, "pdb_path": "",
                       "error": f"{type(e).__name__}: {e}"[:300]}
                print(f"[tandem] {label} {kind}: ERROR {rec.get('error')}", flush=True)
            rows.append(rec)

    csv_path = OUT_DIR / "tandem_linker_results.csv"
    fieldnames = ["label", "kind", "length", "plddt", "ptm", "seq_sha1", "elapsed_s",
                  "pdb_path", "error"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            for k in fieldnames:
                r.setdefault(k, "")
            w.writerow(r)
    print(f"[tandem] wrote {csv_path}")


if __name__ == "__main__":
    main()
