#!/usr/bin/env python
"""Re-execute the published DeepSol1 predictor and check it against its paper.

Loads Khurana et al.'s deposited sequence-only model into PyTorch
(`glp_plm/eval/deepsol_published.py` explains the port and its two ambiguities), resolves
the convolution convention on the DeepSol validation split, then reports test accuracy
against the published 0.771.

This is a VERIFICATION script first: if the printed test accuracy is near 0.771 the port
is sound and the model can be used as an independent solubility oracle; if it is near 0.5
the port is wrong and nothing downstream should use it. Read that number before trusting
any score this model produces.

With --score-csv it instead scores an arbitrary sequence column (e.g. a steering run's
generations) and writes the probabilities beside it.

Usage:
  python scripts/run_published_deepsol.py
  python scripts/run_published_deepsol.py --score-csv runs/<run>/expB_diffmean_gravy.csv \\
      --sequence-column sequence --out-csv /tmp/scored.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from glp_plm.eval.deepsol_published import (PUBLISHED_ACCURACY, DeepSol1, build_vocab,
                                            deepsol_dir, encode, model_path)
from glp_plm.eval.property_benchmarks import load_deepsol
from glp_plm.utils import get_device


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark-root", default=None)
    ap.add_argument("--which", default="deepsol1",
                    help="deposited model to load; only deepsol1 is sequence-only")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out-dir", default="runs/published_deepsol")
    ap.add_argument("--score-csv", default=None,
                    help="also score a CSV of sequences with the verified model")
    ap.add_argument("--sequence-column", default="sequence")
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args()

    device = args.device or get_device()
    data_dir = deepsol_dir(args.benchmark_root)
    mpath = model_path(args.benchmark_root, args.which)
    if not mpath.exists():
        raise SystemExit(f"{mpath} not found. Re-run scripts/fetch_property_benchmarks.sh "
                         "(it now extracts results/models/ as well).")

    # The vocabulary is fit on train_src, exactly as their preprocessing did.
    vocab = build_vocab(data_dir / "train_src")
    print(f"vocabulary (tokenizer order, most frequent first): "
          f"{''.join(sorted(vocab, key=lambda c: vocab[c]))}")
    nb_words = max(vocab.values()) + 3
    folded = [c for c, i in vocab.items() if i + 3 >= nb_words]
    print(f"nb_words={nb_words}; folded into OOV by their pipeline: {folded}")

    val = load_deepsol(args.benchmark_root, subset="val")
    test = load_deepsol(args.benchmark_root, subset="test")
    print(f"val n={len(val)}  test n={len(test)}  device={device}\n")

    print("resolving the convolution convention on VALIDATION:")
    model, report = DeepSol1.load_best_on_validation(
        mpath, list(val.sequences), list(val.targets), vocab, device=device)

    from sklearn.metrics import accuracy_score, roc_auc_score

    x_test = encode(list(test.sequences), vocab)
    probs = model.predict_encoded(x_test, batch_size=args.batch_size)
    y = np.asarray(test.targets, dtype=int)
    pred = probs.argmax(axis=-1)
    acc = float(accuracy_score(y, pred))
    auc = float(roc_auc_score(y, probs[:, 1]))

    print(f"\nTEST accuracy {acc:.4f}   (published {PUBLISHED_ACCURACY})")
    print(f"TEST ROC-AUC  {auc:.4f}")
    gap = abs(acc - PUBLISHED_ACCURACY)
    verdict = ("PORT VERIFIED" if gap <= 0.02 else
               "CLOSE, inspect before use" if gap <= 0.05 else
               "PORT WRONG -- do not use this model as an oracle")
    print(f"verdict: {verdict} (|gap| = {gap:.4f})")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"model": args.which, "model_path": str(mpath),
               "vocab_tokenizer_order": {c: int(i) for c, i in vocab.items()},
               "folded_into_oov": folded, "nb_words": int(nb_words),
               "convention_search": report,
               "test": {"n": int(len(y)), "accuracy": acc, "auc": auc,
                        "published_accuracy": PUBLISHED_ACCURACY, "gap": gap,
                        "verdict": verdict}}
    (out / "published_deepsol_verification.json").write_text(json.dumps(payload, indent=2))
    print(f"wrote {out / 'published_deepsol_verification.json'}")

    if args.score_csv:
        if gap > 0.05:
            raise SystemExit("refusing to score sequences with an unverified port")
        rows = list(csv.DictReader(Path(args.score_csv).open(newline="")))
        seqs = [r.get(args.sequence_column, "") for r in rows]
        keep = [i for i, s in enumerate(seqs) if s and s.strip()]
        p = model.predict([seqs[i] for i in keep], vocab, batch_size=args.batch_size)
        for i, prob in zip(keep, p):
            rows[i]["deepsol1_soluble_prob"] = f"{prob:.6f}"
        dest = Path(args.out_csv or (out / (Path(args.score_csv).stem + "_deepsol1.csv")))
        with dest.open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print(f"scored {len(keep)} sequences -> {dest}")


if __name__ == "__main__":
    main()
