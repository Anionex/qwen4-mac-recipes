"""Compare matching Splash teacher-logits windows across activation modes."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(reference, candidate, ends, rows, vocab):
    if rows < 1 or vocab < 2 or len(set(ends)) != len(ends) or any(n < rows for n in ends):
        raise ValueError("Invalid teacher-forced window dimensions.")
    windows = []
    for end in ends:
        arrays = []
        for prefix in (reference, candidate):
            path = Path(f"{prefix}-{end}.f32")
            if path.stat().st_size != rows * vocab * 4:
                raise ValueError(f"Unexpected logits size at {path}")
            x = np.memmap(path, mode="r", dtype="<f4", shape=(rows, vocab))
            arrays.append(x)
        kls, matches = [], []
        for a, b in zip(*arrays):
            def log_probs(row):
                v = row.astype(np.float64)
                if not np.isfinite(v).all():
                    raise ValueError("Non-finite teacher logits.")
                v -= v.max()
                return v - np.log(np.exp(v).sum())
            p, q = log_probs(a), log_probs(b)
            kls.append(float(np.sum(np.exp(p) * (p - q))))
            matches.append(bool(a.argmax() == b.argmax()))
        windows.append(dict(end=end, positions=rows, mean_kl_nats=float(np.mean(kls)), top1_matches=sum(matches)))
    return dict(reference=str(reference), candidate=str(candidate), windows=windows, positions=rows * len(ends),
                mean_kl_nats=float(np.mean([w["mean_kl_nats"] for w in windows])),
                top1_matches=sum(w["top1_matches"] for w in windows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--ends", type=int, nargs="+", required=True)
    parser.add_argument("--rows", type=int, required=True, help="rows per dump including final prefill logits")
    parser.add_argument("--vocab", type=int, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.reference, args.candidate, args.ends, args.rows, args.vocab), indent=2))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
