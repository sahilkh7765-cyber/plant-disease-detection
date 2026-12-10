"""Evaluate 38-class checkpoints on the field-optimisation eval sets and save opt_metrics.json next to each one.

Example: python scripts/opt_eval.py outputs/opt_baseline/best.pth --sets pv_test_grouped field_val
field_test is refused unless --final is given (it is evaluated once, after the config choice is locked in).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.field_eval import EVAL_SETS, get_logits, metrics  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpts", nargs="+")
    parser.add_argument("--sets", nargs="+", default=["pv_test_grouped", "field_val"], choices=EVAL_SETS)
    parser.add_argument("--final", action="store_true", help="allow the held-out PlantDoc field_test")
    parser.add_argument("--workers", type=int, default=None, help="DataLoader workers (default: config.NUM_WORKERS)")
    args = parser.parse_args()
    if "field_test" in args.sets and not args.final:
        sys.exit("field_test is held out: pass --final only after the winning config is fixed")

    for ck in map(Path, args.ckpts):
        out_file = ck.parent / "opt_metrics.json"
        results = json.loads(out_file.read_text()) if out_file.exists() else {}
        for s in args.sets:
            results[s] = metrics(*get_logits(ck, s, workers=args.workers))
            m = results[s]
            print(f"{ck.parent.name:28s} {s:18s} n={m['n']:5d}  acc {m['accuracy']:.4f}  macroF1 {m['macro_f1']:.4f}  "
                  f"ECE {m['ece']:.4f}  correct flagged {m['correct_flagged']:.3f}  wrong flagged "
                  f"{m['wrong_flagged'] if m['wrong_flagged'] is None else round(m['wrong_flagged'], 3)}")
            out_file.write_text(json.dumps(results, indent=2))  # save after every set, in case the process is stopped
        out_file.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
