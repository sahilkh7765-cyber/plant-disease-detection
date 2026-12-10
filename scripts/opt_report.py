"""Collect the field-optimisation results into outputs/opt_comparison.md and .csv.

Reads opt_metrics.json from outputs/efficientnet (old Model A) and every outputs/opt_<name>[_s43|_s44] run.
Seed repeats are summarised as mean ± std over the seeds that exist.
Also prints per-class PlantDoc field-val accuracy for the classes that got no background pasting.
Run: python scripts/opt_report.py
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.dataset import make_split  # noqa: E402

RUN_ORDER = ["baseline", "strongaug", "bgpaste", "strongaug_bg", "strongaug_bg_ls"]
NO_PASTE_IN_PLANTDOC = ["Corn_(maize)___Common_rust_", "Grape___Black_rot", "Peach___healthy"]


def pct(v):
    return None if v is None else 100 * v


def row(name, m):
    r = {"run": name}
    for s, short in (("pv_test_grouped", "pv"), ("field_val", "fval"), ("field_test", "ftest")):
        if s in m:
            r[f"{short}_acc"] = pct(m[s]["accuracy"])
            r[f"{short}_f1"] = m[s]["macro_f1"]
            r[f"{short}_ece"] = m[s]["ece"]
            r[f"{short}_correct_flagged"] = pct(m[s]["correct_flagged"])
            r[f"{short}_wrong_flagged"] = pct(m[s]["wrong_flagged"])
    return r


def per_class_field_val(run_dir):
    f = run_dir / "logits_field_val.npz"
    if not f.exists():
        return {}
    d = np.load(f)
    names = make_split()["class_names"]
    pred = d["logits"].argmax(1)
    out = {}
    for cls in NO_PASTE_IN_PLANTDOC:
        k = names.index(cls)
        sel = d["labels"] == k
        out[cls] = f"{(pred[sel] == k).mean():.0%} of {sel.sum()}"
    return out


def main():
    rows = []
    a = config.OUTPUT_DIR / "efficientnet" / "opt_metrics.json"
    if a.exists():
        rows.append(row("Model A (old; trained on random split, so its grouped-PV-test number is contaminated)", json.loads(a.read_text())))
    seeds = defaultdict(list)
    for d in sorted(config.OUTPUT_DIR.glob("opt_*")):
        if d.name.endswith("_subset") or not (d / "opt_metrics.json").exists():
            continue
        name = d.name[4:]
        base = re.sub(r"_s\d+$", "", name)
        r = row(name, json.loads((d / "opt_metrics.json").read_text()))
        rows.append(r)
        seeds[base].append(r)

    df = pd.DataFrame(rows)
    df.to_csv(config.OUTPUT_DIR / "opt_comparison.csv", index=False)

    # every header names its eval set; "flagged" = share of correct / wrong answers that get the <0.70 warning
    has_test = "ftest_acc" in df
    head = ["Run", "Grouped PV test acc", "Grouped PV test macro F1", "Field-val acc", "Field-val ECE",
            "Field-val correct flagged", "Field-val wrong flagged"]
    if has_test:
        head += ["Field-test acc", "Field-test macro F1", "Field-test ECE", "Field-test correct flagged",
                 "Field-test wrong flagged"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["run"], f"{r.get('pv_acc', float('nan')):.2f}%", f"{r.get('pv_f1', float('nan')):.4f}",
                 f"{r['fval_acc']:.2f}%", f"{r['fval_ece']:.3f}", f"{r['fval_correct_flagged']:.1f}%",
                 f"{r['fval_wrong_flagged']:.1f}%"]
        if has_test:
            if r.get("ftest_acc") is not None and not np.isnan(r["ftest_acc"]):
                cells += [f"{r['ftest_acc']:.2f}%", f"{r['ftest_f1']:.4f}", f"{r['ftest_ece']:.3f}",
                          f"{r['ftest_correct_flagged']:.1f}%", f"{r['ftest_wrong_flagged']:.1f}%"]
            else:
                cells += ["-"] * 5
        lines.append("| " + " | ".join(cells) + " |")

    summary = []
    for base, rs in seeds.items():
        if len(rs) > 1:
            v = np.array([r["fval_acc"] for r in rs])
            p = np.array([r["pv_acc"] for r in rs])
            e = np.array([r["fval_ece"] for r in rs])
            line = (f"- **{base}** over {len(rs)} seeds: field-val {v.mean():.2f} ± {v.std(ddof=1):.2f}% "
                    f"(min {v.min():.2f}, max {v.max():.2f}); field-val ECE {e.mean():.3f} ± {e.std(ddof=1):.3f}; "
                    f"grouped PV test {p.mean():.2f} ± {p.std(ddof=1):.2f}%")
            if all("ftest_acc" in r for r in rs):
                t = np.array([r["ftest_acc"] for r in rs])
                line += f"; field-test {t.mean():.2f} ± {t.std(ddof=1):.2f}%"
            summary.append(line)

    md = "\n".join(lines + ([""] + summary if summary else []))
    (config.OUTPUT_DIR / "opt_comparison.md").write_text(md, encoding="utf-8")
    print(md)

    print("\nPer-class field-val accuracy, classes that got NO background pasting (PlantDoc covers these 3):")
    for name in ["efficientnet"] + [f"opt_{r}" for r in RUN_ORDER]:
        pc = per_class_field_val(config.OUTPUT_DIR / name)
        if pc:
            print(f"  {name:24s} " + " | ".join(f"{c.split('___')[0][:6]} {c.split('___')[1][:12]}: {v}" for c, v in pc.items()))


if __name__ == "__main__":
    main()
