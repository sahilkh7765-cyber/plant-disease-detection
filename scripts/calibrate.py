"""Temperature scaling for one 38-class checkpoint (step f of the field optimisation).

Two temperatures, reported separately:
- T_pv    fitted on the grouped PlantVillage VAL split (the main, pre-agreed one)
- T_field fitted on PlantDoc field-val (PlantDoc "train" images, never trained on)
ECE before/after on the grouped PlantVillage test and, with --final, on the held-out PlantDoc field-test.
(On field-val itself T_field is in-sample, so that row is labelled as such.)

Writes <run dir>/calibration.json.
Run: python scripts/calibrate.py outputs/opt_<name>/best.pth [--final]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.field_eval import fit_temperature, get_logits, metrics  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt")
    parser.add_argument("--final", action="store_true", help="also report on the held-out PlantDoc field-test")
    args = parser.parse_args()
    ck = Path(args.ckpt)

    t_pv = fit_temperature(*get_logits(ck, "pv_val_grouped"))
    t_field = fit_temperature(*get_logits(ck, "field_val"))
    print(f"T_pv (grouped PlantVillage val) = {t_pv:.3f}   T_field (PlantDoc field-val) = {t_field:.3f}")

    sets = ["pv_test_grouped", "field_val"] + (["field_test"] if args.final else [])
    out = {"T_pv": t_pv, "T_field": t_field, "results": {}}
    for s in sets:
        logits, labels = get_logits(ck, s)
        out["results"][s] = {}
        for name, t in (("none", 1.0), ("T_pv", t_pv), ("T_field", t_field)):
            m = metrics(logits, labels, t)
            out["results"][s][name] = m
            note = "  (in-sample for T_field)" if s == "field_val" and name == "T_field" else ""
            print(f"{s:16s} {name:8s} acc {m['accuracy']:.4f}  ECE {m['ece']:.4f}  "
                  f"correct flagged {m['correct_flagged']:.3f}  wrong flagged {m['wrong_flagged']:.3f}{note}")
    (ck.parent / "calibration.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
