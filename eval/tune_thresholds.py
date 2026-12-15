"""Pick a flagging threshold for each category using the DEV set only.

For each category, try thresholds from 0.05 to 0.95 and keep the one with the best
F1 on the dev set (ties go to the higher threshold, which flags less). The held-out
eval set is never used here, so its results stay an honest estimate.

Run after:  python -m eval.run_eval --split dev --mode <mode>
Then:       python -m eval.tune_thresholds --mode <mode>
"""
import argparse
import json

from app.config import settings
from app.triage import CATEGORIES, LABELS
from eval.run_eval import OUT, apply_thresholds, compute_metrics, pred_path

GRID = [round(0.05 * i, 2) for i in range(1, 20)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["hybrid", "all"], default=settings.retrieval_mode)
    args = ap.parse_args()

    preds = [json.loads(line) for line in pred_path("dev", args.mode).open()]
    best = {c: settings.flag_threshold for c in CATEGORIES}

    print(f"{'Category':<9}{'Threshold':>10}{'Dev F1':>9}{'Precision':>11}{'Recall':>8}")
    for c in LABELS:
        best_t, best_f1, best_m = settings.flag_threshold, -1.0, None
        for t in GRID:
            trial = {**best, c: t}
            m = compute_metrics(apply_thresholds(preds, trial))["per_category"][c]
            if m["f1"] >= best_f1:
                best_t, best_f1, best_m = t, m["f1"], m
        best[c] = best_t
        print(f"{c:<9}{best_t:>10}{best_f1:>9}{best_m['precision']:>11}{best_m['recall']:>8}")

    overall = compute_metrics(apply_thresholds(preds, best))
    print(f"\nDev set with tuned thresholds: macro F1 {overall['macro_f1']}, "
          f"harmful caught {overall['harmful_catch_rate']}, "
          f"clean over-flagged {overall['clean_overflag_rate']}")

    path = OUT / f"thresholds_{args.mode}.json"
    path.write_text(json.dumps(best, indent=2))
    print(f"Saved {path.relative_to(OUT.parent.parent)}")


if __name__ == "__main__":
    main()
