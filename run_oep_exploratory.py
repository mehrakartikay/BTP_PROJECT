"""One real I3D/CMAF seed, followed by presentation artifacts from its held-out test set."""

import argparse
import csv
from pathlib import Path

import numpy as np

from aegis_id import Config, draw_plot, execute


def presentation(root):
    path = root / "seed-0/i3d/overlap"
    with (path / "metrics.csv").open(newline="") as file:
        row = next(r for r in csv.DictReader(file)
                   if r["model"] == "D-cmaf" and r["threshold_policy"] == "youden"
                   and float(r["noise"]) == 0)
    with (path / "training_metrics.csv").open(newline="") as file:
        history = [r for r in csv.DictReader(file) if r["stage"] == "D-cmaf"]
    epochs = np.array([int(r["epoch"]) for r in history])
    draw_plot(root / "fusion-session-loss.png", "Fusion session BCE by epoch",
              "Epoch", "Session BCE", [
                  ("Train", epochs, np.array([float(r["bag_loss"]) for r in history])),
                  ("Validation", epochs, np.array([float(r["validation_bag_loss"]) for r in history])),
              ])
    lines = [
        "# Held-out test results",
        "",
        "Exploratory MSU-OEP webcam-only experiment, I3D, seed 0. "
        "Fusion checkpoint selected by validation ROC-AUC. Primary threshold selected by validation Youden J.",
        "",
        "| Metric | Held-out test | Original report |",
        "| --- | ---: | ---: |",
    ]
    references = {"accuracy": .93, "precision": .93, "recall": 1., "f1": .96}
    for key, name in (("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
                      ("f1", "F1"), ("roc_auc", "ROC-AUC")):
        reference = f"{references[key]:.0%}" if key in references else "—"
        observed = f"{float(row[key]):.1%}" if row.get(key) else "Undefined"
        lines.append(f"| {name} | {observed} | {reference} |")
    lines.extend([
        "", f"Confusion matrix counts: TN {row['tn']}, FP {row['fp']}, FN {row['fn']}, TP {row['tp']}.",
        "", "ROC and confusion matrix plots are in the seed-0/i3d/overlap directory.",
        "The BCE plot compares the fusion session loss under training mode with validation in evaluation mode.",
        "", "Annotation gaps are exploratory negatives. Ambiguous code-6 windows were excluded. "
        "Audio and OS channels were unavailable. The report used a different data protocol, "
        "so these figures are contextual. This run measures one seed on one subject-disjoint split.",
    ])
    (root / "presentation.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    execute(Config.profile(
        "research", MODE="real", DEVICE="cuda", BACKBONE="i3d",
        DATA_DIR=args.data_dir, CACHE_DIR=args.cache_dir, OUT_DIR=args.out_dir,
        SEEDS=(0,), ABLATIONS=False, RESUME=True, PLATEAU_INTERVAL=5,
    ))
    presentation(args.out_dir)


if __name__ == "__main__":
    main()
