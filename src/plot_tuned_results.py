"""Create a figure comparing the tuned model results.

Run from the project root:
    uv run python src/plot_tuned_results.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


RESULTS_FILE = Path("results/tuned_model_comparison.csv")
OUTPUT_FILE = Path("results/tuned_model_metrics.png")


def main() -> None:
    results = pd.read_csv(RESULTS_FILE)
    results["model"] = results["model"].str.replace("_", " ").str.title()

    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]

    figure, axis = plt.subplots(figsize=(9, 5.5))
    x_positions = range(len(results))
    width = 0.15

    for index, (metric, label) in enumerate(zip(metrics, labels)):
        values = results[metric]
        positions = [x + (index - 2) * width for x in x_positions]
        axis.bar(positions, values, width=width, label=label)

    axis.set_xticks(list(x_positions))
    axis.set_xticklabels(results["model"])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("Tuned Model Performance on the Held-Out Test Set")
    axis.legend(ncol=3, fontsize=9)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(OUTPUT_FILE, dpi=300)
    print(f"Saved figure to: {OUTPUT_FILE.resolve()}")


if __name__ == "__main__":
    main()
