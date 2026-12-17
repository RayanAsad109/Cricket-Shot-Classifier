"""
Computes every number in the results table from the five CSVs.
The human evaluation subset is the full test set (20 images), so each approach is scored once,
on the same 20 images. Unknown (symbolic) and INVALID (LLM) predictions count as wrong.
"""
from math import sqrt

import pandas as pd


def load(path, column):
    """Read one CSV into a Series: Example ID -> lowercase label."""
    return pd.read_csv(path).set_index("Example ID")[column].str.strip().str.lower()


gt = load("eval/ground_truth.csv", "Ground Truth")
approaches = {
    "Human baseline": load("eval/human_eval.csv", "Human Prediction"),
    "Algorithmic (symbolic.py)": load("eval/symbolic_eval.csv", "Algorithmic Prediction"),
    "Deep learning (MobileNetV2)": load("eval/ml_eval.csv", "Deep Learning Prediction"),
    "LLM (gemma4:e4b)": load("eval/llm_eval.csv", "LLM Prediction"),
}
CLASSES = sorted(gt.unique())


def per_class_f1(y_true, y_pred):
    f1s = {}
    for c in CLASSES:
        tp = ((y_pred == c) & (y_true == c)).sum()
        fp = ((y_pred == c) & (y_true != c)).sum()
        fn = ((y_pred != c) & (y_true == c)).sum()
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s[c] = 2 * p * r / (p + r) if p + r else 0.0
    return f1s


def wilson_interval(correct, n, z=1.96):
    """95% Wilson confidence interval for an accuracy of correct/n (better than +/- for small n)."""
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


summary = []
for name, preds in approaches.items():
    ids = [i for i in gt.index if i in preds.index]
    y_true, y_pred = gt.loc[ids], preds.loc[ids]
    f1s = per_class_f1(y_true, y_pred)
    accuracy = (y_true == y_pred).mean()
    macro_f1 = sum(f1s.values()) / len(f1s)
    no_answer = y_pred.isin(["unknown", "invalid"]).sum()
    lo, hi = wilson_interval(int((y_true == y_pred).sum()), len(ids))
    summary.append({"approach": name, "n": len(ids), "accuracy": round(accuracy, 3),
                    "95% CI": f"{lo:.2f}-{hi:.2f}",
                    "macro-F1": round(macro_f1, 3), "Unknown/INVALID": int(no_answer)})

    print(f"\n{name} (n = {len(ids)})")
    print(f"  accuracy: {accuracy:.3f} (95% CI {lo:.2f}-{hi:.2f})   macro-F1: {macro_f1:.3f}   Unknown/INVALID outputs: {no_answer}")
    print("  per-class F1:", {k: round(float(v), 3) for k, v in f1s.items()})
    print("  confusion matrix (rows = true, cols = predicted):")
    print("    " + pd.crosstab(y_true, y_pred).to_string().replace("\n", "\n    "))

print("\nLabel distribution, full test set vs human subset (identical: the subset IS the full test set):")
print(pd.DataFrame({"full": gt.value_counts(), "subset": gt.loc[approaches["Human baseline"].index].value_counts()}).to_string())

print("\n=== Results table (human subset = full test set, n = 20) ===")
print(pd.DataFrame(summary).to_string(index=False))
