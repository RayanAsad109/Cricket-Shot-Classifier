"""Runs classify_shot from symbolic.py over the whole test set -> eval/symbolic_eval.csv"""
import os
import pandas as pd
from symbolic import classify_shot

TEST_FOLDER = "dataset/test"
preds = []
for class_name in sorted(os.listdir(TEST_FOLDER)):
    folder = os.path.join(TEST_FOLDER, class_name)
    if not os.path.isdir(folder):
        continue
    for name in sorted(os.listdir(folder)):
        preds.append({"Example ID": name,
                      "Algorithmic Prediction": classify_shot(os.path.join(folder, name))})
os.makedirs("eval", exist_ok=True)
pd.DataFrame(preds).to_csv("eval/symbolic_eval.csv", index=False)
print(f"Saved {len(preds)} predictions to eval/symbolic_eval.csv")
