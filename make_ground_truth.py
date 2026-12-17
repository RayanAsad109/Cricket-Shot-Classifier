"""
Builds eval/ground_truth.csv from the test folder layout dataset/test/<class>/<image>,
and picks a reproducible random human-evaluation subset (eval/human_subset.txt).
"""
import csv
import os
import random
import sys

TEST_FOLDER = "dataset/test"
HUMAN_SUBSET_SIZE = 40   # rubric: 20-50 examples
SEED = 211               # fixed so the subset can be reproduced

rows = []
seen = {}
for class_name in sorted(os.listdir(TEST_FOLDER)):
    class_folder = os.path.join(TEST_FOLDER, class_name)
    if not os.path.isdir(class_folder):
        continue
    for image_name in sorted(os.listdir(class_folder)):
        if image_name in seen:
            sys.exit(f"Duplicate filename across classes: {image_name} "
                     f"({seen[image_name]} and {class_name}). Rename one so Example IDs are unique.")
        seen[image_name] = class_name
        rows.append((image_name, class_name))

os.makedirs("eval", exist_ok=True)
with open("eval/ground_truth.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Example ID", "Ground Truth"])
    w.writerows(rows)

random.seed(SEED)
subset = random.sample([r[0] for r in rows], min(HUMAN_SUBSET_SIZE, len(rows)))
with open("eval/human_subset.txt", "w") as f:
    f.write("\n".join(subset))

print(f"Wrote {len(rows)} ground-truth rows and a {len(subset)}-image human subset (seed {SEED}).")
