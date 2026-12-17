"""
Lets a person label the human-evaluation subset. Shows ONLY the image (never the folder name
or true label), in shuffled order, and writes eval/human_eval.csv.

Keys: number = choose that shot, b = go back and redo the previous image, q = quit (progress saved).
The terminal prints what you chose after every press so a wrong key is easy to spot.
"""
import csv
import os
import random
import cv2

TEST_FOLDER = "dataset/test"
LABELS = sorted(d for d in os.listdir(TEST_FOLDER) if os.path.isdir(os.path.join(TEST_FOLDER, d)))

with open("eval/human_subset.txt") as f:
    subset = [line.strip() for line in f if line.strip()]

# find each image's path without ever displaying its class
paths = {}
for c in LABELS:
    for name in os.listdir(os.path.join(TEST_FOLDER, c)):
        paths[name] = os.path.join(TEST_FOLDER, c, name)

out_path = "eval/human_eval.csv"
done = {}
if os.path.exists(out_path):
    with open(out_path) as f:
        done = {r["Example ID"]: r["Human Prediction"] for r in csv.DictReader(f)}

todo = [n for n in subset if n not in done]
random.shuffle(todo)

print("Keys:", {str(i + 1): lab for i, lab in enumerate(LABELS)}, "| b = undo, q = quit")

i = 0
while i < len(todo):
    name = todo[i]
    img = cv2.imread(paths[name])
    if img.shape[0] > 800:  # shrink tall images so they fit on screen
        scale = 800 / img.shape[0]
        img = cv2.resize(img, None, fx=scale, fy=scale)
    cv2.imshow("Which shot is this?", img)
    key = cv2.waitKey(0) & 0xFF
    if key == ord("q"):
        break
    if key == ord("b"):
        if i > 0:
            i -= 1
            done.pop(todo[i], None)
            print("  (undone, redo the previous image)")
        continue
    idx = key - ord("1")
    if 0 <= idx < len(LABELS):
        done[name] = LABELS[idx]
        print(f"[{len(done)}/{len(subset)}] you chose: {LABELS[idx]}")
        i += 1
cv2.destroyAllWindows()

with open(out_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Example ID", "Human Prediction"])
    for k, v in done.items():
        w.writerow([k, v])
print(f"Saved {len(done)} human labels to {out_path}")
