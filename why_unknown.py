"""
Diagnostic only: for every image the algorithm called Unknown, report why.
Does NOT change any results or any CSV.
"""
import os
import cv2
import mediapipe as mp
import pandas as pd

TEST_FOLDER = "dataset/test"
df = pd.read_csv("eval/symbolic_eval.csv")
unknown_ids = df[df["Algorithmic Prediction"].str.lower() == "unknown"]["Example ID"].tolist()

paths = {}
for c in os.listdir(TEST_FOLDER):
    d = os.path.join(TEST_FOLDER, c)
    if os.path.isdir(d):
        for n in os.listdir(d):
            paths[n] = (c, os.path.join(d, n))

strict = mp.solutions.pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
loose = mp.solutions.pose.Pose(static_image_mode=True, min_detection_confidence=0.1)

for name in unknown_ids:
    cls, path = paths[name]
    img = cv2.imread(path)
    if img is None:
        print(f"{name} [{cls}]: image could not be read")
        continue
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    found_default = strict.process(rgb).pose_landmarks is not None
    found_loose = loose.process(rgb).pose_landmarks is not None
    print(f"{name} [{cls}]: {w}x{h}px, person found at 0.5 confidence: {found_default}, at 0.1: {found_loose}")
