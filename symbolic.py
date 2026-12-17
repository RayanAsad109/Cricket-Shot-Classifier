import argparse
import os

import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
LM = mp_pose.PoseLandmark

# Rules and code structure written with help from Claude (Anthropic), 2026.
# Pose landmarks come from MediaPipe Pose (BlazePose, Bazarevsky et al., 2020).


T = {
    "LOW_HIP_HEIGHT": 1.1,  # hips this close to the ankles (in torso lengths) = crouched/kneeling
    "LOW_KNEE_GAP": 0.45,  # a knee this close to ankle height = knee dropped to the ground
    "SCOOP_MAX_DROP": 0.0,  # low stance + wrists above shoulders -> scoop (else sweep)
    "PULL_MAX_DROP": 0.15,  # wrists at or above ~shoulder level -> pull
    "CUT_REACH": 1.2,  # a wrist this far sideways from the shoulder line (in shoulder widths)
    "CUT_MAX_DROP": 0.6,  # ...with wrists above this depth below the shoulders -> cut
    "FLICK_MIN_DROP": 0.6,  # wrists down near hip level...
    "FLICK_MIN_OFFSET": 0.5,  # ...and shifted sideways off the hip midline -> flick
}


def extract_features(image_path):
    """Return a dict of normalized pose features, or None if the image/person can't be read."""
    image = cv2.imread(image_path)
    if image is None:
        return None
    results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if not results.pose_landmarks:
        return None
    lm = results.pose_landmarks.landmark

    def pt(name):
        p = lm[name.value]
        return np.array([p.x, p.y])  # image coords: y grows DOWNWARD

    ls, rs = pt(LM.LEFT_SHOULDER), pt(LM.RIGHT_SHOULDER)
    lh, rh = pt(LM.LEFT_HIP), pt(LM.RIGHT_HIP)
    lk, rk = pt(LM.LEFT_KNEE), pt(LM.RIGHT_KNEE)
    la, ra = pt(LM.LEFT_ANKLE), pt(LM.RIGHT_ANKLE)
    lw, rw = pt(LM.LEFT_WRIST), pt(LM.RIGHT_WRIST)

    shoulder_mid = (ls + rs) / 2
    hip_mid = (lh + rh) / 2
    wrist_mid = (lw + rw) / 2

    torso = np.linalg.norm(shoulder_mid - hip_mid)
    if torso < 1e-3:
        return None
    # side-on views squash shoulder width toward 0, so keep a floor to avoid huge ratios
    shoulder_w = max(abs(ls[0] - rs[0]), 0.5 * torso)

    return {
        # how tall the stance is: ankles-to-hips in torso lengths (standing ~1.7+, kneeling much less)
        "hip_height": ((la[1] + ra[1]) / 2 - hip_mid[1]) / torso,
        # smaller = a knee has dropped toward ankle height (kneeling)
        "knee_gap": min(la[1] - lk[1], ra[1] - rk[1]) / torso,
        # how far the hands are below the shoulders, in torso lengths (0 = shoulder level, 1 = hips)
        "wrist_drop": (wrist_mid[1] - shoulder_mid[1]) / torso,
        # how far the furthest wrist is sideways from the shoulder line, in shoulder widths
        "reach": max(abs(lw[0] - shoulder_mid[0]), abs(rw[0] - shoulder_mid[0])) / shoulder_w,
        # how far the hands sit sideways from the hip midline, in shoulder widths
        "wrist_offset": abs(wrist_mid[0] - hip_mid[0]) / shoulder_w,
    }


def classify_features(f):
    """Ordered rules. Earlier rules take priority, so the order matters."""
    # 1. Low body position: sweep (kneeling, bat low) vs scoop (crouched, bat swung up high)
    if f["hip_height"] < T["LOW_HIP_HEIGHT"] or f["knee_gap"] < T["LOW_KNEE_GAP"]:
        return "scoop" if f["wrist_drop"] < T["SCOOP_MAX_DROP"] else "sweep"

    # 2. Hands high, at or above shoulder level -> pull
    if f["wrist_drop"] < T["PULL_MAX_DROP"]:
        return "pull"

    # 3. Arms extended sideways at chest height -> cut
    if f["reach"] > T["CUT_REACH"] and f["wrist_drop"] < T["CUT_MAX_DROP"]:
        return "cut"

    # 4. Hands low and pulled across to one side of the body -> flick
    if f["wrist_drop"] >= T["FLICK_MIN_DROP"] and f["wrist_offset"] > T["FLICK_MIN_OFFSET"]:
        return "flick"

    # 5. Otherwise: upright, hands in front of the body -> drive
    return "drive"


def classify_shot(image_path):
    """Takes an image path and returns one of: cut, drive, flick, pull, scoop, sweep, or Unknown."""
    feats = extract_features(image_path)
    if feats is None:
        return "Unknown"
    return classify_features(feats)


def evaluate_folder(folder):
    """Accuracy + confusion counts on a folder laid out as <folder>/<class>/<image>."""
    import pandas as pd

    rows = []
    for class_name in sorted(os.listdir(folder)):
        class_dir = os.path.join(folder, class_name)
        if not os.path.isdir(class_dir):
            continue
        for name in sorted(os.listdir(class_dir)):
            rows.append((class_name.lower(), classify_shot(os.path.join(class_dir, name)).lower()))
    df = pd.DataFrame(rows, columns=["true", "pred"])
    print(f"n = {len(df)}, accuracy = {(df.true == df.pred).mean():.3f}")
    print(pd.crosstab(df.true, df.pred))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", default="sample_test_image.jpg",
                        help="image to classify (default: the submitted test-set sample)")
    parser.add_argument("--eval", metavar="FOLDER",
                        help="evaluate on a <class>/<image> folder instead (for tuning on train data)")
    args = parser.parse_args()

    if args.eval:
        evaluate_folder(args.eval)
    else:
        print(f"{args.image} -> {classify_shot(args.image)}")
