"""
CSC211 project: deep learning approach (inference).

Rebuilds the model from ml_train.py: MobileNetV2 with ImageNet weights loaded from Keras itself
(transfer learning, frozen) + our 6-way softmax layer, whose trained weights are in ml_head_weights.npz.

    python ml_inference.py                       # predicts on sample_test_image.jpg
    python ml_inference.py --eval dataset/test   # predicts every test image -> eval/ml_eval.csv
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from tensorflow import keras

# The model's 6 outputs are in the same (alphabetical) order as the training folders.
CLASS_NAMES = ["Cut", "Drive", "Flick", "Pull", "Scoop", "Sweep"]


def build_model():
    """Same architecture as ml_train.py: frozen MobileNetV2 (ImageNet) + Dense(6, softmax)."""
    base = keras.applications.MobileNetV2(input_shape=(224, 224, 3), weights="imagenet",
                                          include_top=False, pooling="avg")
    inputs = keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    outputs = keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    head = np.load("ml_head_weights.npz")    # our trained final layer: kernel (1280, 6), bias (6,)
    model.layers[-1].set_weights([head["kernel"], head["bias"]])
    return model


model = build_model()


def classify_shot(image_path):
    """Takes an image path and returns one of: Cut, Drive, Flick, Pull, Scoop, Sweep."""
    # resize to 224x224 and scale pixels exactly as in training
    image = keras.utils.load_img(image_path, target_size=(224, 224), interpolation="bilinear")
    x = keras.utils.img_to_array(image)[np.newaxis]  # shape (1, 224, 224, 3): a batch of one image
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    probabilities = model.predict(x, verbose=0)[0]    # 6 numbers that add up to 1
    return CLASS_NAMES[np.argmax(probabilities)]      # the shot with the highest probability


def write_eval_csv(test_folder):
    """Predict every image in <test_folder>/<shot>/<image> and save eval/ml_eval.csv."""
    rows, times = [], []
    for shot in sorted(os.listdir(test_folder)):
        for name in sorted(os.listdir(os.path.join(test_folder, shot))):
            start = time.time()
            rows.append({"Example ID": name,
                         "Deep Learning Prediction": classify_shot(os.path.join(test_folder, shot, name))})
            times.append(time.time() - start)
    os.makedirs("eval", exist_ok=True)
    pd.DataFrame(rows).to_csv("eval/ml_eval.csv", index=False)
    print(f"Saved {len(rows)} predictions to eval/ml_eval.csv")
    print(f"Average time: {1000 * sum(times) / len(times):.0f} ms per image (CPU)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", default="sample_test_image.jpg")
    parser.add_argument("--eval", metavar="FOLDER", help="predict a whole test folder instead")
    args = parser.parse_args()
    if args.eval:
        write_eval_csv(args.eval)
    else:
        print(f"{args.image} -> {classify_shot(args.image)}")
