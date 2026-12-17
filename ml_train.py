"""
CSC211 project: deep learning approach (training).

Transfer learning: MobileNetV2 pretrained on ImageNet (frozen, not trained further)
+ one new Dense softmax layer (trained from scratch) for the 6 cricket shots.

Hyperparameter tuned: learning rate, tried at 1e-2, 1e-3 and 1e-4.
Only the train and valid folders are used. The test folder is never touched here.

Outputs (all in ml_output/):
  - model_lr<value>.keras      best checkpoint (highest val accuracy) for each learning rate
  - curves_lr<value>.png       accuracy and loss curves for each learning rate
  - hyperparameter_table.csv   train/val accuracy at the best epoch for each learning rate
  - class_names.json           label order the model's outputs use
And cricket_shot_model.keras in the project folder = the overall best model (used by ml_inference.py).
"""
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers

SEED = 211
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATES = [1e-2, 1e-3, 1e-4]
OUT_DIR = "ml_output"

keras.utils.set_random_seed(SEED)
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Data (train + valid only)
# ---------------------------------------------------------------------------
train_raw = keras.utils.image_dataset_from_directory(
    "dataset/train", image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, shuffle=True, seed=SEED)
val_raw = keras.utils.image_dataset_from_directory(
    "dataset/valid", image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, shuffle=False)

class_names = train_raw.class_names  # alphabetical folder order, e.g. cut, drive, flick, pull, scoop, sweep
assert class_names == val_raw.class_names, "train and valid folders have different classes"
NUM_CLASSES = len(class_names)
print("Classes:", class_names)
with open(os.path.join(OUT_DIR, "class_names.json"), "w") as f:
    json.dump(class_names, f)

preprocess = keras.applications.mobilenet_v2.preprocess_input
train_ds = train_raw.map(lambda x, y: (preprocess(x), y)).prefetch(2)
val_ds = val_raw.map(lambda x, y: (preprocess(x), y)).prefetch(2)


# ---------------------------------------------------------------------------
# 2. Model
# ---------------------------------------------------------------------------
def build_model(learning_rate):
    base = keras.applications.MobileNetV2(
        input_shape=IMAGE_SIZE + (3,), weights="imagenet", include_top=False, pooling="avg")
    base.trainable = False  # keep ImageNet features fixed; only the new layer learns

    inputs = keras.Input(shape=IMAGE_SIZE + (3,))
    x = base(inputs, training=False)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)  # one output per shot (6)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def save_curves(history, lr, path):
    h = history.history
    epochs = range(1, len(h["accuracy"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, h["accuracy"], "o-", label="Training")
    ax1.plot(epochs, h["val_accuracy"], "s--", label="Validation")
    ax1.set(title=f"Accuracy vs epochs (lr = {lr:g})", xlabel="Epoch", ylabel="Accuracy")
    ax1.legend()
    ax2.plot(epochs, h["loss"], "o-", label="Training")
    ax2.plot(epochs, h["val_loss"], "s--", label="Validation")
    ax2.set(title=f"Loss vs epochs (lr = {lr:g})", xlabel="Epoch", ylabel="Cross-entropy loss")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Train once per learning rate, keep the best epoch of each
# ---------------------------------------------------------------------------
rows = []
for lr in LEARNING_RATES:
    print(f"\n=== Training with learning rate {lr:g} ===")
    keras.utils.set_random_seed(SEED)
    model = build_model(lr)
    ckpt_path = os.path.join(OUT_DIR, f"model_lr{lr:g}.keras")
    checkpoint = keras.callbacks.ModelCheckpoint(
        ckpt_path, monitor="val_accuracy", save_best_only=True, verbose=1)
    history = model.fit(train_ds, epochs=EPOCHS, validation_data=val_ds, callbacks=[checkpoint])

    save_curves(history, lr, os.path.join(OUT_DIR, f"curves_lr{lr:g}.png"))
    h = history.history
    best = max(range(len(h["val_accuracy"])), key=lambda i: h["val_accuracy"][i])
    rows.append({
        "learning_rate": lr,
        "best_epoch": best + 1,
        "train_accuracy": round(h["accuracy"][best], 3),
        "val_accuracy": round(h["val_accuracy"][best], 3),
        "train_loss": round(h["loss"][best], 3),
        "val_loss": round(h["val_loss"][best], 3),
        "checkpoint": ckpt_path,
    })

# ---------------------------------------------------------------------------
# 4. Hyperparameter table + pick the final model by VALIDATION accuracy only
# ---------------------------------------------------------------------------
table = pd.DataFrame(rows)
table.drop(columns="checkpoint").to_csv(os.path.join(OUT_DIR, "hyperparameter_table.csv"), index=False)
print("\nHyperparameter table (no test data used):")
print(table.drop(columns="checkpoint").to_string(index=False))

winner = table.loc[table["val_accuracy"].idxmax()]
shutil.copy(winner["checkpoint"], "cricket_shot_model.keras")
print(f"\nBest learning rate: {winner['learning_rate']:g} "
      f"(val accuracy {winner['val_accuracy']:.3f} at epoch {winner['best_epoch']})")
print("Saved as cricket_shot_model.keras")
