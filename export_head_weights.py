"""
One-off helper: saves ONLY the trained final layer from cricket_shot_model.keras (made by ml_train.py)
to ml_head_weights.npz, so ml_inference.py can load MobileNetV2's ImageNet weights from Keras itself
(as the handout asks for transfer learning) and only the small trained layer has to be submitted.

    python export_head_weights.py
"""
import numpy as np
from tensorflow import keras

model = keras.models.load_model("cricket_shot_model.keras")
head = model.layers[-1]                      # the Dense(6, softmax) layer trained from scratch
kernel, bias = head.get_weights()            # shapes (1280, 6) and (6,)
np.savez("ml_head_weights.npz", kernel=kernel, bias=bias)
print(f"Saved final layer {kernel.shape} + {bias.shape} to ml_head_weights.npz")
