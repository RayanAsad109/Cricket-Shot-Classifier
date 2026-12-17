# Cricket Shot Classifier

**Can a computer name a cricket shot from one photo?** This project compares four ways of labelling a single photo of a batter as one of six shots (**cut, drive, flick, pull, scoop, sweep**):

| Approach | How it works | Accuracy (20 test photos) | Macro-F1 |
|---|---|---|---|
| Human baseline | An experienced player labels each photo, seeing only the image | 0.85 | 0.70 |
| Deep learning | MobileNetV2 (ImageNet weights, frozen) + a new 6-way softmax layer trained on the data | **0.40** | **0.39** |
| LLM prompting | Gemma 4 (`gemma4:e4b`, run locally with Ollama) picks one label via a JSON schema | 0.15 | 0.08 |
| Algorithmic rules | MediaPipe Pose finds the batter's joints; hand-written rules on body measurements pick the shot | 0.10 | 0.18 |

Chance is 0.17 and always answering "drive" scores 0.30, so the CNN is the only automated approach that beats the majority-class baseline. With only 20 test photos the 95% intervals are wide (CNN: 0.22–0.61). Full details are in [`supplemental.pdf`](supplemental.pdf) and the [`poster.pdf`](poster.pdf).

Built for CSC211H5 (AI Fundamentals) at the University of Toronto Mississauga, Fall 2026.

## Files

| File | Purpose |
|---|---|
| `symbolic.py` | Rule-based approach (MediaPipe Pose + 5 ordered rules) |
| `ml_train.py` | Trains the CNN, tunes the learning rate (0.01 / 0.001 / 0.0001), saves curves to `ml_output/` |
| `export_head_weights.py` | Saves only the trained final layer to `ml_head_weights.npz` |
| `ml_inference.py` | Loads MobileNetV2 from Keras + `ml_head_weights.npz` and predicts |
| `llm_harness.py` | Prompt test harness: 5 prompt versions, training/validation comparison, single test run |
| `llm_inference.py` | Runs the final prompt on one image |
| `llm_runs/` | Every saved LLM response |
| `human_label.py`, `make_ground_truth.py`, `generate_symbolic_eval.py`, `why_unknown.py` | Human labelling, ground truth, rule predictions, detection diagnostics |
| `eval.py` | Computes every number in the results table from the CSVs in `eval/` |
| `sample_test_image.jpg` | One test photo (a drive) used by every inference script |

## Running it

1. Download the dataset ([Roboflow: Cricket Shot Type, v2](https://universe.roboflow.com/mohnish/cricket-shot-type), folder format) into `dataset/` so it contains `train/`, `valid/` and `test/`.
2. Install dependencies. The rules use MediaPipe and the CNN uses TensorFlow, so separate environments are easiest:
   ```
   pip install mediapipe opencv-python pandas          # symbolic.py
   pip install tensorflow pandas matplotlib            # ml_*.py (Python 3.9-3.12)
   pip install ollama && ollama pull gemma4:e4b        # llm_*.py
   ```
3. Predict on the sample photo:
   ```
   python symbolic.py
   python ml_inference.py
   python llm_inference.py
   ```
4. Reproduce the results table:
   ```
   python eval.py
   ```

## Data

Dataset: Mohnish, *Cricket Shot Type* (v2), Roboflow Universe, licensed CC BY 4.0. The dataset is not included in this repository.
