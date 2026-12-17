"""
CSC211 project: LLM prompting approach (test harness, adapted from Lab 8).

The LLM (gemma4:e4b, run locally with Ollama) gets the same input as the other approaches: one photo
of a batter. It must answer with one of the 6 shots. The photo goes in the `images` field; file names,
folder names and labels are never put in the prompt.

    python llm_harness.py              # compare all prompt versions on the training subset
    python llm_harness.py val v1 v2    # compare chosen versions on the validation set
    python llm_harness.py test v2      # run ONE version on the test set, once -> eval/llm_eval.csv
"""
import json
import os
import random
import sys
import time

import ollama

MODEL = "gemma4:e4b"
OPTIONS = {"temperature": 0, "seed": 211}  # temperature 0 + fixed seed = same answer every run
LABELS = ["Cut", "Drive", "Flick", "Pull", "Scoop", "Sweep"]
FOLDERS = {"train": "dataset/train", "val": "dataset/valid", "test": "dataset/test"}


def output_schema(reasoning):
    """The model must reply with JSON whose "answer" is one of the 6 labels.
    With reasoning=True it must write a "reasoning" field first (chain-of-thought)."""
    fields = {"answer": {"type": "string", "enum": LABELS}}
    if reasoning:
        fields = {"reasoning": {"type": "string"}, "answer": {"type": "string", "enum": LABELS}}
    return {"type": "object", "properties": fields, "required": list(fields)}


# ---------------------------------------------------------------------------
# Prompt versions. Each one changes ONE thing; the change and hypothesis are above it.
# Never edit a version after it has been scored: add a new version instead.
# ---------------------------------------------------------------------------
BASE = """<task>
This photo shows a cricket batter playing a shot. Which shot is it?
</task>
<labels>Cut, Drive, Flick, Pull, Scoop, Sweep</labels>
Answer with exactly one label."""

SHOT_GUIDE = """<shots>
Cut: back foot, bat comes down and across, arms stretched out to the side at about chest height.
Drive: steps forward, bat swings down and straight through, often with a high follow-through.
Flick: wristy shot off the pads, hands low near the hips, bat turned toward the leg side.
Pull: back foot, bat horizontal across the body, hands at or above shoulder height.
Scoop: crouches low and lifts the ball over their own shoulder or head, bat face pointing up.
Sweep: down on one knee, bat swept horizontally and low to the ground.
</shots>"""

PROMPTS = {
    # v0, baseline: the simplest instruction.
    # Hypothesis: the model knows cricket well enough to beat chance (1 in 6).
    "v0": {"text": BASE, "reasoning": False},

    # v0c, CONTROL: same meaning as v0, reworded and with the labels reordered.
    # Hypothesis: no real change. The score difference from v0 is the noise floor.
    "v0c": {"text": """<task>
Look at this image of a cricket batsman. Name the batting shot being played.
</task>
<labels>Sweep, Pull, Cut, Scoop, Drive, Flick</labels>
Answer with exactly one label.""", "reasoning": False},

    # v1: v0 + a one-line description of what each shot looks like in a still photo.
    # Hypothesis: helps the model tell look-alike shots apart (cut vs pull, sweep vs scoop).
    "v1": {"text": BASE + "\n" + SHOT_GUIDE, "reasoning": False},

    # v2: v1 + think first: describe stance, hands and bat, then answer (chain-of-thought).
    # Hypothesis: fewer snap guesses; expect it to be slower.
    "v2": {"text": BASE + "\n" + SHOT_GUIDE, "reasoning": True},

    # v3: v1 + a role ("you are an experienced cricket coach").
    # Hypothesis: a role makes the model use its cricket knowledge more carefully.
    "v3": {"text": "You are an experienced cricket coach.\n" + BASE + "\n" + SHOT_GUIDE, "reasoning": False},
}


def predict(version, image_path):
    """Ask the LLM about one image. Returns (label or None if invalid, raw reply, seconds)."""
    prompt = PROMPTS[version]
    start = time.time()
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt["text"], "images": [image_path]}],
        format=output_schema(prompt["reasoning"]),
        options=OPTIONS,
    )
    seconds = time.time() - start
    raw = response.message.content
    try:
        answer = json.loads(raw)["answer"]
    except (json.JSONDecodeError, KeyError):
        answer = None
    if answer not in LABELS:
        answer = None  # invalid answers are kept and counted as wrong, not dropped
    return answer, raw, seconds


def load_examples(split):
    """All (image name, path, true label) in dataset/<split>/<label>/<image>."""
    examples = []
    for label in LABELS:
        folder = os.path.join(FOLDERS[split], label)
        for name in sorted(os.listdir(folder)):
            examples.append((name, os.path.join(folder, name), label))
    return examples


def training_subset(per_class=4):
    """The same 24 training photos every time: 4 per shot, chosen with a fixed seed.
    Roboflow made 3 augmented copies of each photo (names share the part before ".rf."),
    so we keep only one copy per photo to avoid testing the same picture twice."""
    rng = random.Random(0)
    subset = []
    for label in LABELS:
        one_copy_each = {}
        for name, path, lab in load_examples("train"):
            if lab == label:
                one_copy_each.setdefault(name.split(".rf.")[0], (name, path, lab))
        subset += rng.sample(sorted(one_copy_each.values()), per_class)
    return subset


def run(version, split):
    """Run one prompt version on a split and save every reply to llm_runs/<version>_<split>.jsonl.
    If that file already exists, load it instead of asking the model again."""
    path = f"llm_runs/{version}_{split}.jsonl"
    if os.path.exists(path):
        with open(path) as f:
            return [json.loads(line) for line in f]

    examples = training_subset() if split == "train" else load_examples(split)
    print(f"\n[{version} on {split}] {len(examples)} examples. The prompt is:\n{PROMPTS[version]['text']}\n")
    os.makedirs("llm_runs", exist_ok=True)
    results = []
    for i, (name, image_path, label) in enumerate(examples, 1):
        answer, raw, seconds = predict(version, image_path)
        print(f"  {i}/{len(examples)}  true {label:5s}  predicted {answer}  ({seconds:.1f}s)")
        results.append({"id": name, "true": label, "pred": answer, "raw": raw, "seconds": seconds})
    with open(path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    return results


def compare(versions, split):
    """Print accuracy, macro-F1, invalid count and time for each version, plus how many
    examples each version fixes / breaks compared with the first version listed."""
    results = {v: run(v, split) for v in versions}
    first = {r["id"]: r["pred"] == r["true"] for r in results[versions[0]]}
    print(f"\nversion  accuracy  macro-F1  invalid  sec/example  fixes/breaks vs {versions[0]}")
    for v in versions:
        res = results[v]
        correct = {r["id"]: r["pred"] == r["true"] for r in res}
        accuracy = sum(correct.values()) / len(res)
        f1s = []
        for c in LABELS:
            tp = sum(r["pred"] == c and r["true"] == c for r in res)
            predicted = sum(r["pred"] == c for r in res)
            actual = sum(r["true"] == c for r in res)
            f1s.append(2 * tp / (predicted + actual) if predicted + actual else 0.0)
        invalid = sum(r["pred"] is None for r in res)
        sec = sum(r["seconds"] for r in res) / len(res)
        fixes = sum(correct[i] and not first[i] for i in correct)
        breaks = sum(first[i] and not correct[i] for i in correct)
        print(f"{v:8s} {accuracy:8.3f} {sum(f1s) / len(f1s):9.3f} {invalid:8d} {sec:12.1f}  +{fixes} / -{breaks}")


def test(version):
    """Run the chosen version on the test set ONCE and write eval/llm_eval.csv (invalid -> INVALID)."""
    results = run(version, "test")
    os.makedirs("eval", exist_ok=True)
    with open("eval/llm_eval.csv", "w") as f:
        f.write("Example ID,LLM Prediction\n")
        for r in results:
            f.write(f"{r['id']},{r['pred'] or 'INVALID'}\n")
    print(f"Saved {len(results)} predictions to eval/llm_eval.csv")


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    versions = sys.argv[2:] or list(PROMPTS)
    if split == "test":
        test(versions[0])
    else:
        compare(versions, split)
