"""
CSC211 project: LLM prompting approach (inference with the final prompt).

    python llm_inference.py      # predicts on sample_test_image.jpg
"""
import sys

from llm_harness import predict

BEST_VERSION = "v0"  # the prompt version that did best on the validation set (see llm_harness.py)

if __name__ == "__main__":
    image = sys.argv[1] if len(sys.argv) > 1 else "sample_test_image.jpg"
    answer, raw, seconds = predict(BEST_VERSION, image)
    print(f"{image} -> {answer or 'INVALID'}   (prompt {BEST_VERSION}, {seconds:.1f}s)")
