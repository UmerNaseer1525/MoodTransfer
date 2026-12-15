"""Project paths. Weights, caches, and temp files stay inside this folder on D:."""

import os

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PACKAGE_DIR)

TORCH_HOME = os.path.join(ROOT, ".torch")
TEMP_DIR = os.path.join(ROOT, ".tmp")
DATA_DIR = os.path.join(ROOT, "data")
IMAGE_DIR = os.path.join(DATA_DIR, "images")
SAMPLE_DIR = os.path.join(ROOT, "samples")
WEIGHTS_PATH = os.path.join(ROOT, "weights", "svm_t.pt")
RESULTS_DIR = os.path.join(ROOT, "results")

os.environ["TORCH_HOME"] = TORCH_HOME
os.environ["TMP"] = TEMP_DIR
os.environ["TEMP"] = TEMP_DIR
os.makedirs(TORCH_HOME, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(WEIGHTS_PATH), exist_ok=True)
