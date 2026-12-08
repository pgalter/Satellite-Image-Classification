import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eurosat.extension_data import load_patches

PATCH_DIR = (Path(__file__).resolve().parents[1]
             / "data" / "climate_extension_10km" / "cnn_patches")

X, meta = load_patches(PATCH_DIR)
print(X.shape, X.dtype)   # expect (N, 64, 64, 3) uint8