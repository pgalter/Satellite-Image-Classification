import re
from pathlib import Path
import numpy as np
from PIL import Image
from eurosat import config as C

_PATCH_RE = re.compile(
    r"^(?P<region>[a-z]+)_(?P<year>\d{4})_(?P<tile>r\d+c\d+)"
    r"_row(?P<row>\d+)_col(?P<col>\d+)_x(?P<x>\d+)_y(?P<y>\d+)\.png$")


def load_patches(patch_dir: Path):
    files = sorted(patch_dir.rglob("*.png"))
    X = np.empty((len(files), C.IMG_SIZE, C.IMG_SIZE, 3), dtype=np.uint8)
    meta = []
    for i, p in enumerate(files):
        m = _PATCH_RE.match(p.name)
        if m is None:
            raise RuntimeError(f"unexpected file name: {p.name}")
        with Image.open(p) as im:
            if im.size != (C.IMG_SIZE, C.IMG_SIZE):
                raise RuntimeError(f"{p.name}: unexpected size {im.size}")
            X[i] = np.asarray(im.convert("RGB"))
        meta.append({"region": m["region"], "year": int(m["year"]), "tile": m["tile"],
             "row": int(m["row"]), "col": int(m["col"]),
             "x_min_m": int(m["x"]), "y_max_m": int(m["y"]),
             "path": str(p)})
    return X, meta