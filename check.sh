#!/usr/bin/env bash
# Offline after prepare.py downloads the data. Run in an activated environment.
set -eu
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export GRADIO_ANALYTICS_ENABLED=False
export OMP_NUM_THREADS=2
python prepare.py
python -m unittest -v
python train.py --quick --device cpu --resume
python - <<'PY'
from pathlib import Path
from PIL import Image
from app import predict, make_ui
from models import NAMES

image=Image.open(next(Path("data/split/val/Cr").glob("*.png")))
for name in NAMES:
    path=Path("smoke")/f"{name}-42"
    pred, heat=predict(path,image)
    assert abs(sum(pred.values())-1) < 1e-5 and heat.size==image.size
    print(name,"Grad-CAM OK")
make_ui(Path("smoke"))
print("UI OK")
PY
