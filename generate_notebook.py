"""Generate a Colab notebook from the numbered canonical Python cells."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK_SETUP = '''
import importlib.metadata as _metadata
import subprocess as _subprocess
import sys as _sys
from pathlib import Path as _Path

NOTEBOOK_MODE = "synthetic"  # set to "real" before running setup
NOTEBOOK_PROFILE = "debug"
NOTEBOOK_BACKBONE = "i3d"
NOTEBOOK_REQUIRE_GPU = True
DRIVE_ROOT = _Path("/content/drive/MyDrive/Aegis-ID")

try:
    from google.colab import drive as _drive
except ImportError:
    _drive = None

if _drive is not None:
    import torch as _torch

    if NOTEBOOK_REQUIRE_GPU and not _torch.cuda.is_available():
        raise RuntimeError("Select an approved GPU runtime before running Aegis-ID.")
    _drive.mount("/content/drive")
    if not DRIVE_ROOT.parent.is_dir():
        raise RuntimeError("Mount Google Drive before continuing.")
    _core = {"scikit-learn": "1.8.0", "matplotlib": "3.10.1", "pillow": "12.1.0"}
    _real = {"opencv-python-headless": "4.11.0.86", "mediapipe": "0.10.31",
             "ultralytics": "8.3.70", "pytorchvideo": "0.1.5", "transformers": "4.52.4"}
    _dependencies = _core | (_real if NOTEBOOK_MODE == "real" else {})
    _missing = []
    for _name, _version in _dependencies.items():
        try:
            _installed = _metadata.version(_name)
            if _name == "mediapipe" and tuple(int(v) for v in _installed.split(".")[:3]) < (0, 10, 31):
                _missing.append(f"{_name}=={_version}")
        except _metadata.PackageNotFoundError:
            _missing.append(f"{_name}=={_version}")
    if _missing:
        _subprocess.run([_sys.executable, "-m", "pip", "install", *_missing], check=True)
    print("GPU:", _torch.cuda.get_device_name(0) if _torch.cuda.is_available() else "CPU")
'''

NOTEBOOK_RUN = '''
CONFIG = Config.profile(
    NOTEBOOK_PROFILE,
    MODE=NOTEBOOK_MODE,
    RESUME=NOTEBOOK_MODE == "real",
    BACKBONE=NOTEBOOK_BACKBONE,
    DEVICE="cuda" if NOTEBOOK_REQUIRE_GPU and _drive is not None else "auto",
    DATA_DIR=DRIVE_ROOT / "data" if _drive is not None else Path("data"),
    CACHE_DIR=DRIVE_ROOT / "cache" if _drive is not None else Path("cache"),
    OUT_DIR=DRIVE_ROOT / "results" / f"{NOTEBOOK_MODE}-{NOTEBOOK_PROFILE}"
    if _drive is not None else Path("results") / f"{NOTEBOOK_MODE}-{NOTEBOOK_PROFILE}",
)
if _drive is not None:
    results = execute(CONFIG)
'''


def notebook() -> dict:
    """Build a notebook with one code cell per canonical cell."""
    source = (ROOT / "aegis_id.py").read_text()
    parts = re.split(r"(?m)^# %% (\d+) — ([^\n]+)\n", source)
    cells = []
    for number, title, body in zip(parts[1::3], parts[2::3], parts[3::3]):
        if number == "0":
            marker = "from __future__ import annotations\n"
            body = body.replace(marker, marker + NOTEBOOK_SETUP, 1)
        if number == "14":
            body = body.split('if __name__ == "__main__":', 1)[0] + NOTEBOOK_RUN
        body = f"# %% {number} — {title}\n" + body
        compile(body, f"cell_{number}", "exec")
        cells.append({"cell_type": "code", "id": f"aegis-{number}",
                      "metadata": {}, "execution_count": None, "outputs": [],
                      "source": body.splitlines(keepends=True)})
    assert len(cells) == 15
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
            "language": "python", "name": "python3"}, "language_info": {"name": "python"},
            "colab": {"name": "aegis_id.ipynb", "provenance": []}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    (ROOT / "aegis_id.ipynb").write_text(json.dumps(notebook(), ensure_ascii=False, indent=1) + "\n")
