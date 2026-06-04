# WSC — Agent notes

Soccer broadcast frame classifier (PyTorch MobileNetV2, six classes). Training entry points: `wsc.py`, `wsc_project.ipynb`, `wsc_project_colab.ipynb`.

## Cursor Cloud specific instructions

### Dependencies

- Python 3.10+ with packages from `requirements.txt` (install via `pip install -r requirements.txt`).
- No Docker, Makefile, or devcontainer in this repo.

### Dataset (required for full training)

- The copyrighted dataset is **not** in git. Place `train/` and `test/` at the repo root in ImageFolder layout (one subfolder per class: Angle, Box, Circle, Closeup, Crowd, Other).
- Colab flow: upload `wsc_dataset.zip` and unzip (see `wsc_project_colab.ipynb`).

### GPU vs CPU

- `wsc.py` and the local notebook call `.cuda()` unconditionally; they expect an **NVIDIA GPU**. This Cloud VM is CPU-only.
- For CPU verification without the real dataset, run: `python scripts/smoke_cpu_demo.py` (creates tiny synthetic `train/`/`test/`, one training epoch, TensorBoard logs under `runs/smoke_cpu_*`, checkpoint `smoke_model_*.pt`).

### Services

| What | Command | Notes |
|------|---------|--------|
| CPU smoke train | `python scripts/smoke_cpu_demo.py` | Works without GPU |
| Full train (GPU) | `python wsc.py` | Runs 5 epochs on import; needs CUDA + dataset |
| Jupyter | `jupyter lab --ip=0.0.0.0 --port=8888 --no-browser` | Notebooks use 720×1280 in `wsc_project.ipynb` (high VRAM) |
| TensorBoard | `tensorboard --logdir runs --port 6006` | After training |

### Lint / tests

- No project test suite or linter config. Quick sanity: `python -m py_compile wsc.py mobilenet_v2.py scripts/smoke_cpu_demo.py`.

### Generated artifacts

- Ignore or do not commit: `train/`, `test/` (if synthetic demo), `runs/`, `model_*`, `smoke_model_*.pt`, `__pycache__/`.
