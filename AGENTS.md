# Agent Project Instructions

These instructions govern all agent behavior across this workspace.

---

## Workspace Boundaries & Read-Only Directories

- **`fy_sparsesensing` is Strictly Read-Only**:
  - Path: `/Users/martinbenning/Documents/Repositories/Research/fy_sparsesensing`
  - The repository `fy_sparsesensing` is purely for reference and inspection.
  - Agents must **never** write, modify, delete, or create files within this directory.
  - All new code, implementations, scripts, tests, and outputs must be placed within `deep_nullspace` (or the corresponding paper repo `Generalised-deep-null-space-networks`), never in `fy_sparsesensing`.

---

## Windows Workstation (Zihan)

- Use the conda environment `gdnsn_gpu` (Python 3.10, PyTorch 2.11 + CUDA 12.8, deepinv 0.4.2).
  Activate it before running Python; calling its `python.exe` directly without activation
  leaves the MKL DLLs off `PATH` and NumPy/Matplotlib crash.
- Scripts that import torch and plot with Matplotlib abort with `OMP: Error #15` (conda's MKL
  NumPy and the PyTorch wheel ship different OpenMP runtimes). Set `KMP_DUPLICATE_LIB_OK=TRUE`
  in the shell for such runs instead of hard-coding it in scripts; keep metric computations
  on the GPU.
- Install this package in editable mode: `pip install -e . --no-build-isolation --no-deps`.
- Datasets live outside the repository: BSDS500 under
  `C:\Users\16257\Desktop\MScPjkt\generalized_dnsn\_data_cache\raw\BSR`, fastMRI under `D:\fastmri`.
  Never commit datasets, cached selections, checkpoints, or training outputs.
- Reuse existing components (`DownscalingPhysics`, selectors, solvers, metrics) instead of
  duplicating them.
- Run `python tests/run_all_tests.py` before committing. Do not push automatically.
