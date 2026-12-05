# Deep Null Space: Variational Selection Operators for Inverse Problems

Implementation of **Generalised Selection Operators** for linear inverse problems in PyTorch using the **Deep Inverse (`deepinv`)** toolbox.

---

## 1. Mathematical Background

### The Inverse Problem and Feasible Sets
Consider recovering an unknown image $u \in \mathcal{X}$ from linear measurements $f \in \mathcal{Y}$:
$$K u = f$$
where $K: \mathcal{X} \to \mathcal{Y}$ is a bounded linear forward operator with a non-trivial null space $\mathcal{N}(K) = \{ v \in \mathcal{X} : K v = 0 \}$.

Because $K$ is non-injective (e.g. in image downscaling / subsampling), the measurement equation does not determine a unique image. Instead, all data-consistent solutions define the **affine feasible set**:
$$\mathcal{F}(f) = \{ u \in \mathcal{X} \mid K u = f \} = u_0 + \mathcal{N}(K)$$
for any particular feasible representative $u_0 \in \mathcal{F}(f)$.

---

### Selection Operators
A **selection operator** $S: \mathcal{R}(K) \to \mathcal{X}$ chooses a single representative from $\mathcal{F}(f)$ according to an energy functional $J: \mathcal{X} \to \mathbb{R} \cup \{+\infty\}$:
$$S_J(f) := \operatorname*{argmin}_{u \in \mathcal{X}} \{ J(u) \mid K u = f \}$$

Every such selector satisfies the fundamental right-inverse / data-consistency property:
$$K S_J(f) = f \quad \forall f \in \mathcal{R}(K)$$

Different choices of $J(u)$ correspond to fundamentally different inductive biases within the **exact same** affine subspace $\mathcal{F}(f)$:

1. **Moore–Penrose Inverse ($L^2$-norm)**:
   $$J(u) = \frac{1}{2}\|u\|_2^2 \implies S_{MP}(f) = K^\dagger f = K^*(K K^*)^{-1} f$$
   For decimation / subsampling ($K K^* = I$), this is exact **zero-filling** on the unobserved grid points. It achieves the minimal Euclidean norm among all feasible candidates, but exhibits massive total variation due to artificial high-frequency discontinuities.

2. **Total Variation (TV) Selection**:
   $$J(u) = \mathrm{TV}(u) = \|D u\|_{2,1} \implies S_{TV}(f) = \operatorname*{argmin}_u \{ \mathrm{TV}(u) \mid K u = f \}$$
   where $D$ is the finite-forward difference gradient with homogeneous Neumann boundary conditions. The TV selector removes staircase spikes and recovers a smooth, edge-preserving, prior-informed base.

3. **Projected Heuristic Completion (e.g. Bicubic)**:
   $$u_{\mathrm{other}} = \Pi_{\mathcal{F}(f)}(u_{\mathrm{bicubic}}) = u_{\mathrm{bicubic}} - K^\dagger(K u_{\mathrm{bicubic}} - f)$$
   Bicubic interpolation followed by range projection onto the affine space $\mathcal{F}(f)$, demonstrating that smooth heuristic interpolations also live in $\mathcal{F}(f)$.

---

## 2. Numerical Optimisation: Primal-Dual Hybrid Gradient (PDHG)

### 2.1 Projected PDHG (Dual-Extrapolated)
When the orthogonal projection onto $\mathcal{F}(f)$ is available in closed form (such as for downscaling by decimation where $K K^* = I$), we solve:
$$\min_u \mathrm{TV}(u) + \iota_{\{Ku = f\}}(u)$$

The iterations are:
$$\begin{aligned}
z^{k+1} &= \Pi_{B_\alpha}\left(z^k + \sigma D \bar{u}^k\right) \\
\bar{z}^{k+1} &= 2 z^{k+1} - z^k \\
v^{k+1} &= u^k - \tau D^* \bar{z}^{k+1} \\
u^{k+1} &= \Pi_{\mathcal{F}(f)}(v^{k+1}) = v^{k+1} - K^\dagger(K v^{k+1} - f)
\end{aligned}$$
where $\Pi_{B_\alpha}(z) = \frac{\alpha z}{\max(\alpha, \|z\|_2)}$ is the radial projection onto the TV dual ball.

**Step sizes**: $\tau = \sigma = \frac{c}{\sqrt{8}}$ with safety factor $c \in (0, 1)$ ensures $\tau \sigma \|D\|^2 < 1$.
**Property**: Exact data consistency $K u^{k+1} = f$ holds at **every single iteration**.

### 2.2 Saddle-Point PDHG
For general operators where $K^\dagger$ is not directly available, we dualise both the measurement constraint and the TV term:
$$\min_u \max_{p, z} \langle K u - f, p \rangle + \langle D u, z \rangle - \iota_{B_\alpha}(z)$$
with step sizes $\tau = \sigma = \frac{c}{\sqrt{\|K\|^2 + 8}}$.

---

## 3. Project Structure

```
deep_nullspace/
├── AGENTS.md                 # Workspace instructions & boundaries
├── pyproject.toml            # Package configuration
├── .gitignore                # Git ignore rules
├── data/                     # Sample evaluation images (BSDS500)
├── figures/                  # Generated publication illustrations
│   ├── figure_1_1_downscaling_feasible_set.png
│   └── figure_1_1_downscaling_feasible_set.pdf
├── src/deep_nullspace/
│   ├── __init__.py           # Package exports
│   ├── operators.py          # TVOperator (gradient, adjoint divergence, prox)
│   ├── physics.py            # DownscalingPhysics wrapping deepinv.physics.Downsampling
│   ├── solvers.py            # Projected & Saddle PDHG algorithms
│   ├── selection.py          # S_MP, S_TV, and ProjectedInterpolation selectors
│   ├── metrics.py            # PSNR, SSIM, NMSE, TV norm, relative residual
│   ├── utils.py              # Preprocessing, device setup, tensor conversions
│   └── visualization.py      # Publication-quality Figure 1.1 illustration
├── examples/
│   └── run_downscaling_selection.py  # End-to-end execution script
└── tests/
    ├── run_all_tests.py      # Test runner
    ├── test_operators.py     # Gradient/divergence adjointness (<Du, z> == <u, D*z>)
    ├── test_physics.py       # K and K* adjointness, pseudoinverse consistency
    └── test_selection.py     # Optimality and feasibility checks
```

---

## 4. Installation & Environment

The dedicated virtual environment is configured within `deep_nullspace/.venv`:

```bash
cd /Users/martinbenning/Documents/Repositories/Research/deep_nullspace
# Activate environment
source .venv/bin/activate
# Install editable package
pip install -e . --no-build-isolation --no-deps
```

On the Linux GTX 1080 Ti workstation, use uv from the repository root:

```bash
uv sync --locked --extra notebooks
uv run --locked --extra notebooks python scripts/prepare_selection_data.py --help
```

The uv configuration pins Linux x86_64 to PyTorch 2.8.0 and torchvision 0.23.0
from the CUDA 12.6 index. Keep `uv.lock` alongside `pyproject.toml` so later
runs retain the tested CUDA environment. Other platforms keep their existing
dependency requirements. Include `--extra notebooks` when running notebook
tools through uv so their optional dependencies remain installed.

---

### AFHQ cat images

Download [AFHQ-Cat-128x128](https://huggingface.co/datasets/luethan2025/AFHQ-Cat-128x128)
from the repository root after installing the dependencies in `pyproject.toml`:

```bash
python scripts/download_afhq_cat.py
```

This saves 5,653 RGB PNGs to `data/AFHQ-Cat-128x128/train/`, with
`metadata.json` recording the pinned Hugging Face revision. The source Arrow
file is cached in the dataset's `.cache/` directory. Reruns reuse valid images
and repair incomplete exports. The downloaded directory is ignored by Git.
Use `--root /path/to/data` to choose another parent directory.

The Python API returns ordered paths for the existing preprocessing utilities:

```python
from deep_nullspace.data import download_afhq_cat, load_centre_crops

paths = download_afhq_cat()
u = load_centre_crops(paths[:32], size=128)
```

Prepare TV selections with factor 4 using the first 5,000 images for training
and the remaining 653 for testing (source row order, no shuffling):

```bash
python scripts/prepare_selection_data.py --dataset afhq_cat \
    --root data/AFHQ-Cat-128x128 --factors 4 --selector tv --max-iters 500 --tol 1e-4
```

This writes `data_cache/afhq_cat_train_s128_x4_tv.pt`,
`data_cache/afhq_cat_test_s128_x4_tv.pt`, and `data_cache/afhq_cat_splits.json`.
The manifest records the disjoint split membership; the downloaded originals
remain in their upstream `train/` folder. Use `--device cpu` to force CPU
preparation, or `--limit 2 --out /tmp/afhq_smoke` for a small trial run.

Generate matching pseudoinverse (Moore–Penrose) caches with:

```bash
python scripts/prepare_selection_data.py --dataset afhq_cat \
    --root data/AFHQ-Cat-128x128 --factors 4 --selector mp
```

These use the same split and are saved as `afhq_cat_train_s128_x4_mp.pt` and
`afhq_cat_test_s128_x4_mp.pt` in `data_cache/`. For pure decimation, the
pseudoinverse fills unobserved pixels with zero; it needs no iterative solver.
The preparation script now uses `_tv` for TV cache filenames; older untagged
TV caches can be renamed to match this convention.

Generate grayscale wavelet selections at factors 2 and 4 using the existing
undecimated frame, with DeepInv's wavelet family and level defaults (`db8`,
three levels):

```bash
python scripts/prepare_selection_data.py --dataset afhq_cat \
    --root data/AFHQ-Cat-128x128 --grayscale --factors 2 4 --selector wavelet \
    --out data_cache/afhq_cat_grayscale
```

This writes `afhq_cat_<train|test>_s128_x<2|4>_db8L3.pt` in the output directory,
using the same 5,000/653 split. The existing constrained PDHG solver uses 500
iterations and tolerance `1e-4` by default. Only the wavelet family and number
of levels match DeepInv: the existing transform retains its undecimated frame,
periodic boundaries and detail l1 penalty. Use `--wavelet` and
`--wavelet-levels` to override the defaults. Cache metadata records the wavelet
settings; older caches with explicit `db2`/one-level metadata still restore
that configuration.

Train with live TensorBoard logging in
[`examples/train_afhq_cat.ipynb`](examples/train_afhq_cat.ipynb), using the
repository's `.venv` kernel. Install notebook support with
`uv sync --locked --extra notebooks`.
Choose `SELECTOR = "mp"`, `"tv"`, or `"wavelet"` in the notebook configuration and
set `FACTOR = 2` or `FACTOR = 4`, then rerun from the top. Cache paths, inference selection, figure labels, and run
directory names follow this setting, keeping the three experiments separate.
Wavelet training defaults to `WAVELET = "db8"`, `WAVELET_LEVELS = 3` and uses
the existing undecimated `*_db8L3.pt` caches.
The notebook trains and tests in grayscale using one-channel caches in
`data_cache/afhq_cat_grayscale/`, preparing them automatically if missing.
TV selections are recomputed from grayscale images. Its TensorBoard figures
and final TV/MP/wavelet comparison also use grayscale; comparison checkpoints must
come from grayscale runs at the selected factor (`afhq_cat_<selector>_gray_x<factor>_*`).
The final three-row comparison leaves missing checkpoints or caches blank. It loads
the latest checkpoint for each option, or the explicit `TV_CHECKPOINT`,
`MP_CHECKPOINT`, and `WAVELET_CHECKPOINT` paths, and shares one error colour scale.
The notebook logs batch training loss, test PSNR/SSIM before training and after
each epoch, and a comparison of the first three test images (ground truth,
measurement, cached selection, G-DNSN reconstruction). Runs and checkpoints
are saved under `runs/`.

### MRI reconstruction

[`examples/train_mri.ipynb`](examples/train_mri.ipynb) follows the cat training
workflow for single-coil accelerated MRI, without modifying the cat notebook.
`MRIPhysics` in `physics.py` wraps `deepinv.physics.MRI`: a centred orthonormal
FFT followed by a fixed binary Cartesian sampling mask. It exposes the same
forward, adjoint, pseudoinverse, and feasible projection interface as the
downscaling operator, so the existing MP/TV selectors, PDHG solver, residual
losses, and G-DNSN model can be reused.

The easiest starting dataset is
[DeepInv's SimpleFastMRISliceDataset](https://deepinv.org/api/stubs/deepinv.datasets.SimpleFastMRISliceDataset.html).
The current public **mini** knee/brain subset contains only **two images**;
the default 80/20 split therefore gives one training and one test image. This
is a runnable demonstration, not a useful training benchmark. Using FastMRI
requires its [data use agreement](https://fastmri.med.nyu.edu/).

For the **973-image knee subset** linked from
[DeepInv's MRI benchmark example](https://andrewwango.github.io/deepinv-selfsup-fastmri/demo),
download the pinned 399 MB tensor and prepare both selectors:

```bash
python scripts/download_fastmri_knee.py
python scripts/prepare_mri_data.py --file-name fastmri_knee_singlecoil.pt \
    --out data_cache/fastmri_knee_973 --selector mp
python scripts/prepare_mri_data.py --file-name fastmri_knee_singlecoil.pt \
    --out data_cache/fastmri_knee_973 --selector tv
```

The downloader verifies the published SHA256 and records source provenance.
The MRI notebook now defaults to this subset and cache directory: **778 train /
195 held-out images**, 128×128 pixels, and 4× undersampling. The source tensor
contains no patient IDs, so patient-level disjointness cannot be verified;
the cache manifest guarantees disjoint source rows. Choose `SELECTOR = "mp"`
or `"tv"` and run the notebook from the top. The original mini caches remain
separate in `data_cache/fastmri/`.
The final notebook plot compares trained TV and MP models on the first test
image, with magnitude ground truth, log k-space, cached selection, reconstruction,
and absolute magnitude error. It restores each checkpoint's physics and network,
uses one error colour scale, and annotates reconstruction PSNR/SSIM. Missing
checkpoints leave their row blank; explicit `TV_CHECKPOINT` and `MP_CHECKPOINT`
paths override the latest matching runs.

To use just the two-image mini knee subset and prepare MP caches:

```bash
python scripts/prepare_mri_data.py --download --selector mp
```

The raw tensor is stored outside the repository in
`~/.cache/deep_nullspace/fastmri/` by default (`--root` overrides this).
This writes `data_cache/fastmri/fastmri_knee_<train|test>_s128_x4_mp.pt`
and a split manifest. Each cache stores `(u, Ku, S(Ku))`, the exact sampling
mask, source indices, source-file SHA256, and preprocessing/solver settings.
Both splits use the same mask. Images are resized to 128×128 and divided by
their maximum magnitude, with real and imaginary channels scaled together.
Use `--selector tv` to prepare the existing constrained TV selection instead.

For a larger experiment, create a local simple subset using DeepInv's
`FastMRISliceDataset.save_simple_dataset`, ensuring subject-disjoint split
membership when constructing the subset. Load it without a download using:

```bash
python scripts/prepare_mri_data.py --root /path/to/fastmri \
    --file-name my_subset.pt --out data_cache/fastmri_custom --selector mp
```

Set the same `DATA_ROOT`, `FILE_NAME`, and `CACHE_DIR` in the new notebook.
It supports `SELECTOR = "mp"` or `"tv"`, complex-channel MSE/L1/Huber training,
magnitude PSNR/SSIM, TensorBoard figures, and best/last checkpoints with saved
masks for restoration. Change `REBUILD_CACHE` when changing source or physics
settings. Complex images and k-space use two real-valued channels throughout;
only metric/display magnitudes are clipped. Data consistency is evaluated
on the original complex output. Cached triples are not spatially augmented,
since the cat notebook's flips/rotations do not generally commute with MRI's
fixed Fourier mask. The simplified subset supplies magnitude-derived images
with zero imaginary part; this experiment simulates single-coil acquisition
and does not use raw multicoil k-space.

## 5. Verification & Tests

To execute the unit test suite:

```bash
python tests/run_all_tests.py
```

All 8 tests verify:
- Exact adjointness of forward difference gradient and divergence: $\frac{|\langle Du, z \rangle - \langle u, D^* z \rangle|}{\max(|\langle Du, z \rangle|, |\langle u, D^* z \rangle|)} < 10^{-6}$
- Exact adjointness of downscaling physics: $\frac{|\langle Ku, y \rangle - \langle u, K^* y \rangle|}{\max(\dots)} < 10^{-6}$
- Exact pseudoinverse consistency: $\|K K^\dagger y - y\| / \|y\| = 0.0$
- Minimal $L^2$-norm property of Moore-Penrose vs. TV
- TV minimisation property of $S_{TV}(g)$

---

## 6. Running the Downscaling Selection Example

To run the end-to-end downscaling example on a real RGB 2D image and generate the Figure 1.1 replacement illustration:

```bash
python examples/run_downscaling_selection.py --image data/bsds_106047.jpg --size 128 --factor 2 --max-iters 400
```

### Numerical Comparison Results ($2\times$ Downscaling on BSDS500 RGB Image)

| Method | $\|u\|_2$ | $\mathrm{TV}(u)$ | $\|Ku - g\|_2 / \|g\|_2$ | PSNR (dB) | SSIM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth $u^\star$** | 100.51 | 2,345.4 | $0.00$ | $\infty$ | $1.000$ |
| **Moore–Penrose $K^\dagger g$** | **50.23 (Minimal)** | 17,796.4 | $0.00$ | 8.12 | 0.038 |
| **TV Selection $S_{TV}(g)$** | 99.68 | **1,730.9 (Minimal)** | $3.52 \times 10^{-8}$ | **29.11** | 0.879 |
| **Projected Bicubic $u_{\mathrm{other}}$** | 100.46 | 2,293.5 | $0.00$ | 29.03 | **0.900** |

### Key Observations
1. **Identical Measurements**: All three candidates satisfy $K u = g$ to numerical precision ($< 10^{-7}$).
2. **Minimal $L^2$-norm**: Moore-Penrose attains the theoretical minimum $\|u\|_2 = 50.23$ among all feasible candidates (as unobserved pixels are 0), but suffers severe grid artefacts ($\mathrm{TV} = 17,796$).
3. **Minimal TV-norm**: The TV selection operator drives $\mathrm{TV}(u)$ down to $1,730.9$, recovering sharp piecewise-smooth geometry and boosting PSNR by **+21.0 dB** over Moore-Penrose.
