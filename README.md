# Generalised Deep Null Space Networks with Variational Selection Operators

<p align="center">
  <strong>Zihan Lin<sup>*</sup></strong>, <strong>Serban Cristian Tudosie<sup>*</sup></strong>, <strong>Simon Arridge</strong>, <strong>Željko Kereta</strong>, and <strong>Martin Benning</strong><br>
  <em>Department of Computer Science, University College London, London, UK</em><br>
  <sup>*</sup>Equal contribution &middot; <em>Proceedings of the First UK Conference on Inverse Problems</em> (Leeds University Press, 2027)
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-blue.svg" alt="License: GPLv3"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg" alt="PyTorch 2.0+"></a>
  <a href=".github/workflows/ci.yml"><img src="https://github.com/model-based-and-data-driven-inversion/generalised-deep-nullspace-networks/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="CITATION.cff"><img src="https://img.shields.io/badge/Citation-CITATION.cff-success.svg" alt="Citation"></a>
</p>

> **Variational selection operators generalise Deep Null-Space Networks to Banach spaces and resolve zero-shot forward-operator shift while preserving unconditional data consistency ($K u = f$ for every $`u \in \Lambda_\theta(f)`$).**  
> Classical Hilbert-space Deep Null-Space Networks rely on the linear Moore–Penrose pseudoinverse $`u^0 = K^\dagger f`$, which suffers from strong operator-dependent artefacts and fails catastrophically when the forward operator $K$ changes at test time (for example, switching from scrambled Hadamard to Gaussian sensing in single-pixel imaging, or from 1D Cartesian to radial spokes sampling in MRI). Replacing $`K^\dagger`$ with a set-valued variational **selection operator** $`S_J(f) := \arg\min_{u \in \mathcal{X}} \{ J(u) \text{ subject to } K u = f \}`$ produces data-consistent, prior-conforming initial estimates whose learned corrections transfer **zero-shot** across unseen measurement operators without retraining.

<p align="center">
  <img src="assets/fig1_spi_intro_overview.png" alt="Overview of Generalised Deep Null-Space Networks for 90% single-pixel imaging comparing CRR, TV, and MP selection operators" width="95%">
</p>
<p align="center">
  <em>Figure 1: Replacing Moore–Penrose K<sup>&dagger;</sup> with a variational selection operator (TV or Convex Ridge Regulariser) produces data-consistent estimates u<sup>0</sup> = S(f) paired with learned null-space refinement (I &minus; K<sup>&dagger;</sup>K) U<sub>&theta;</sub>(u<sup>0</sup>) under 90% single-pixel compression.</em>
</p>

---

## Method at a Glance

### 1. Variational Selection Operators (Definitions 1–2, Eqs. (1)–(3))

Let $K : \mathcal{X} \to \mathcal{Y}$ be a bounded linear forward operator from a real Banach space $\mathcal{X}$ to a real Hilbert space $\mathcal{Y}$, with noiseless observation $f = K u^\dagger$. A set-valued mapping $`S : \mathcal{R}(K) \rightrightarrows \mathcal{X}`$ with non-empty values is a **selection operator** if

$$
S(K u) \subset \lbrace u \rbrace + \mathcal{N}(K) \qquad \forall u \in \mathcal{X},
$$

which ensures $K v = f$ for every $v \in S(f)$. Given a proper, convex, lower semi-continuous regularisation functional $J : \mathcal{X} \to \mathbb{R} \cup \lbrace +\infty \rbrace$, the **variational selection operator** $`S_J : \mathcal{R}(K) \rightrightarrows \mathcal{X}`$ is defined as

$$
S_J(f) := \arg\min_{u \in \mathcal{X}} \left\lbrace J(u) \quad \text{subject to} \quad K u = f \right\rbrace.
$$

Whenever $`S_J(f) \neq \emptyset`$ for all $`f \in \mathcal{R}(K)`$, $`S_J`$ satisfies the selection property above:

- **Total variation ($`S_{\mathrm{TV}}`$):** $J(u) = \mathrm{TV}(u)$ yields edge-preserving baselines computed via projected dual-extrapolated PDHG.
- **Learned convex ridge regulariser ($`S_{\mathrm{CRR}}`$):** Smooth pre-trained convex regularisers $`J_{\mathrm{CRR}}`$ (computed via restarted projected FISTA) mitigate TV staircasing while retaining convexity.
- **Moore–Penrose pseudoinverse ($`S_{\mathrm{MP}}`$):** When $\mathcal{X}$ is a Hilbert space, the special quadratic choice $`J(u) = \frac{1}{2}\lVert u \rVert_{\mathcal{X}}^2`$ recovers the singleton linear selection operator $`S_{\mathrm{MP}}(f) = \{ K^\dagger f \}`$.

### 2. Set-Valued Generalised DNSN (Definition 3, Eq. (4) & Theorem 1)

Without requiring $\mathcal{X}$ to be a Hilbert space or invoking the Moore–Penrose pseudoinverse $`K^\dagger`$, a **Generalised Deep Null Space Network (G-DNSN)** combines a set-valued selection operator $`S : \mathcal{R}(K) \rightrightarrows \mathcal{X}`$ with a parameterised neural network $`T_\theta : \mathcal{Y} \to \mathcal{X}`$ via the Minkowski sum

$$
\Lambda_\theta(f) := S(f) + \lbrace T_\theta(f) \rbrace - S\bigl(K T_\theta(f)\bigr) = S(f) + P_{\mathcal{N}(K)}^S\bigl(T_\theta(f)\bigr),
$$

where $`P_{\mathcal{N}(K)}^S(w) := \{ w \} - S(K w) \subset \mathcal{N}(K)`$ extracts null-space components relative to $S$. In particular:

- **Unconditional data consistency (Theorem 1):** For any admissible selection operator $S$ and any mapping $`T_\theta : \mathcal{Y} \to \mathcal{X}`$, $`\Lambda_\theta(f)`$ is non-empty and **every** element $`u = v_1 + T_\theta(f) - v_2 \in \Lambda_\theta(f)`$ (with $`v_1 \in S(f)`$ and $`v_2 \in S(K T_\theta(f))`$) satisfies $`K u = K v_1 + K T_\theta(f) - K v_2 = f`$.
- **Classical DNSN as a special case:** Choosing the Hilbert-space linear selection operator $`S(y) = \{ K^\dagger y \}`$ collapses $`\Lambda_\theta(f)`$ to the singleton classical DNSN estimator $`K^\dagger f + (I - K^\dagger K) T_\theta(f)`$.

### 3. Offline Residual Training & Experimental Realisation (Section 3.2, Eqs. (5)–(6))

Pre-computing feasible baselines $`u_j^0 \in S_J(f_j)`$ for each training pair $`(u_j^\dagger, f_j)`$ yields exact null-space residual targets $`r_j^\dagger := u_j^\dagger - u_j^0 \in \mathcal{N}(K)`$. In a general Banach space, a network $`T_\theta(f_j)`$ can be fitted directly to $`r_j^\dagger`$ offline without differentiating through iterative solvers (and whenever $`T_\theta(f_j) = r_j^\dagger`$ and $`0 \in S_J(0)`$, we obtain $`u_j^\dagger \in \Lambda_\theta(f_j)`$).

In our finite-dimensional Hilbert-space SPI and MRI experiments (`GeneralisedDNSN` in [gdnsn.py](src/deep_nullspace/gdnsn.py)), we vary the baseline selection operator $`u^0 \in S_J(f)`$ while parameterising $`T_\theta(f) := (I - K^\dagger K)\, U_\theta(u^0)`$ for an image-to-image network $`U_\theta : \mathcal{X} \to \mathcal{X}`$. Because $`K T_\theta(f) = 0`$, whenever $`0 \in S_J(0)`$ one can select $`v_2 = 0 \in S_J(K T_\theta(f)) = S_J(0)`$ in $`\Lambda_\theta(f)`$, avoiding a second variational solve and yielding an exact single-valued representative of the G-DNSN set:

$$
\hat{u}_\theta(f) := u^0 + (I - K^\dagger K) U_\theta(u^0) \in \Lambda_\theta(f), \qquad u^0 \in S_J(f),
$$

trained offline via the $`\ell^1`$–SSIM objective ($\alpha = 0.8$):

$$
\min_\theta \frac{1}{N_{\mathrm{train}}} \sum_{j=1}^{N_{\mathrm{train}}} \left[ \alpha \lVert \hat{u}_\theta(f_j) - u_j^\dagger \rVert_1 + (1 - \alpha) \left(1 - \mathrm{SSIM}\bigl(\hat{u}_\theta(f_j), u_j^\dagger\bigr)\right) \right].
$$

Full mathematical algorithms, solver settings, and Section 4.1 hyperparameters are documented in [docs/algorithms.md](docs/algorithms.md).

---

## Benchmarks & Visual Gallery (Table 1, Figures 2–4)

Quantitative test-set comparison across $`N_{\mathrm{test}} = 100`$ held-out images for 90% Single-Pixel Imaging (AFHQ-Cat) and $4\times$ Single-Coil Brain MRI (IXI T2), evaluated both in-distribution and under **zero-shot forward-operator shift** without retraining:

| Experiment | Forward Operator | Selection Operator | Selection $u^0$ (PSNR / SSIM) | G-DNSN $`\hat{u}_\theta(f)`$ (PSNR / SSIM) |
| :--- | :--- | :--- | :---: | :---: |
| **SPI (90%)** | Scrambled Hadamard *(no shift)* | **CRR** | `25.51 ± 2.48` / `0.701 ± 0.081` | **`26.08 ± 2.63` / `0.733 ± 0.078`** |
| **SPI (90%)** | Scrambled Hadamard *(no shift)* | **TV** | `24.43 ± 2.41` / `0.643 ± 0.092` | `25.45 ± 2.59` / `0.702 ± 0.081` |
| **SPI (90%)** | Scrambled Hadamard *(no shift)* | **MP** | `14.06 ± 2.08` / `0.182 ± 0.054` | `23.28 ± 2.05` / `0.591 ± 0.072` |
| **SPI (90%)** | Gaussian matrix *(operator shift)* | **CRR** | `25.06 ± 2.39` / `0.682 ± 0.078` | `25.12 ± 2.54` / **`0.705 ± 0.075`** |
| **SPI (90%)** | Gaussian matrix *(operator shift)* | **TV** | `24.43 ± 2.40` / `0.643 ± 0.092` | **`25.38 ± 2.55`** / `0.701 ± 0.081` |
| **SPI (90%)** | Gaussian matrix *(operator shift)* | **MP** | `7.07 ± 1.67` / `0.041 ± 0.019` | `15.69 ± 1.27` / `0.230 ± 0.038` |
| **MRI ($4\times$)** | 1D Cartesian *(no shift)* | **CRR** | `27.48 ± 1.37` / `0.835 ± 0.029` | **`32.15 ± 1.67` / `0.944 ± 0.015`** |
| **MRI ($4\times$)** | 1D Cartesian *(no shift)* | **TV** | `26.71 ± 1.43` / `0.792 ± 0.032` | `31.31 ± 1.67` / `0.930 ± 0.017` |
| **MRI ($4\times$)** | 1D Cartesian *(no shift)* | **MP** | `22.05 ± 1.00` / `0.527 ± 0.040` | `30.31 ± 1.53` / `0.908 ± 0.022` |
| **MRI ($4\times$)** | Radial spokes *(operator shift)* | **CRR** | `30.87 ± 1.71` / `0.885 ± 0.035` | **`31.61 ± 1.66` / `0.869 ± 0.029`** |
| **MRI ($4\times$)** | Radial spokes *(operator shift)* | **TV** | `29.28 ± 1.76` / `0.810 ± 0.055` | `30.29 ± 1.71` / `0.846 ± 0.041` |
| **MRI ($4\times$)** | Radial spokes *(operator shift)* | **MP** | `24.03 ± 0.98` / `0.431 ± 0.033` | `25.80 ± 0.99` / `0.521 ± 0.025` |

### Zero-Shot Operator-Shift Visualisations

<p align="center">
  <img src="assets/fig3_spi90_gaussian_shift.png" alt="Figure 3: 90% SPI zero-shot operator shift to Gaussian sensing matrix comparing CRR, TV, and MP" width="95%">
</p>
<p align="center">
  <em>Figure 3 (SPI Operator Shift): Models trained solely on 90% scrambled Hadamard measurements evaluated zero-shot on an unseen Gaussian sensing matrix (seed 1). CRR and TV retain coherent structure, whereas MP collapses under the mismatched pseudoinverse.</em>
</p>

<p align="center">
  <img src="assets/fig4_mri_brain_x4_radial_shift.png" alt="Figure 4: 4x Brain MRI zero-shot operator shift to radial spokes k-space sampling comparing CRR, TV, and MP" width="95%">
</p>
<p align="center">
  <em>Figure 4 (MRI Operator Shift): Models trained solely on 1D vertical Cartesian 4&times; k-space masks evaluated zero-shot on unseen radial spokes masks.</em>
</p>

<details>
<summary><strong>Expand Figure 2: In-Distribution 90% Scrambled Hadamard SPI Comparison</strong></summary>

<p align="center">
  <img src="assets/fig2_spi90_scrambled_hadamard.png" alt="Figure 2: 90% Scrambled Hadamard SPI comparison for CRR, TV, and MP" width="95%">
</p>
<p align="center">
  <em>Figure 2 (SPI In-Distribution): Held-out AFHQ-Cat test evaluation under the 90% scrambled Hadamard training operator (seed 0).</em>
</p>

</details>

---

## Paper-to-Code Map

| Paper Element | Description | Code / Documentation Location |
| :--- | :--- | :--- |
| **Definitions 1–2 & Eq. (3)** | Variational selection operators $`S_{\mathrm{MP}}`$, $`S_{\mathrm{TV}}`$, $`S_{\mathrm{CRR}}`$ | [`SelectionOperator`, `MoorePenroseSelector`, `TotalVariationSelector`, `CRRSelector`](src/deep_nullspace/selection.py) |
| **Definition 3, Theorem 1 & Eq. (4)–(5)** | Set-valued $`\Lambda_\theta(f) := S(f) + \{T_\theta(f)\} - S(K T_\theta(f))`$ and Hilbert-space realisation $`\hat{u}_\theta(f) \in \Lambda_\theta(f)`$ | [`GeneralisedDNSN`](src/deep_nullspace/gdnsn.py) |
| **Eq. (6)** | $`\ell^1`$–SSIM training loss ($\alpha = 0.8$) | [`residual_loss`](src/deep_nullspace/training.py) |
| **Algorithm 1 (PDHG)** | Dual-extrapolated projected PDHG for $`S_{\mathrm{TV}}`$ | [`solve_tv_selection_projected`](src/deep_nullspace/solvers.py) |
| **Algorithm 2 (CRR-FISTA)** | Restarted projected FISTA with pre-trained `RidgeRegularizer` | [`CRRSelector`](src/deep_nullspace/selection.py), [`RidgeRegularizer`](src/deep_nullspace/crr.py) |
| **Algorithm 3 & Section 4.1** | Offline caching, U-Net (`UNet` + `HaarDWT` + `SpectralSpatialBlock`), hyperparameters | [`networks.py`](src/deep_nullspace/networks.py), [docs/algorithms.md](docs/algorithms.md) |
| **SPI Forward Operators** | Scrambled/unscrambled Hadamard and Gaussian CS matrices ($K$) | [`SinglePixelPhysics`](src/deep_nullspace/physics.py), [spi.py](src/deep_nullspace/spi.py) |
| **MRI Forward Operators** | Single-coil 1D Cartesian & OOD k-space masks (`radial`, `spiral`, `random_2d`) | [`MRIPhysics`](src/deep_nullspace/physics.py), [`make_mri_ood_mask`](src/deep_nullspace/mri.py) |
| **Training Notebooks** | Full training and evaluation workflows for SPI and MRI | [train_single_pixel.ipynb](examples/train_single_pixel.ipynb), [train_mri.ipynb](examples/train_mri.ipynb) |
| **Table 1 & Figures 1–4** | Headless evaluation & PDF/PNG reproduction scripts | [`reproduce_table1.py`](scripts/reproduce_table1.py), [`reproduce_figures.py`](scripts/reproduce_figures.py) |

---

## Installation

Python 3.10+ and PyTorch 2.0+ are required. Install the editable package (which exposes CLI dependencies and automatic Hugging Face / IXI data utilities):

```bash
git clone https://github.com/model-based-and-data-driven-inversion/generalised-deep-nullspace-networks.git
cd generalised-deep-nullspace-networks

# Core package (training, evaluation, reproduction scripts, and CRR/IXI/AFHQ support)
pip install -e .

# Optional: include Jupyter, ipywidgets, TensorBoard, and pytest
pip install -e ".[notebooks,dev]"
```

Alternatively, with [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --extra notebooks --extra dev
```

---

## Quickstart & Reproduction

### 1. Instant CPU Smoke Check (No External Datasets Required)

Verify the full mathematical pipeline—exact data consistency ($`\lVert K\hat{u}_\theta(f) - f \rVert_2 / \lVert f \rVert_2 < 10^{-5}`$), operator shifts, and headless figure export—on bundled test imagery ([data/bsds_250087.jpg](data/bsds_250087.jpg)):

```bash
python scripts/reproduce_table1.py --smoke --output-dir outputs/smoke_table1
python scripts/reproduce_figures.py --smoke --output-dir outputs/smoke_figures
```

### 2. Full Paper Training & Evaluation

1. **Datasets:**
   - **AFHQ-Cat (SPI):** Downloaded and prepared automatically via `spi.py` using Hugging Face `datasets` (`huggan/AFHQv2`, cropped/resized to $128 \times 128$ greyscale).
   - **IXI Brain MRI:** Downloaded automatically on first run by `prepare_ixi_mri_dataset` (CC BY-SA 3.0) into `~/.cache/deep_nullspace/ixi`.
   - **FastMRI (optional):** Using FastMRI requires agreeing to the [NYU fastMRI Data Use Agreement](https://fastmri.med.nyu.edu/).
   - **CRR weights:** Pre-trained `RidgeRegularizer` weights are downloaded automatically and cached under `~/.cache/deep_nullspace/crr/`.
2. **Train Models:** Run [examples/train_single_pixel.ipynb](examples/train_single_pixel.ipynb) (`afhq_cat`, `N_test=100`, CRR/TV/MP) and [examples/train_mri.ipynb](examples/train_mri.ipynb) (`ixi`, `N_test=100`, CRR/TV/MP). Checkpoints and cached `(u, f, S(f))` splits are written to `runs/` and `data_cache/`.
3. **Reproduce Table 1 and Figures 1–4:**
   ```bash
   python scripts/reproduce_table1.py --output-dir outputs/table1
   python scripts/reproduce_figures.py --output-dir outputs/figures
   ```
   Pass `--spi-{crr,tv,mp}-ckpt` and `--mri-{crr,tv,mp}-ckpt` to override auto-discovery of the latest checkpoints in `runs/`.

### 3. Running the Test Suite

```bash
python tests/run_all_tests.py
```

> **Note on Additional Inverse Problems & Test Images:** Alongside the paper's SPI and MRI experiments, `examples/` and `scripts/` also retain companion notebooks and CLI scripts for image downscaling and inpainting using the same variational selection-operator framework. The bundled images ([data/bsds_106047.jpg](data/bsds_106047.jpg), [data/bsds_250087.jpg](data/bsds_250087.jpg)) originate from the Berkeley Segmentation Dataset (BSDS500) and are included solely for automated unit tests and smoke checks.

---

## Licence & Commercial Use

This software is released under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**; see [LICENSE](LICENSE) for the full licence text.

- **Academic and Research Use:** You are free to study, use, modify, and redistribute this software and derivative works under the terms of GNU GPLv3, subject to clear attribution and citing the paper ([CITATION.cff](CITATION.cff)).
- **Commercial / Closed-Source Licensing:** Incorporating this software (or derivative works) into proprietary or closed-source commercial products without releasing source code under GPLv3 is **not** permitted under GPLv3. For commercial licensing enquiries, please contact **University College London (UCL)** / UCL Business via [martin.benning@ucl.ac.uk](mailto:martin.benning@ucl.ac.uk) or [sc.tudosie@ucl.ac.uk](mailto:sc.tudosie@ucl.ac.uk) (Department of Computer Science, University College London).

---

## Citation

If you find this repository or paper useful in your research, please cite:

```bibtex
@inproceedings{lin2027generalised,
  author    = {Lin, Zihan and Tudosie, Serban Cristian and Arridge, Simon and Kereta, {\v{Z}}eljko and Benning, Martin},
  title     = {Generalised Deep Null Space Networks with Variational Selection Operators},
  booktitle = {Proceedings of the First UK Conference on Inverse Problems},
  editor    = {Lesnic, D. and Kinash, N.},
  publisher = {Leeds University Press},
  year      = {2027},
  address   = {Leeds, UK}
}
```

---

## Acknowledgements

SCT acknowledges support from UKRI grant EP/X030733/1 and the European Union grant GA101072354. SA and MB acknowledge support from the EPSRC Maths4DL grant The Mathematics of Deep Learning, grant reference EP/V026259/1 (UKRI project reference UKRI11157); MB acknowledges support from Google through complimentary upgraded access to Google Antigravity for scientific workflows. ZK acknowledges support from the EPSRC grant EP/X010740/1.
