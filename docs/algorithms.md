# Algorithms, Solvers, and Experimental Details

This document supplements Section 3 and Section 4.1 of *Generalised Deep Null Space Networks with Variational Selection Operators* (*Proceedings of the First UK Conference on Inverse Problems*, 2027) with full algorithmic details corresponding to the codebase (`src/deep_nullspace/`).

---

## 1. Exact Affine Projection onto the Feasible Set

For a linear forward operator $K : \mathcal{X} \to \mathcal{Y}$ and noiseless measurement $f = K u^\dagger$, the affine feasible set of exact data-consistent candidates is

$$
\mathcal{F}(f) := \lbrace u \in \mathcal{X} : K u = f \rbrace.
$$

The Euclidean orthogonal projection onto $\mathcal{F}(f)$ has the closed form

$$
\Pi_{\mathcal{F}(f)}(z) = K^\dagger f + (I - K^\dagger K) z = z + K^\dagger (f - K z).
$$

For the two forward operators studied in the paper (`src/deep_nullspace/physics.py`):

- **Single-pixel imaging (`SinglePixelPhysics`, $`K = M P_{\mathrm{col}}`$ or $K = G$):** Under subsampling ($m < n$), the scrambled Walsh–Hadamard operator $`K = M H P_{\mathrm{col}}`$ has orthonormal rows ($`K K^* = I_m`$), giving $`K^\dagger = K^*`$. For the Gaussian sensing matrix $`G \in \mathbb{R}^{m \times n}`$, the full-row-rank Moore–Penrose pseudoinverse is $`G^\dagger = G^\top (G G^\top)^{-1}`$, solved via Cholesky factorisation of the $m \times m$ Gram matrix $`(G G^\top + 10^{-6} I_m)`$ in `SinglePixelPhysics.A_dagger`.
- **Single-coil MRI (`MRIPhysics`, $K = M \mathcal{F}$):** $\mathcal{F}$ is the orthonormal 2D Fourier transform (`torch.fft.fft2(..., norm="ortho")`), so $`K^\dagger = \mathcal{F}^* M^*`$ and the null-space projector simplifies to $`(I - K^\dagger K) = \mathcal{F}^* (I - M) \mathcal{F}`$, computed in $O(n \log n)$ operations.

In general Banach spaces, a **Generalised Deep Null Space Network (G-DNSN)** maps a measurement $`f \in \mathcal{R}(K)`$ to the set-valued estimate

$$
\Lambda_\theta(f) := S(f) + \lbrace T_\theta(f) \rbrace - S\bigl(K T_\theta(f)\bigr),
$$

which guarantees $K u = f$ for every $`u \in \Lambda_\theta(f)`$ whenever $`K v = f`$ for all $`v \in S(f)`$. In the paper's finite-dimensional Hilbert-space experiments (`GeneralisedDNSN` in `src/deep_nullspace/gdnsn.py`), choosing a baseline $`u^0 \in S_J(f)`$ and parameterising $`T_\theta(f) := (I - K^\dagger K)\, U_\theta(u^0)`$ gives $`K T_\theta(f) = 0`$. Whenever $`0 \in S_J(0)`$, taking the zero representative $`v_2 = 0 \in S_J(K T_\theta(f)) = S_J(0)`$ avoids a second iterative solve and yields the single-valued member

$$
\hat{u}_\theta(f) = u^0 + (I - K^\dagger K) U_\theta(u^0) \in \Lambda_\theta(f),
$$

which satisfies $`K \hat{u}_\theta(f) = K u^0 + K(I - K^\dagger K) U_\theta(u^0) = f`$ up to floating-point precision regardless of $`U_\theta`$ or shifts in the forward operator $K$ at test time.

---

## 2. Algorithm 1: Projected PDHG for $`S_{\mathrm{TV}}(f)`$

The Total Variation selection operator (`TotalVariationSelector` in `src/deep_nullspace/selection.py`, backed by `solve_tv_selection_projected` in `src/deep_nullspace/solvers.py`) solves

$$
S_{\mathrm{TV}}(f) \in \arg\min_{u \in \mathcal{X}} \lVert \nabla u \rVert_{2,1} \quad \text{subject to} \quad K u = f.
$$

Let $\nabla$ denote finite-difference spatial gradients with norm bound $`\lVert \nabla \rVert_2^2 \le 8`$, $`\iota_{\mathcal{F}(f)}`$ the convex indicator of the feasible set, and $`\iota_{\lVert \cdot \rVert_{2,\infty} \le 1}`$ the dual $`L^\infty`$ unit-ball constraint on the gradient field $p$. Dual-extrapolated projected Primal–Dual Hybrid Gradient (PDHG) iterates:

1. Initialise $u^{(0)} = K^\dagger f$, $p^{(0)} = 0$, step sizes $\tau = \sigma = \frac{0.99}{\sqrt{8}}$.
2. For $`k = 0, \dots, N_{\max} - 1`$:
   - **Dual proximal step:** $`p^{(k+1)} = \Pi_{\lVert \cdot \rVert_{2,\infty} \le 1}\!\left( p^{(k)} + \sigma \nabla u^{(k)} \right)`$
   - **Dual extrapolation:** $\bar{p}^{(k+1)} = 2 p^{(k+1)} - p^{(k)}$
   - **Primal projected step:** $`u^{(k+1)} = \Pi_{\mathcal{F}(f)}\!\left( u^{(k)} - \tau \nabla^* \bar{p}^{(k+1)} \right)`$
   - **Stopping criterion:** After at least `min_iters = 25`, stop when both $`\lVert u^{(k+1)} - u^{(k)} \rVert_2 / \lVert u^{(k)} \rVert_2 \le \mathrm{tol}_{\mathrm{primal}}`$ and $`\lVert p^{(k+1)} - p^{(k)} \rVert_2 / \lVert p^{(k)} \rVert_2 \le \mathrm{tol}_{\mathrm{dual}}`$ (`tol_primal = tol_dual = 1e-4`).

**Paper parameters:** `max_iters = 500`, `tol_primal = tol_dual = 1e-4` (`tol_step = 1e-4`), `min_iters = 25`, $\tau = \sigma = 0.99 / \sqrt{8}$, `method = "projected"`.

---

## 3. Algorithm 2: Restarted Projected FISTA for $`S_{\mathrm{CRR}}(f)`$

The Convex Ridge Regulariser selection operator (`CRRSelector` in `src/deep_nullspace/selection.py`, wrapping `RidgeRegularizer` in `src/deep_nullspace/crr.py`) solves

$$
S_{\mathrm{CRR}}(f) \in \arg\min_{u \in \mathcal{X}} R_{\mathrm{CRR}}(u) \quad \text{subject to} \quad K u = f,
$$

where $`R_{\mathrm{CRR}}`$ is a smooth convex learned ridge regulariser evaluated at noise-scale parameter $`\sigma_{\mathrm{CRR}} = 5.0`$ (using pre-trained weights automatically cached under `~/.cache/deep_nullspace/crr/`). Projected FISTA with adaptive O'Donoghue–Candès gradient restarts iterates:

1. Initialise $`u^{(0)} = y^{(0)} = \Pi_{\mathcal{F}(f)}(K^\dagger f)`$, $`t_0 = 1`$, and step size $`\tau = \mathrm{step\_scale} / \max(L_{\mathrm{CRR}}, 10^{-6})`$ with `step_scale = 10.0`.
2. For $`k = 0, \dots, N_{\max} - 1`$:
   - **Gradient + feasibility projection:** $`u^{(k+1)} = \Pi_{\mathcal{F}(f)}\!\left( y^{(k)} - \tau \nabla R_{\mathrm{CRR}}(y^{(k)}) \right)`$
   - **Adaptive restart test:** If $`\langle y^{(k)} - u^{(k+1)}, u^{(k+1)} - u^{(k)} \rangle > 0`$, set $`\beta_k = 0`$ and reset $`t_{k+1} = 1`$; otherwise compute $`t_{k+1} = \frac{1}{2}\left(1 + \sqrt{1 + 4 t_k^2}\right)`$ and $`\beta_k = (t_k - 1)/t_{k+1}`$.
   - **Nesterov momentum update:** $`y^{(k+1)} = u^{(k+1)} + \beta_k (u^{(k+1)} - u^{(k)})`$.
   - **Stopping criterion:** Checked every 20 iterations and at $`k + 1 = N_{\max}`$; stop when $`\lVert u^{(k+1)} - u^{(k)} \rVert_2 / \max(\lVert u^{(k+1)} \rVert_2, 10^{-12}) < \mathrm{tol}_{\mathrm{step}}`$.

For complex-valued single-coil MRI tensors $(B, 2, H, W)$, `CRRSelector` applies the regulariser along the real and imaginary channels via its channel-wise regularisation interface while projecting the full complex iterate onto $\lbrace u : K u = f \rbrace$.

**Paper parameters:** `sigma = 5.0`, `max_iters = 150`, `tol_step = 1e-4`, `step_scale = 10.0`.

---

## 4. Algorithm 3: Offline Selection Caching and Residual Training

Because every selection operator $`S(f_j)`$ is fixed prior to network optimisation and satisfies $`K S(f_j) = f_j`$, computing the selection offline once per dataset decouples expensive variational optimisation from neural network backpropagation (`SelectionPairDataset` in `src/deep_nullspace/data.py` and `residual_loss` in `src/deep_nullspace/training.py`):

1. **Offline cache construction:** For each sample $`u_j^\dagger`$ in the training/test split, generate $`f_j = K u_j^\dagger`$ and pre-compute $`u_j^0 = S(f_j)`$, saving `(u, f, selection)` triples alongside forward-operator metadata.
2. **Forward pass during training:** Given cached $`(u_j^\dagger, f_j, u_j^0)`$:

   $$
   \hat{u}_\theta(f_j) = u_j^0 + (I - K^\dagger K) U_\theta(u_j^0).
   $$

   Notice that no iterative solver runs inside the training loop, and if a linear null-space network uses `residual_loss`, the target residual reduces directly against $`(u_j^\dagger, u_j^0)`$.
3. **Training objective (Equation 6):** Minimise

   $$
   \min_\theta \frac{1}{N_{\mathrm{train}}} \sum_{j=1}^{N_{\mathrm{train}}} \left[ \alpha \lVert \hat{u}_\theta(f_j) - u_j^\dagger \rVert_1 + (1 - \alpha) \left(1 - \mathrm{SSIM}(\hat{u}_\theta(f_j), u_j^\dagger)\right) \right], \qquad \alpha = 0.8.
   $$

   In `l1_ssim` (`src/deep_nullspace/training.py`), the weighted $`\ell_1`$–SSIM objective ($\alpha = 0.8$) is evaluated directly on the reconstruction and target tensors (the two real/imaginary channels for MRI), whereas MRI PSNR and SSIM evaluation metrics (`src/deep_nullspace/mri.py`) are computed on complex magnitudes $`\lvert \cdot \rvert`$.

---

## 5. Architecture and Hyperparameter Summary (Section 4.1)

| Component | Single-Pixel Imaging (SPI, 90%) | Single-Coil MRI ($4\times$) | Source Module |
| :--- | :--- | :--- | :--- |
| Input / Output channels | $1 \to 1$ (greyscale, $128 \times 128$) | $2 \to 2$ (real/imag, $128 \times 128$) | `networks.py` (`UNet`) |
| Base width (`base_channels`) | $c = 16$ | $c = 32$ | `networks.py` (`UNet`) |
| Spectral–spatial mixing (`use_fft`) | `True` (`fft_all_levels=True`) | `True` (`fft_all_levels=False`) | `networks.py` (`SpectralSpatialBlock`) |
| Haar wavelet up/downsampling (`use_haar`) | `True` | `True` | `networks.py` (`HaarDWT`, `HaarIDWT`) |
| Trainable parameter count | 5.08M | 17.20M | `networks.py` (`UNet`) |
| Selection operators | `crr`, `tv`, `mp` | `crr`, `tv`, `mp` | `selection.py` |
| Optimiser | `AdamW`, `weight_decay=1e-4` | `AdamW`, `weight_decay=1e-4` | `spi.py` / `mri.py` |
| Learning rate schedule | Cosine annealing $5\times 10^{-4} \to 10^{-5}$ | Cosine annealing $5\times 10^{-4} \to 10^{-5}$ | `spi.py` / `mri.py` |
| Epochs / Batch size | 10 epochs / batch size 32 | 10 epochs / batch size 32 | `examples/train_*.ipynb` |
| Gradient clipping | $`\ell_2`$ norm $\le 1.0$ | $`\ell_2`$ norm $\le 1.0$ | `spi.py` / `mri.py` |
| Dataset & split | AFHQ-Cat (`N_test = 100`) | IXI T2 Brain (`N_train = 9000`, `N_test = 100`) | `spi.py` / `mri.py` |
| In-distribution operator $K$ | Scrambled Hadamard (10% rows, seed 0) | 1D vertical Cartesian (8% ACS) | `physics.py` |
| Zero-shot operator shift $K'$ | Gaussian sensing matrix (seed 1) | Radial spokes (~25% sampled, seed 0) | `physics.py`, `mri.py` |
