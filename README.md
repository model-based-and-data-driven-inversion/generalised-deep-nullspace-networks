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

---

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
