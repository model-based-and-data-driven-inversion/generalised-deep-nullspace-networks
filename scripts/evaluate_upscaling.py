"""Evaluate selection operators and the trained generalised DNSN on a test cache.

Compares, on every test image,
    Moore-Penrose K^dagger f, projected bicubic, S_TV(f), S_W(f) (wavelet),
    S_TV(f) + T(f) (direct residual, not data consistent) and Lambda_theta(f),
reporting PSNR, SSIM, TV and the relative measurement residual, and exports
    metrics.json / metrics.md                  - per-image values and the summary table,
    fig_selections_residuals.{pdf,png}         - selections and null-space residuals (Fig. 2 style),
    fig_gdnsn_decomposition.{pdf,png}          - true vs learned null-space component,
    fig_comparison.{pdf,png}                   - reconstructions of several test images.

Example:
    python scripts/evaluate_upscaling.py \
        --test-cache data_cache/bsds500_test_s128_x4.pt \
        --checkpoint runs/bsds500_s128_x4_tv/best.pt
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import torch

from deep_nullspace.physics import DownscalingPhysics
from deep_nullspace.selection import (
    MoorePenroseSelector,
    TotalVariationSelector,
    WaveletSelector,
    ProjectedInterpolationSelector,
)
from deep_nullspace.networks import UNet
from deep_nullspace.gdnsn import GeneralisedDNSN
from deep_nullspace.data import SelectionPairDataset
from deep_nullspace.training import load_checkpoint
from deep_nullspace.metrics import (
    calculate_psnr,
    calculate_ssim,
    calculate_tv,
    calculate_relative_residual,
)
from deep_nullspace.utils import get_device, tensor_to_numpy

METHODS = {
    "mp": r"Moore--Penrose $K^\dagger f$",
    "bicubic": r"Projected bicubic",
    "tv": r"TV selection $S_{\mathrm{TV}}(f)$",
    "wavelet": r"Wavelet selection $S_{W}(f)$",
    "direct": r"$S_{\mathrm{TV}}(f) + T_\theta(f)$",
    "gdnsn": r"G-DNSN $\Lambda_\theta(f)$",
}
TABLE_NAMES = {
    "mp": "Moore-Penrose", "bicubic": "Projected bicubic", "tv": "TV selection",
    "wavelet": "Wavelet selection", "direct": "S_TV + T (direct, no 2nd selection)",
    "gdnsn": "G-DNSN",
}


def style_ax(ax, color="#333333", width=1.2):
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_edgecolor(color)
        s.set_linewidth(width)


def residual_image(r: torch.Tensor) -> np.ndarray:
    """Null-space residual displayed with mid-grey zero offset."""
    return np.clip(0.5 + tensor_to_numpy(r, clamp=False), 0.0, 1.0)


def save(fig, out_dir: Path, name: str) -> None:
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate selections and the generalised DNSN.")
    parser.add_argument("--test-cache", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out", type=str, default=None,
                        help="Output directory (default: <checkpoint dir>/eval_<cache>_<wavelet>).")
    parser.add_argument("--selector-iters", type=int, default=20000,
                        help="Max PDHG iterations for S_W(f) and the second selection S(K T).")
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--wavelet", type=str, default="db2",
                        help="Orthogonal PyWavelets wavelet of the undecimated frame (e.g. haar, db2).")
    parser.add_argument("--wavelet-levels", type=int, default=1,
                        help="Frame levels (1 was best on the BSDS500 x4 validation split).")
    parser.add_argument("--figure-index", type=int, default=None,
                        help="Test image for the single-image figures (default: median G-DNSN gain).")
    parser.add_argument("--comparison-indices", type=int, nargs="*", default=None,
                        help="Test images for the comparison figure (default: 4 spread over gains).")
    parser.add_argument("--batch-size", type=int, default=50)
    args = parser.parse_args()

    device = get_device()
    data = SelectionPairDataset(args.test_cache)
    meta = data.metadata
    names = meta.get("names", [str(i) for i in range(len(data))])
    out_dir = Path(args.out) if args.out else \
        Path(args.checkpoint).parent / f"eval_{Path(args.test_cache).stem}_{args.wavelet}"
    out_dir.mkdir(parents=True, exist_ok=True)

    img_size = (meta["channels"], meta["size"], meta["size"])
    physics = DownscalingPhysics(img_size=img_size, factor=meta["factor"],
                                 filter=meta["filter"], device=device)
    tv_selector = TotalVariationSelector(physics, max_iters=args.selector_iters,
                                         tol_step=args.tol, method="auto")
    wavelet_selector = WaveletSelector(physics, levels=args.wavelet_levels, wavelet=args.wavelet,
                                       max_iters=args.selector_iters, tol_step=args.tol,
                                       method="auto")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    network = UNet(meta["channels"], meta["channels"],
                   base_channels=checkpoint["config"].get("base_channels", 64)).to(device)
    model = GeneralisedDNSN(physics, tv_selector, network)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.network.eval()

    METHODS["wavelet"] = rf"Wavelet selection $S_{{W}}(f)$ ({args.wavelet})"
    TABLE_NAMES["wavelet"] = f"Wavelet selection ({args.wavelet}, {args.wavelet_levels} levels)"

    # ---------------------------------------------------------------
    # Reconstructions
    # ---------------------------------------------------------------
    outputs = {key: [] for key in METHODS}
    with torch.no_grad():
        for i in range(0, len(data), args.batch_size):
            u, f, base = (t[i:i + args.batch_size].to(device)
                          for t in (data.u, data.f, data.selection))
            t = model.hallucinate(base)
            outputs["mp"].append(MoorePenroseSelector(physics)(f))
            outputs["bicubic"].append(ProjectedInterpolationSelector(physics)(f))
            outputs["tv"].append(base)
            outputs["wavelet"].append(wavelet_selector(f))
            outputs["direct"].append(base + t)
            outputs["gdnsn"].append(base + model.null_space_component(t))
            print(f"  reconstructed {min(i + args.batch_size, len(data))}/{len(data)}", flush=True)
    # Keep everything on the device: CPU torch kernels next to NumPy's MKL clash
    # over the OpenMP runtime on Windows conda installations.
    outputs = {k: torch.cat(v) for k, v in outputs.items()}
    u_all, f_all = data.u.to(device), data.f.to(device)

    # ---------------------------------------------------------------
    # Metrics
    # ---------------------------------------------------------------
    per_image = {k: {"psnr": [], "ssim": [], "tv": [], "rel_residual": []} for k in METHODS}
    for k, x in outputs.items():
        for i in range(len(data)):
            xi, ui, fi = x[i:i + 1], u_all[i:i + 1], f_all[i:i + 1]
            per_image[k]["psnr"].append(calculate_psnr(xi.clamp(0, 1), ui))
            per_image[k]["ssim"].append(calculate_ssim(xi.clamp(0, 1), ui))
            per_image[k]["tv"].append(calculate_tv(xi))
            per_image[k]["rel_residual"].append(calculate_relative_residual(physics.A(xi), fi))
    summary = {k: {"psnr_mean": float(np.mean(v["psnr"])), "psnr_std": float(np.std(v["psnr"])),
                   "ssim_mean": float(np.mean(v["ssim"])), "ssim_std": float(np.std(v["ssim"])),
                   "tv_mean": float(np.mean(v["tv"])),
                   "rel_residual_max": float(np.max(v["rel_residual"]))}
               for k, v in per_image.items()}
    gain = np.array(per_image["gdnsn"]["psnr"]) - np.array(per_image["tv"]["psnr"])
    summary["gdnsn_vs_tv"] = {"psnr_gain_mean": float(gain.mean()), "psnr_gain_min": float(gain.min()),
                              "improved": int((gain > 0).sum()), "n": int(len(gain))}
    summary["gt_tv_mean"] = float(np.mean([calculate_tv(u_all[i:i + 1]) for i in range(len(data))]))

    lines = [f"Test cache `{Path(args.test_cache).name}` ({len(data)} images, "
             f"{meta['channels']}x{meta['size']}x{meta['size']}, x{meta['factor']}), "
             f"checkpoint epoch {checkpoint['epoch']}.", "",
             "| Method | PSNR (dB) | SSIM | TV | max ‖Ku − f‖/‖f‖ |",
             "| :--- | :---: | :---: | :---: | :---: |"]
    for k in METHODS:
        s = summary[k]
        lines.append(f"| {TABLE_NAMES[k]} | {s['psnr_mean']:.2f} ± {s['psnr_std']:.2f} | "
                     f"{s['ssim_mean']:.3f} ± {s['ssim_std']:.3f} | {s['tv_mean']:,.0f} | "
                     f"{s['rel_residual_max']:.1e} |")
    lines += ["", f"Ground-truth mean TV: {summary['gt_tv_mean']:,.0f}. "
              f"G-DNSN vs TV selection: mean gain {gain.mean():.2f} dB, min {gain.min():.2f} dB, "
              f"improved on {int((gain > 0).sum())}/{len(gain)} images."]
    table = "\n".join(lines)
    (out_dir / "metrics.md").write_text(table + "\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(
        {"args": vars(args), "names": names, "summary": summary, "per_image": per_image},
        indent=2), encoding="utf-8")
    print(table)

    # ---------------------------------------------------------------
    # Figures
    # ---------------------------------------------------------------
    order = np.argsort(gain)
    idx = args.figure_index if args.figure_index is not None else int(order[len(order) // 2])
    comparison = args.comparison_indices or [int(order[int(q * (len(order) - 1))])
                                             for q in (0.9, 0.6, 0.35, 0.1)]
    print(f"Single-image figures use test image {idx} ({names[idx]}); "
          f"comparison uses {comparison}.")

    plt.rcParams.update({"font.family": "serif", "font.size": 11.0,
                         "axes.titlesize": 12.0, "mathtext.fontset": "cm"})
    u_i = u_all[idx:idx + 1]

    def label(k, i):
        return f"{per_image[k]['psnr'][i]:.2f} dB / {per_image[k]['ssim'][i]:.3f}"

    # Fig. 2 style: selections (top) and their null-space residuals (bottom).
    sel_keys = ["mp", "tv", "wavelet"]
    res_titles = {"mp": r"$r^\dagger_{\mathrm{MP}} = u^\dagger - K^\dagger f$",
                  "tv": r"$r^\dagger_{\mathrm{TV}} = u^\dagger - S_{\mathrm{TV}}(f)$",
                  "wavelet": r"$r^\dagger_{W} = u^\dagger - S_{W}(f)$"}
    fig = plt.figure(figsize=(12.0, 8.4), facecolor="white")
    gs = GridSpec(2, 3, wspace=0.08, hspace=0.22, left=0.02, right=0.98, top=0.94, bottom=0.04)
    for j, k in enumerate(sel_keys):
        x = outputs[k][idx:idx + 1]
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(tensor_to_numpy(x))
        ax.set_title(METHODS[k], pad=6)
        ax.set_xlabel(label(k, idx), fontsize=10)
        style_ax(ax)
        ax = fig.add_subplot(gs[1, j])
        ax.imshow(residual_image(u_i - x))
        ax.set_title(res_titles[k], pad=6)
        ax.set_xlabel(rf"$\|r\|_2 = {torch.norm(u_i - x).item():.1f}$", fontsize=10)
        style_ax(ax)
    save(fig, out_dir, "fig_selections_residuals")

    # True vs learned null-space component.
    base_i, out_i = outputs["tv"][idx:idx + 1], outputs["gdnsn"][idx:idx + 1]
    panels = [
        (tensor_to_numpy(u_i), r"Ground truth $u^\dagger$", ""),
        (tensor_to_numpy(base_i), METHODS["tv"], label("tv", idx)),
        (tensor_to_numpy(out_i), METHODS["gdnsn"], label("gdnsn", idx)),
        (residual_image(u_i - base_i), r"True $u^\dagger - S_{\mathrm{TV}}(f)$",
         rf"$\|\cdot\|_2 = {torch.norm(u_i - base_i).item():.1f}$"),
        (residual_image(out_i - base_i), r"Learned $\Lambda_\theta(f) - S_{\mathrm{TV}}(f)$",
         rf"$\|\cdot\|_2 = {torch.norm(out_i - base_i).item():.1f}$"),
    ]
    fig = plt.figure(figsize=(17.0, 3.9), facecolor="white")
    gs = GridSpec(1, 5, wspace=0.06, left=0.01, right=0.99, top=0.88, bottom=0.08)
    for j, (img, title, xlabel) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(img)
        ax.set_title(title, pad=6)
        ax.set_xlabel(xlabel, fontsize=10)
        style_ax(ax)
    save(fig, out_dir, "fig_gdnsn_decomposition")

    # Reconstructions of several test images.
    cols = ["gt", "mp", "bicubic", "tv", "wavelet", "gdnsn"]
    titles = {"gt": r"Ground truth $u^\dagger$", **METHODS}
    fig = plt.figure(figsize=(2.6 * len(cols), 2.75 * len(comparison)), facecolor="white")
    gs = GridSpec(len(comparison), len(cols), wspace=0.05, hspace=0.18,
                  left=0.01, right=0.99, top=0.95, bottom=0.03)
    for r, i in enumerate(comparison):
        for j, k in enumerate(cols):
            ax = fig.add_subplot(gs[r, j])
            x = u_all[i:i + 1] if k == "gt" else outputs[k][i:i + 1]
            ax.imshow(tensor_to_numpy(x), interpolation="nearest")
            if r == 0:
                ax.set_title(titles[k], pad=6, fontsize=10.5)
            ax.set_xlabel(names[i] if k == "gt" else label(k, i), fontsize=9.5)
            style_ax(ax)
    save(fig, out_dir, "fig_comparison")
    print(f"Saved metrics and figures to {out_dir}")


if __name__ == "__main__":
    main()
