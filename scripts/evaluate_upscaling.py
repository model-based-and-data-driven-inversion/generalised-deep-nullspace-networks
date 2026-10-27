"""Evaluate selection operators and trained generalised DNSNs on a test split.

Compares, on every test image,
    Moore-Penrose K^dagger f, projected bicubic, S_TV(f), S_W(f) (wavelet frame),
and for every trained model (each with its own selection S)
    S(f) + T(f) (direct residual, not data consistent) and Lambda_theta(f),
reporting PSNR, SSIM, TV and the relative measurement residual, and exports
    metrics.json / metrics.md            - per-image values and the summary table,
    fig_selections_residuals.{pdf,png}   - selections and null-space residuals (Fig. 2 style),
    fig_gdnsn_decomposition.{pdf,png}    - true vs learned null-space component per model,
    fig_comparison.{pdf,png}             - reconstructions of several test images.

Selections are read from the test cache of the matching selector (e.g.
bsds500_test_s128_x4_db2L1.pt next to bsds500_test_s128_x4.pt) when it exists,
and computed otherwise.

Example:
    python scripts/evaluate_upscaling.py \
        --test-cache data_cache/bsds500_test_s128_x4.pt \
        --model TV runs/bsds500_s128_x4_tv/best.pt \
        --model db2 runs/bsds500_s128_x4_db2L1/best.pt \
        --out runs/eval_bsds500_s128_x4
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
from deep_nullspace.selection import build_selector, selector_tag, ProjectedInterpolationSelector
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

SELECTION_OPS = {"mp": r"K^\dagger", "tv": r"S_{\mathrm{TV}}", "wavelet": r"S_{W}"}
SELECTION_SYMBOLS = {"mp": r"K^\dagger f", "tv": r"S_{\mathrm{TV}}(f)", "wavelet": r"S_{W}(f)"}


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
    parser = argparse.ArgumentParser(description="Evaluate selections and generalised DNSNs.")
    parser.add_argument("--test-cache", type=str, required=True,
                        help="Any test cache of the split; defines u and f.")
    parser.add_argument("--model", nargs=2, action="append", metavar=("LABEL", "CHECKPOINT"),
                        required=True, help="Trained model to evaluate (repeatable).")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--selector-iters", type=int, default=20000,
                        help="Max PDHG iterations for computed selections and S(K T).")
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--wavelet", type=str, default="db2",
                        help="Orthogonal PyWavelets wavelet of the S_W row (e.g. haar, db2).")
    parser.add_argument("--wavelet-levels", type=int, default=1,
                        help="Frame levels (1 was best on the BSDS500 x4 validation split).")
    parser.add_argument("--figure-index", type=int, default=None,
                        help="Test image for the single-image figures (default: median gain "
                             "of the first model over its selection).")
    parser.add_argument("--comparison-indices", type=int, nargs="*", default=None,
                        help="Test images for the comparison figure (default: 4 spread over gains).")
    parser.add_argument("--batch-size", type=int, default=50)
    args = parser.parse_args()

    device = get_device()
    test_cache = Path(args.test_cache)
    data = SelectionPairDataset(test_cache)
    meta = data.metadata
    names = meta.get("names", [str(i) for i in range(len(data))])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_size = (meta["channels"], meta["size"], meta["size"])
    physics = DownscalingPhysics(img_size=img_size, factor=meta["factor"],
                                 filter=meta["filter"], device=device)
    # Keep everything on the device: CPU torch kernels next to NumPy's MKL clash
    # over the OpenMP runtime on Windows conda installations.
    u_all, f_all = data.u.to(device), data.f.to(device)
    stem = test_cache.stem
    own_tag = selector_tag(meta.get("selector", "tv"), meta.get("wavelet", "db2"),
                           meta.get("wavelet_levels", 1))
    split_stem = stem[:len(stem) - len(own_tag)] if own_tag else stem

    selections = {}

    def selection(kind: str, wavelet: str, levels: int) -> torch.Tensor:
        """S(f) for the test split, from its cache if available, else computed."""
        key = (kind, wavelet if kind == "wavelet" else None, levels if kind == "wavelet" else None)
        if key in selections:
            return selections[key]
        path = test_cache.parent / f"{split_stem}{selector_tag(kind, wavelet, levels)}.pt"
        if kind != "mp" and path.exists():
            cached = SelectionPairDataset(path)
            if not torch.equal(cached.f, data.f):
                raise ValueError(f"{path} was built from different measurements")
            selections[key] = cached.selection.to(device)
            print(f"  {kind} selection from {path}")
        else:
            selector = build_selector(physics, kind, wavelet=wavelet, wavelet_levels=levels,
                                      max_iters=args.selector_iters, tol_step=args.tol,
                                      method="auto")
            with torch.no_grad():
                selections[key] = torch.cat([selector(f_all[i:i + args.batch_size])
                                             for i in range(0, len(data), args.batch_size)])
            print(f"  {kind} selection computed")
        return selections[key]

    # ---------------------------------------------------------------
    # Reconstructions
    # ---------------------------------------------------------------
    titles = {
        "mp": r"Moore--Penrose $K^\dagger f$",
        "bicubic": r"Projected bicubic",
        "tv": r"TV selection $S_{\mathrm{TV}}(f)$",
        "wavelet": rf"Wavelet selection $S_{{W}}(f)$ ({args.wavelet})",
    }
    table_names = {
        "mp": "Moore-Penrose", "bicubic": "Projected bicubic", "tv": "TV selection",
        "wavelet": f"Wavelet selection ({args.wavelet}, {args.wavelet_levels} level"
                   f"{'s' if args.wavelet_levels > 1 else ''})",
    }
    outputs = {
        "mp": selection("mp", args.wavelet, args.wavelet_levels),
        "tv": selection("tv", args.wavelet, args.wavelet_levels),
        "wavelet": selection("wavelet", args.wavelet, args.wavelet_levels),
    }
    with torch.no_grad():
        outputs["bicubic"] = ProjectedInterpolationSelector(physics)(f_all)

    models = []
    for label, checkpoint_path in args.model:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        train_meta = checkpoint["config"]["cache_metadata"]
        for key in ("size", "channels", "factor", "filter"):
            if train_meta.get(key) != meta.get(key):
                raise ValueError(f"Model '{label}' was trained with {key}={train_meta.get(key)}, "
                                 f"test cache has {meta.get(key)}")
        kind = train_meta.get("selector", "tv")
        wavelet, levels = train_meta.get("wavelet", "db2"), train_meta.get("wavelet_levels", 1)
        selector = build_selector(physics, kind, wavelet=wavelet, wavelet_levels=levels,
                                  max_iters=args.selector_iters, tol_step=args.tol,
                                  method="auto")
        network = UNet(meta["channels"], meta["channels"],
                       base_channels=checkpoint["config"].get("base_channels", 64)).to(device)
        model = GeneralisedDNSN(physics, selector, network)
        load_checkpoint(checkpoint_path, model, map_location=device)
        model.network.eval()

        base_all = selection(kind, wavelet, levels)
        direct, gdnsn = [], []
        with torch.no_grad():
            for i in range(0, len(data), args.batch_size):
                base = base_all[i:i + args.batch_size]
                t = model.hallucinate(base)
                direct.append(base + t)
                gdnsn.append(base + model.null_space_component(t))
                print(f"  [{label}] reconstructed {min(i + args.batch_size, len(data))}/"
                      f"{len(data)}", flush=True)
        symbol, op = SELECTION_SYMBOLS[kind], SELECTION_OPS[kind]
        outputs[f"direct_{label}"] = torch.cat(direct)
        outputs[f"gdnsn_{label}"] = torch.cat(gdnsn)
        titles[f"direct_{label}"] = rf"${symbol} + T_\theta(f)$"
        titles[f"gdnsn_{label}"] = rf"G-DNSN, $S = {op}$"
        table_names[f"direct_{label}"] = f"{label}: S + T (direct, no 2nd selection)"
        table_names[f"gdnsn_{label}"] = f"{label}: G-DNSN"
        models.append({"label": label, "kind": kind, "base": base_all, "symbol": symbol,
                       "epoch": checkpoint["epoch"], "checkpoint": checkpoint_path})

    order_keys = ["mp", "bicubic", "tv", "wavelet"] + \
        [f"{p}_{m['label']}" for m in models for p in ("direct", "gdnsn")]

    # ---------------------------------------------------------------
    # Metrics
    # ---------------------------------------------------------------
    per_image = {k: {"psnr": [], "ssim": [], "tv": [], "rel_residual": []} for k in order_keys}
    for k in order_keys:
        x = outputs[k]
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
    summary["gt_tv_mean"] = float(np.mean([calculate_tv(u_all[i:i + 1]) for i in range(len(data))]))

    lines = [f"Test cache `{test_cache.name}` ({len(data)} images, "
             f"{meta['channels']}x{meta['size']}x{meta['size']}, x{meta['factor']}). Models: "
             + ", ".join(f"{m['label']} (S = {m['kind']}, epoch {m['epoch']})" for m in models)
             + ".", "",
             "| Method | PSNR (dB) | SSIM | TV | max ‖Ku − f‖/‖f‖ |",
             "| :--- | :---: | :---: | :---: | :---: |"]
    for k in order_keys:
        s = summary[k]
        lines.append(f"| {table_names[k]} | {s['psnr_mean']:.2f} ± {s['psnr_std']:.2f} | "
                     f"{s['ssim_mean']:.3f} ± {s['ssim_std']:.3f} | {s['tv_mean']:,.0f} | "
                     f"{s['rel_residual_max']:.1e} |")
    lines += ["", f"Ground-truth mean TV: {summary['gt_tv_mean']:,.0f}."]
    gains = {}
    for m in models:
        own = np.array(per_image[f"gdnsn_{m['label']}"]["psnr"])
        base_key = m["kind"] if m["kind"] in ("mp", "tv") else "wavelet"
        gain = own - np.array(per_image[base_key]["psnr"])
        gains[m["label"]] = gain
        summary[f"gain_{m['label']}"] = {"psnr_gain_mean": float(gain.mean()),
                                         "psnr_gain_min": float(gain.min()),
                                         "improved": int((gain > 0).sum()), "n": int(len(gain))}
        lines.append(f"{m['label']}: G-DNSN vs its selection: mean gain {gain.mean():.2f} dB, "
                     f"min {gain.min():.2f} dB, improved on {int((gain > 0).sum())}/{len(gain)}.")
    if len(models) > 1:
        a, b = models[0]["label"], models[1]["label"]
        diff = np.array(per_image[f"gdnsn_{b}"]["psnr"]) - np.array(per_image[f"gdnsn_{a}"]["psnr"])
        summary[f"{b}_vs_{a}"] = {"psnr_diff_mean": float(diff.mean()),
                                  "better": int((diff > 0).sum()), "n": int(len(diff))}
        lines.append(f"G-DNSN {b} vs {a}: mean {diff.mean():+.2f} dB, "
                     f"{b} better on {int((diff > 0).sum())}/{len(diff)} images.")
    table = "\n".join(lines)
    (out_dir / "metrics.md").write_text(table + "\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(
        {"args": vars(args), "names": names, "models": [
            {k: v for k, v in m.items() if k != "base"} for m in models],
         "summary": summary, "per_image": per_image}, indent=2), encoding="utf-8")
    print(table)

    # ---------------------------------------------------------------
    # Figures
    # ---------------------------------------------------------------
    order = np.argsort(gains[models[0]["label"]])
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
        ax.set_title(titles[k], pad=6)
        ax.set_xlabel(label(k, idx), fontsize=10)
        style_ax(ax)
        ax = fig.add_subplot(gs[1, j])
        ax.imshow(residual_image(u_i - x))
        ax.set_title(res_titles[k], pad=6)
        ax.set_xlabel(rf"$\|r\|_2 = {torch.norm(u_i - x).item():.1f}$", fontsize=10)
        style_ax(ax)
    save(fig, out_dir, "fig_selections_residuals")

    # True vs learned null-space component, one row per model.
    fig = plt.figure(figsize=(17.0, 3.9 * len(models)), facecolor="white")
    gs = GridSpec(len(models), 5, wspace=0.06, hspace=0.25,
                  left=0.01, right=0.99, top=0.94, bottom=0.04)
    for r, m in enumerate(models):
        base_key = m["kind"] if m["kind"] in ("mp", "tv") else "wavelet"
        out_key = f"gdnsn_{m['label']}"
        base_i, out_i = m["base"][idx:idx + 1], outputs[out_key][idx:idx + 1]
        s = m["symbol"]
        panels = [
            (tensor_to_numpy(u_i), r"Ground truth $u^\dagger$", ""),
            (tensor_to_numpy(base_i), titles[base_key], label(base_key, idx)),
            (tensor_to_numpy(out_i), titles[out_key], label(out_key, idx)),
            (residual_image(u_i - base_i), rf"True $u^\dagger - {s}$",
             rf"$\|\cdot\|_2 = {torch.norm(u_i - base_i).item():.1f}$"),
            (residual_image(out_i - base_i), rf"Learned $\Lambda_\theta(f) - {s}$",
             rf"$\|\cdot\|_2 = {torch.norm(out_i - base_i).item():.1f}$"),
        ]
        for j, (img, title, xlabel) in enumerate(panels):
            ax = fig.add_subplot(gs[r, j])
            ax.imshow(img)
            ax.set_title(title, pad=6)
            ax.set_xlabel(xlabel, fontsize=10)
            style_ax(ax)
    save(fig, out_dir, "fig_gdnsn_decomposition")

    # Reconstructions of several test images.
    cols = ["gt", "mp", "bicubic", "tv", "wavelet"] + [f"gdnsn_{m['label']}" for m in models]
    col_titles = {"gt": r"Ground truth $u^\dagger$", **titles}
    fig = plt.figure(figsize=(2.6 * len(cols), 2.75 * len(comparison)), facecolor="white")
    gs = GridSpec(len(comparison), len(cols), wspace=0.05, hspace=0.18,
                  left=0.01, right=0.99, top=0.95, bottom=0.03)
    for r, i in enumerate(comparison):
        for j, k in enumerate(cols):
            ax = fig.add_subplot(gs[r, j])
            x = u_all[i:i + 1] if k == "gt" else outputs[k][i:i + 1]
            ax.imshow(tensor_to_numpy(x), interpolation="nearest")
            if r == 0:
                ax.set_title(col_titles[k], pad=6, fontsize=10.5)
            ax.set_xlabel(names[i] if k == "gt" else label(k, i), fontsize=9.5)
            style_ax(ax)
    save(fig, out_dir, "fig_comparison")
    print(f"Saved metrics and figures to {out_dir}")


if __name__ == "__main__":
    main()
