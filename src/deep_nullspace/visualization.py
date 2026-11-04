"""Publication-quality visualization for selection operators on downscaling inverse problems.

Generates the illustration replacing Figure 1.1 in the dissertation:
- True image u*
- Forward operator arrow K (Downscaling)
- Low-resolution measurement g = K u*
- Moore-Penrose pseudoinverse reconstruction K^dagger g (minimal L2-norm)
- Variational Total Variation selection S_{TV}(g) (minimal TV)
- Another feasible completion (projected bicubic interpolation)
- Mathematical annotations verifying exact data consistency K u = g
"""

from __future__ import annotations

import os
from typing import Optional, Tuple, Dict, Any
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import torch

from deep_nullspace.utils import tensor_to_numpy
from deep_nullspace.metrics import (
    calculate_psnr,
    calculate_ssim,
    calculate_tv,
    calculate_l2_norm,
    calculate_relative_residual,
)


def plot_downscaling_feasible_set_figure(
    u_gt: torch.Tensor,
    g: torch.Tensor,
    u_mp: torch.Tensor,
    u_tv: torch.Tensor,
    u_other: torch.Tensor,
    physics: Any,
    save_path_png: Optional[str] = None,
    save_path_pdf: Optional[str] = None,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    title_suffix: str = "",
) -> plt.Figure:
    """Generate high-resolution Figure 1.1 replacement illustrating the feasible set."""
    # Convert tensors to numpy arrays
    img_gt = tensor_to_numpy(u_gt)
    img_g = tensor_to_numpy(g)
    img_mp = tensor_to_numpy(u_mp)
    img_tv = tensor_to_numpy(u_tv)
    img_other = tensor_to_numpy(u_other)

    # Compute metrics for each candidate
    res_gt = calculate_relative_residual(physics.A(u_gt), g)
    res_mp = calculate_relative_residual(physics.A(u_mp), g)
    res_tv = calculate_relative_residual(physics.A(u_tv), g)
    res_other = calculate_relative_residual(physics.A(u_other), g)

    tv_gt = calculate_tv(u_gt)
    tv_mp = calculate_tv(u_mp)
    tv_tv = calculate_tv(u_tv)
    tv_other = calculate_tv(u_other)

    l2_gt = calculate_l2_norm(u_gt)
    l2_mp = calculate_l2_norm(u_mp)
    l2_tv = calculate_l2_norm(u_tv)
    l2_other = calculate_l2_norm(u_other)

    psnr_mp = calculate_psnr(u_mp, u_gt)
    psnr_tv = calculate_psnr(u_tv, u_gt)
    psnr_other = calculate_psnr(u_other, u_gt)

    ssim_mp = calculate_ssim(u_mp, u_gt)
    ssim_tv = calculate_ssim(u_tv, u_gt)
    ssim_other = calculate_ssim(u_other, u_gt)

    def style_image_ax(ax, border_color, border_width=1.8):
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(border_color)
            spine.set_linewidth(border_width)

    # Setup figure styling
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10.0,
        "axes.titlesize": 11.5,
    })

    fig = plt.figure(figsize=(15.5, 10.5), facecolor="white")
    gs = GridSpec(
        2, 3,
        height_ratios=[1.0, 1.05],
        hspace=0.35,
        wspace=0.25,
        top=0.91,
        bottom=0.12,
        left=0.05,
        right=0.95,
    )

    # =========================================================================
    # Top Row: Ground Truth, Measurement, and Concept Explanation
    # =========================================================================

    is_gray = (img_gt.ndim == 2)
    imshow_kwargs = {"cmap": "gray", "vmin": 0.0, "vmax": 1.0} if is_gray else {}
    mode_label = "Grayscale" if is_gray else "RGB"

    # 1. Ground Truth
    ax_gt = fig.add_subplot(gs[0, 0])
    ax_gt.imshow(img_gt, **imshow_kwargs)
    H, W = img_gt.shape[:2]
    ax_gt.set_title(r"$\mathbf{True\ Image\ } u^\star$" + f"\n({H}×{W} {mode_label})", fontweight="bold", pad=8)
    style_image_ax(ax_gt, "#212529", border_width=1.5)

    if crop_box is not None:
        ymin, ymax, xmin, xmax = crop_box
        rect = patches.Rectangle(
            (xmin, ymin), xmax - xmin, ymax - ymin,
            linewidth=1.5, edgecolor="red", facecolor="none", linestyle="--"
        )
        ax_gt.add_patch(rect)

    # 2. Measurement g
    ax_g = fig.add_subplot(gs[0, 1])
    h_lr, w_lr = img_g.shape[:2]
    ax_g.imshow(img_g, interpolation="nearest", **imshow_kwargs)
    ax_g.set_title(
        rf"$\mathbf{{Measurement\ }} g = K u^\star$" + f"\n({h_lr}×{w_lr} downscaled {physics.factor}×)",
        fontweight="bold",
        pad=8,
    )
    style_image_ax(ax_g, "#0066cc", border_width=2.0)

    # Draw arrow between ax_gt and ax_g
    ax_gt.annotate(
        "",
        xy=(1.15, 0.5), xycoords=ax_gt.transAxes,
        xytext=(1.02, 0.5), textcoords=ax_gt.transAxes,
        arrowprops=dict(arrowstyle="->", color="#0066cc", lw=2.5, mutation_scale=18),
    )
    ax_gt.text(
        1.085, 0.56, rf"$K$" + f"\n({physics.factor}× downscale)",
        transform=ax_gt.transAxes,
        ha="center", va="bottom",
        fontsize=9.5, fontweight="bold", color="#0066cc",
    )

    # 3. Schematic / Feasible Set Explanation Box
    ax_box = fig.add_subplot(gs[0, 2])
    ax_box.axis("off")
    info_text = (
        r"$\mathbf{The\ Affine\ Feasible\ Set:}$" + "\n\n"
        r"$\mathcal{F}(g) = \{ u \in \mathcal{X} \mid K u = g \} = u_0 + \mathcal{N}(K)$" + "\n\n"
        r"• Forward operator $K$: linear downscaling" + "\n"
        r"• Infinite high-res images reproduce $g$" + "\n"
        r"• A $\mathbf{selection\ operator\ } S$ chooses" + "\n"
        r"  one representative from $\mathcal{F}(g)$:" + "\n\n"
        r"  $S_J(g) = \arg\min_u \{ J(u) \mid K u = g \}$" + "\n\n"
        r"$\mathbf{Illustrated\ Candidates\ Below:}$" + "\n"
        r"  1. $J(u) = \frac{1}{2}\|u\|_2^2 \ \rightarrow \ S_{MP}(g) = K^\dagger g$" + "\n"
        r"  2. $J(u) = \mathrm{TV}(u) \ \rightarrow \ S_{TV}(g)$ (PDHG)" + "\n"
        r"  3. Heuristic projection: $\Pi_{\mathcal{F}(g)}(u_{\mathrm{interp}})$"
    )
    ax_box.text(
        0.04, 0.5, info_text,
        transform=ax_box.transAxes,
        fontsize=10.0,
        verticalalignment="center",
        bbox=dict(boxstyle="round,pad=0.8", facecolor="#f8f9fa", edgecolor="#ced4da", linewidth=1.5),
        linespacing=1.30,
    )

    # =========================================================================
    # Bottom Row: The Three Feasible Candidates
    # =========================================================================

    # 4. Moore-Penrose Inverse K^\dagger g
    ax_mp = fig.add_subplot(gs[1, 0])
    ax_mp.imshow(img_mp, **imshow_kwargs)
    mp_title = (
        r"$\mathbf{Moore\text{--}Penrose\ } K^\dagger g$" + "\n"
        rf"$\min \frac{{1}}{{2}}\|u\|_2^2 \quad \text{{s.t. }} K u = g$"
    )
    ax_mp.set_title(mp_title, fontweight="bold", pad=8)
    style_image_ax(ax_mp, "#dc3545", border_width=1.8)

    stats_mp = (
        f"$\\|u\\|_2$: {l2_mp:.1f} (Minimal)   |   $\\mathrm{{TV}}(u)$: {tv_mp:,.0f} (Spikes)\n"
        f"$\\|K u - g\\| / \\|g\\|$: {res_mp:.2e}   |   PSNR: {psnr_mp:.2f} dB   |   SSIM: {ssim_mp:.3f}"
    )
    ax_mp.text(
        0.5, -0.06, stats_mp,
        transform=ax_mp.transAxes,
        fontsize=9.0,
        ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#ffeef0", edgecolor="#dc3545", linewidth=1.0),
        linespacing=1.25,
    )

    # 5. Total Variation Selection S_{TV}(g)
    ax_tv = fig.add_subplot(gs[1, 1])
    ax_tv.imshow(img_tv, **imshow_kwargs)
    tv_title = (
        r"$\mathbf{TV\ Selection\ } S_{\mathrm{TV}}(g)$" + "\n"
        r"$\min \mathrm{TV}(u) \quad \text{s.t. } K u = g$"
    )
    ax_tv.set_title(tv_title, fontweight="bold", pad=8, color="#155724")
    style_image_ax(ax_tv, "#28a745", border_width=2.2)

    stats_tv = (
        f"$\\|u\\|_2$: {l2_tv:.1f}   |   $\\mathrm{{TV}}(u)$: {tv_tv:,.0f} (Minimal)\n"
        f"$\\|K u - g\\| / \\|g\\|$: {res_tv:.2e}   |   PSNR: {psnr_tv:.2f} dB   |   SSIM: {ssim_tv:.3f}"
    )
    ax_tv.text(
        0.5, -0.06, stats_tv,
        transform=ax_tv.transAxes,
        fontsize=9.0,
        ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#e8f5e9", edgecolor="#28a745", linewidth=1.2),
        linespacing=1.25,
    )

    # 6. Another Feasible Completion (Projected Bicubic)
    ax_other = fig.add_subplot(gs[1, 2])
    ax_other.imshow(img_other, **imshow_kwargs)
    other_title = (
        r"$\mathbf{Projected\ Bicubic\ } u_{\mathrm{other}}$" + "\n"
        r"$\Pi_{\mathcal{F}(g)}(u_{\mathrm{bicubic}}) \in \mathcal{F}(g)$"
    )
    ax_other.set_title(other_title, fontweight="bold", pad=8)
    style_image_ax(ax_other, "#17a2b8", border_width=1.8)

    stats_other = (
        f"$\\|u\\|_2$: {l2_other:.1f}   |   $\\mathrm{{TV}}(u)$: {tv_other:,.0f}\n"
        f"$\\|K u - g\\| / \\|g\\|$: {res_other:.2e}   |   PSNR: {psnr_other:.2f} dB   |   SSIM: {ssim_other:.3f}"
    )
    ax_other.text(
        0.5, -0.06, stats_other,
        transform=ax_other.transAxes,
        fontsize=9.0,
        ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#e0f7fa", edgecolor="#17a2b8", linewidth=1.0),
        linespacing=1.25,
    )

    # =========================================================================
    # Global Super-Title and Footer Annotation
    # =========================================================================
    fig.suptitle(
        r"$\mathbf{Figure\ 1.1\ Alternative:\ Selection\ Among\ Feasible\ Images\ for\ Image\ Downscaling}$" + title_suffix,
        fontsize=13.5,
        y=0.98,
        fontweight="bold",
    )

    footer_text = (
        r"$\mathbf{All\ candidates\ agree\ on\ the\ observed\ measurements:}\quad "
        r"K u^\star = K K^\dagger g = K S_{\mathrm{TV}}(g) = K u_{\mathrm{other}} = g.$"
        "\n"
        r"The data determine the affine subspace $\mathcal{F}(g) = u_0 + \mathcal{N}(K)$, "
        r"while the prior functional $J(u)$ selects the specific reconstruction."
    )
    fig.text(
        0.5, 0.02, footer_text,
        ha="center", va="bottom",
        fontsize=11.0,
        style="italic",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f1f3f5", edgecolor="#adb5bd", linewidth=1.2),
    )

    if save_path_png:
        os.makedirs(os.path.dirname(os.path.abspath(save_path_png)), exist_ok=True)
        fig.savefig(save_path_png, dpi=300)
        print(f"Saved PNG figure: {save_path_png}")

    if save_path_pdf:
        os.makedirs(os.path.dirname(os.path.abspath(save_path_pdf)), exist_ok=True)
        fig.savefig(save_path_pdf)
        print(f"Saved vector PDF figure: {save_path_pdf}")

    return fig
