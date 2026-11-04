"""Export publication figures for Generalised Deep Null Space Networks."""

import os
os.environ.setdefault(
    "MPLCONFIGDIR",
    "/Users/martinbenning/Documents/Repositories/Research/deep_nullspace/.matplotlib_cache",
)
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import torch
import torch.nn.functional as F

from deep_nullspace.physics import DownscalingPhysics
from deep_nullspace.selection import MoorePenroseSelector, TotalVariationSelector
from deep_nullspace.utils import load_and_preprocess_image, tensor_to_numpy, get_device
from deep_nullspace.metrics import calculate_psnr, calculate_ssim, calculate_tv, calculate_l2_norm, calculate_relative_residual

def main():
    device = get_device()
    print(f"Device: {device}")

    img_path = "/Users/martinbenning/Documents/Repositories/Research/deep_nullspace/data/bsds_106047.jpg"
    u_gt = load_and_preprocess_image(img_path, size=None, device=device, grayscale=True)
    B, C, H, W = u_gt.shape
    factor = 4

    physics = DownscalingPhysics(img_size=(C, H, W), factor=factor, filter=None, device=device)
    g = physics.A(u_gt)

    print(f"Ground truth: {u_gt.shape}, Observation: {g.shape}")

    # Compute feasible candidates
    mp_selector = MoorePenroseSelector(physics)
    u_mp = mp_selector(g)

    tv_selector = TotalVariationSelector(physics, max_iters=500, tol_primal=1e-5, tol_dual=1e-5, verbose=False)
    u_tv = tv_selector(g)

    # Exact null-space components in N(K):
    # 1) Moore-Penrose residual: r_MP^\dagger = u^\dagger - K^\dagger f
    #    Note: Since K^\dagger f = u^\dagger on the coarse grid and 0 elsewhere,
    #    r_MP^\dagger lies in [0, 1] (0 on coarse grid, u^\dagger off grid).
    r_mp = u_gt - u_mp
    img_res_mp = tensor_to_numpy(r_mp, clamp=True)

    # 2) TV residual: r_TV^\dagger = u^\dagger - S_TV(f)
    #    Zero-mean high-frequency texture in [-1, 1], visualised with mid-grey (0.5) offset.
    r_tv = u_gt - u_tv
    r_tv_np = tensor_to_numpy(r_tv, clamp=False)
    img_res_tv = np.clip(0.5 + r_tv_np, 0.0, 1.0)

    # Pixelated observation via nearest-neighbour scaling to original dimensions
    g_pixelated = F.interpolate(g, size=(H, W), mode="nearest")

    # Metrics
    g_norm = torch.norm(g).item() + 1e-12
    res_mp = calculate_relative_residual(physics.A(u_mp), g)
    res_tv = calculate_relative_residual(physics.A(u_tv), g)
    res_r_mp = torch.norm(physics.A(r_mp)).item() / g_norm
    res_r_tv = torch.norm(physics.A(r_tv)).item() / g_norm

    l2_gt, tv_gt = calculate_l2_norm(u_gt), calculate_tv(u_gt)
    l2_mp, tv_mp = calculate_l2_norm(u_mp), calculate_tv(u_mp)
    l2_tv, tv_tv = calculate_l2_norm(u_tv), calculate_tv(u_tv)
    l2_r_mp, tv_r_mp = calculate_l2_norm(r_mp), calculate_tv(r_mp)
    l2_r_tv, tv_r_tv = calculate_l2_norm(r_tv), calculate_tv(r_tv)

    psnr_mp, ssim_mp = calculate_psnr(u_mp, u_gt), calculate_ssim(u_mp, u_gt)
    psnr_tv, ssim_tv = calculate_psnr(u_tv, u_gt), calculate_ssim(u_tv, u_gt)

    print(f"Ground Truth:  L2={l2_gt:.1f}, TV={tv_gt:,.0f}")
    print(f"Moore-Penrose: L2={l2_mp:.1f}, TV={tv_mp:,.0f}, PSNR={psnr_mp:.2f}dB, SSIM={ssim_mp:.4f}, Res={res_mp:.2e}")
    print(f"TV Selection:  L2={l2_tv:.1f}, TV={tv_tv:,.0f}, PSNR={psnr_tv:.2f}dB, SSIM={ssim_tv:.4f}, Res={res_tv:.2e}")
    print(f"Null-Space MP: L2={l2_r_mp:.1f}, TV={tv_r_mp:,.0f}, Res={res_r_mp:.2e}")
    print(f"Null-Space TV: L2={l2_r_tv:.1f}, TV={tv_r_tv:,.0f}, Res={res_r_tv:.2e}")

    img_gt = tensor_to_numpy(u_gt)
    img_g_pix = tensor_to_numpy(g_pixelated)
    img_mp = tensor_to_numpy(u_mp)
    img_tv = tensor_to_numpy(u_tv)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 12.0,
        "axes.titlesize": 14.5,
        "mathtext.fontset": "cm",
    })

    def style_ax(ax, color="#222222", width=1.2):
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_edgecolor(color)
            s.set_linewidth(width)

    target_dirs = [
        "/Users/martinbenning/Documents/Repositories/Research/deep_nullspace/figures",
        "/Users/martinbenning/Documents/Repositories/Papers/Generalised-deep-null-space-networks/figures",
    ]
    for d in target_dirs:
        os.makedirs(d, exist_ok=True)

    # -------------------------------------------------------------
    # Figure 1: Forward downscaling problem (clean 2-panel, grayscale)
    # -------------------------------------------------------------
    fig1 = plt.figure(figsize=(11.2, 4.2), facecolor="white")
    gs1 = GridSpec(1, 2, wspace=0.48, left=0.04, right=0.96, top=0.88, bottom=0.06)

    ax1 = fig1.add_subplot(gs1[0, 0])
    ax1.imshow(img_gt, cmap="gray", vmin=0.0, vmax=1.0)
    ax1.set_title(r"True image $u^\dagger$ ($321 \times 481$)", pad=8)
    style_ax(ax1)

    ax2 = fig1.add_subplot(gs1[0, 1])
    ax2.imshow(img_g_pix, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax2.set_title(r"Measurement $f = K u^\dagger$ ($81 \times 121$, $4\times$ downsampled)", pad=8)
    style_ax(ax2)

    # Compute exact geometry after layout
    fig1.canvas.draw()
    p1 = ax1.get_position()
    p2 = ax2.get_position()
    x_center = (p1.x1 + p2.x0) / 2
    y_center = (p1.y0 + p1.y1) / 2

    # Centered arrow connecting the two panels (strictly black & white per proceedings style)
    import matplotlib.patches as patches
    arrow = patches.FancyArrowPatch(
        (x_center - 0.040, y_center),
        (x_center + 0.040, y_center),
        transform=fig1.transFigure,
        arrowstyle="->",
        color="#111111",
        lw=2.4,
        mutation_scale=16,
    )
    fig1.patches.append(arrow)

    # Centered operator label above arrow with generous clearance
    fig1.text(
        x_center, y_center + 0.040,
        r"$K$" + "\n" + r"($4\times$ downsampling)",
        transform=fig1.transFigure,
        ha="center", va="bottom",
        fontsize=12.0, color="#111111",
    )

    for d in target_dirs:
        fig1.savefig(os.path.join(d, "fig1_downscaling_forward.pdf"), bbox_inches="tight")
        fig1.savefig(os.path.join(d, "fig1_downscaling_forward.png"), dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # -------------------------------------------------------------
    # Figure 2: Feasible reconstructions and null-space components (2x2 grid, grayscale)
    # -------------------------------------------------------------
    fig2 = plt.figure(figsize=(11.2, 7.6), facecolor="white")
    gs2 = GridSpec(2, 2, wspace=0.14, hspace=0.22, left=0.04, right=0.96, top=0.92, bottom=0.04)

    ax_mp = fig2.add_subplot(gs2[0, 0])
    ax_mp.imshow(img_mp, cmap="gray", vmin=0.0, vmax=1.0)
    ax_mp.set_title(r"Moore–Penrose selection $S_{\mathrm{MP}}(f) = K^\dagger f$", pad=8)
    style_ax(ax_mp)

    ax_tv = fig2.add_subplot(gs2[0, 1])
    ax_tv.imshow(img_tv, cmap="gray", vmin=0.0, vmax=1.0)
    ax_tv.set_title(r"TV selection $S_{\mathrm{TV}}(f)$", pad=8)
    style_ax(ax_tv)

    ax_res_mp = fig2.add_subplot(gs2[1, 0])
    ax_res_mp.imshow(img_res_mp, cmap="gray", vmin=0.0, vmax=1.0)
    ax_res_mp.set_title(r"MP null-space residual $r_{\mathrm{MP}}^\dagger = u^\dagger - K^\dagger f$", pad=8)
    style_ax(ax_res_mp)

    ax_res_tv = fig2.add_subplot(gs2[1, 1])
    ax_res_tv.imshow(img_res_tv, cmap="gray", vmin=0.0, vmax=1.0)
    ax_res_tv.set_title(r"TV null-space residual $r_{\mathrm{TV}}^\dagger = u^\dagger - S_{\mathrm{TV}}(f)$", pad=8)
    style_ax(ax_res_tv)

    for d in target_dirs:
        fig2.savefig(os.path.join(d, "fig2_feasible_candidates.pdf"), bbox_inches="tight")
        fig2.savefig(os.path.join(d, "fig2_feasible_candidates.png"), dpi=300, bbox_inches="tight")
    plt.close(fig2)

    print("Successfully exported clean grayscale publication figures!")


if __name__ == "__main__":
    main()
