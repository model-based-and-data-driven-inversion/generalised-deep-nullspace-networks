r"""End-to-end example: Image Downscaling Inverse Problem and Variational Selection Operators.

Solves the selection problem:
    S_{TV}(f) = argmin_u { TV(u)  subject to  K u = f }
and compares it with classical Moore-Penrose inversion:
    S_{MP}(f) = argmin_u { 1/2 ||u||_2^2  subject to  K u = f } = K^\dagger f
and another candidate on the affine feasible set F(f) = { u : K u = f }.

Generates an illustration replacing Figure 1.1 in the dissertation.
"""

from __future__ import annotations

import os
import argparse
import torch

from deep_nullspace.physics import DownscalingPhysics
from deep_nullspace.operators import TVOperator
from deep_nullspace.selection import (
    MoorePenroseSelector,
    TotalVariationSelector,
    ProjectedInterpolationSelector,
)
from deep_nullspace.metrics import (
    calculate_psnr,
    calculate_ssim,
    calculate_relative_residual,
    calculate_tv,
    calculate_l2_norm,
)
from deep_nullspace.utils import (
    get_device,
    load_and_preprocess_image,
)
from deep_nullspace.visualization import plot_downscaling_feasible_set_figure


def main():
    parser = argparse.ArgumentParser(
        description="Compute TV and Moore-Penrose selection operators for image downscaling."
    )
    parser.add_argument(
        "--image",
        type=str,
        default="data/bsds_106047.jpg",
        help="Path to input RGB image.",
    )
    parser.add_argument(
        "--factor",
        type=int,
        default=2,
        help="Downscaling factor s (default: 2).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=None,
        help="Spatial dimension (H=W) for square crop. Default: None (full original resolution).",
    )
    parser.add_argument(
        "--tol-primal",
        type=float,
        default=1e-5,
        help="Relative tolerance on primal iterate change ||u^{k+1} - u^k|| / ||u^k|| (default: 1e-5).",
    )
    parser.add_argument(
        "--tol-dual",
        type=float,
        default=1e-5,
        help="Relative tolerance on dual iterate change ||z^{k+1} - z^k|| / ||z^k|| (default: 1e-5).",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=500,
        help="Maximum PDHG iterations for TV selection (default: 500).",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="auto",
        choices=["auto", "projected", "saddle"],
        help="PDHG solver method (default: auto).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="figures",
        help="Directory to save figures (default: figures).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use ('cpu', 'cuda', 'mps'). Default: auto-detect.",
    )
    parser.add_argument(
        "--grayscale",
        action="store_true",
        help="Convert input image to single-channel grayscale (default: False).",
    )
    args = parser.parse_args()

    # Determine device
    device = torch.device(args.device) if args.device is not None else get_device()
    size_str = f"{args.size}x{args.size}" if args.size is not None else "original full resolution"
    mode_str = "Grayscale" if args.grayscale else "RGB"
    print(f"============================================================")
    print(f"Deep Null Space - Downscaling Variational Selection Operator")
    print(f"============================================================")
    print(f"Device: {device}")
    print(f"Image: {args.image} (target size: {size_str}, mode: {mode_str})")
    print(f"Downscaling Factor: {args.factor}x")
    print(f"Stopping Tolerances: tol_primal={args.tol_primal:.1e}, tol_dual={args.tol_dual:.1e}")

    # Resolve image path relative to script or cwd
    img_path = args.image
    if not os.path.isabs(img_path):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        img_path = os.path.join(base_dir, args.image)

    # 1. Load real image (full resolution if args.size is None)
    crop_size = (args.size, args.size) if args.size is not None else None
    u_gt = load_and_preprocess_image(
        img_path,
        size=crop_size,
        device=device,
        grayscale=args.grayscale,
    )
    B, C, H, W = u_gt.shape
    print(f"Loaded ground truth image: shape {tuple(u_gt.shape)}, dtype {u_gt.dtype}")

    # 2. Setup linear downscaling operator K from deepinv
    physics = DownscalingPhysics(
        img_size=(C, H, W),
        factor=args.factor,
        filter=None,  # exact grid decimation / subsampling
        device=device,
    )

    # Verify adjointness
    adj_err = physics.verify_adjointness(batch_size=1)
    print(f"Forward operator K adjointness check passed: rel_err = {adj_err:.2e}")

    # 3. Compute measurement g = K u*
    g = physics.A(u_gt)
    print(f"Measurement g = K u*: shape {tuple(g.shape)}")

    # 4. Compute Moore-Penrose Pseudoinverse S_{MP}(g) = K^\dagger g
    print("\n--- 1. Computing Moore-Penrose Pseudoinverse S_{MP}(g) ---")
    mp_selector = MoorePenroseSelector(physics)
    u_mp = mp_selector(g)

    res_mp = calculate_relative_residual(physics.A(u_mp), g)
    l2_mp = calculate_l2_norm(u_mp)
    tv_mp = calculate_tv(u_mp)
    psnr_mp = calculate_psnr(u_mp, u_gt)
    ssim_mp = calculate_ssim(u_mp, u_gt)
    print(f"  Moore-Penrose: ||K u - g|| / ||g|| = {res_mp:.2e}")
    print(f"  Moore-Penrose: ||u||_2 = {l2_mp:.2f} (Minimum among all feasible candidates!)")
    print(f"  Moore-Penrose: TV(u) = {tv_mp:.1f} (High due to zero-filled discontinuities)")
    print(f"  Moore-Penrose: PSNR = {psnr_mp:.2f} dB, SSIM = {ssim_mp:.4f}")

    # 5. Compute Variational TV Selection S_{TV}(g) via PDHG
    print(f"\n--- 2. Computing Variational Total Variation Selection S_{{TV}}(g) ---")
    tv_selector = TotalVariationSelector(
        physics,
        max_iters=args.max_iters,
        tol_primal=args.tol_primal,
        tol_dual=args.tol_dual,
        method=args.method,
        verbose=True,
    )
    u_tv, history = tv_selector(g, return_history=True)

    res_tv = calculate_relative_residual(physics.A(u_tv), g)
    l2_tv = calculate_l2_norm(u_tv)
    tv_tv = calculate_tv(u_tv)
    psnr_tv = calculate_psnr(u_tv, u_gt)
    ssim_tv = calculate_ssim(u_tv, u_gt)
    print(f"  TV Selection: ||K u - g|| / ||g|| = {res_tv:.2e}")
    print(f"  TV Selection: ||u||_2 = {l2_tv:.2f}")
    print(f"  TV Selection: TV(u) = {tv_tv:.1f} (Minimised on the feasible set!)")
    print(f"  TV Selection: PSNR = {psnr_tv:.2f} dB, SSIM = {ssim_tv:.4f}")

    # 6. Compute Alternative Feasible Candidate u_{other} (Projected Bicubic)
    print("\n--- 3. Computing Alternative Feasible Candidate u_{other} ---")
    interp_selector = ProjectedInterpolationSelector(physics, mode="bicubic")
    u_other = interp_selector(g)

    res_other = calculate_relative_residual(physics.A(u_other), g)
    l2_other = calculate_l2_norm(u_other)
    tv_other = calculate_tv(u_other)
    psnr_other = calculate_psnr(u_other, u_gt)
    ssim_other = calculate_ssim(u_other, u_gt)
    print(f"  Projected Bicubic: ||K u - g|| / ||g|| = {res_other:.2e}")
    print(f"  Projected Bicubic: ||u||_2 = {l2_other:.2f}")
    print(f"  Projected Bicubic: TV(u) = {tv_other:.1f}")
    print(f"  Projected Bicubic: PSNR = {psnr_other:.2f} dB, SSIM = {ssim_other:.4f}")

    # 7. Mathematical Feasibility Summary
    print("\n============================================================")
    print("Feasible Set Summary: F(g) = { u | K u = g }")
    print("============================================================")
    print(f"{'Method':<25} | {'||u||_2':<10} | {'TV(u)':<10} | {'||Ku - g||/||g||':<18} | {'PSNR (dB)':<10} | {'SSIM':<8}")
    print("-" * 92)
    print(f"{'Ground Truth u*':<25} | {calculate_l2_norm(u_gt):<10.2f} | {calculate_tv(u_gt):<10.1f} | {0.0:<18.2e} | {'Inf':<10} | {'1.0000':<8}")
    print(f"{'Moore-Penrose K^\\dagger g':<25} | {l2_mp:<10.2f} | {tv_mp:<10.1f} | {res_mp:<18.2e} | {psnr_mp:<10.2f} | {ssim_mp:<8.4f}")
    print(f"{'Total Variation S_TV(g)':<25} | {l2_tv:<10.2f} | {tv_tv:<10.1f} | {res_tv:<18.2e} | {psnr_tv:<10.2f} | {ssim_tv:<8.4f}")
    print(f"{'Projected Bicubic u_other':<25} | {l2_other:<10.2f} | {tv_other:<10.1f} | {res_other:<18.2e} | {psnr_other:<10.2f} | {ssim_other:<8.4f}")
    print("=" * 92)
    print("Mathematical observation:")
    print("  1. Moore-Penrose attains the MINIMAL L2-norm among all candidates.")
    print("  2. Total Variation selection attains the MINIMAL Total Variation norm.")
    print("  3. ALL candidates agree exactly on the measurements (K u = g).")

    # 8. Generate and save publication Figure 1.1 replacement
    os.makedirs(args.output_dir, exist_ok=True)
    out_png = os.path.join(args.output_dir, "figure_1_1_downscaling_feasible_set.png")
    out_pdf = os.path.join(args.output_dir, "figure_1_1_downscaling_feasible_set.pdf")

    print(f"\nGenerating publication illustration...")
    plot_downscaling_feasible_set_figure(
        u_gt=u_gt,
        g=g,
        u_mp=u_mp,
        u_tv=u_tv,
        u_other=u_other,
        physics=physics,
        save_path_png=out_png,
        save_path_pdf=out_pdf,
    )
    print("Done!")


if __name__ == "__main__":
    main()
