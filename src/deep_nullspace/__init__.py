"""deep_nullspace: Generalised Deep Null Space Networks with Variational Selection Operators."""

from deep_nullspace.operators import TGVOperator, TVOperator, WaveletOperator
from deep_nullspace.physics import DownscalingPhysics, InpaintingPhysics, MRIPhysics, SinglePixelPhysics
from deep_nullspace.solvers import (
    solve_tgv_selection_projected,
    solve_tv_selection,
    solve_tv_selection_projected,
    solve_tv_selection_saddle,
)
from deep_nullspace.selection import (
    SelectionOperator,
    MoorePenroseSelector,
    TotalVariationSelector,
    TGVSelector,
    WaveletSelector,
    ProjectedInterpolationSelector,
)
from deep_nullspace.networks import UNet
from deep_nullspace.gdnsn import GeneralisedDNSN
from deep_nullspace.metrics import (
    calculate_psnr,
    calculate_ssim,
    calculate_nmse,
    calculate_relative_residual,
    calculate_tv,
    calculate_l2_norm,
)
from deep_nullspace.utils import (
    get_device,
    load_and_preprocess_image,
    tensor_to_numpy,
)
from deep_nullspace.visualization import plot_downscaling_feasible_set_figure

__all__ = [
    "TVOperator",
    "WaveletOperator",
    "DownscalingPhysics",
    "MRIPhysics",
    "solve_tv_selection",
    "solve_tv_selection_projected",
    "solve_tv_selection_saddle",
    "SelectionOperator",
    "MoorePenroseSelector",
    "TotalVariationSelector",
    "WaveletSelector",
    "ProjectedInterpolationSelector",
    "UNet",
    "GeneralisedDNSN",
    "calculate_psnr",
    "calculate_ssim",
    "calculate_nmse",
    "calculate_relative_residual",
    "calculate_tv",
    "calculate_l2_norm",
    "get_device",
    "load_and_preprocess_image",
    "tensor_to_numpy",
    "plot_downscaling_feasible_set_figure",
]

__version__ = "0.1.0"
