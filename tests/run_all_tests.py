"""Simple test runner using python's built-in unittest."""

import unittest
import sys
import os

# Ensure src and project root are in sys.path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(root_dir, "src"))
sys.path.insert(0, root_dir)

from tests.test_operators import (
    test_tv_gradient_and_adjoint_shapes,
    test_tv_adjointness,
    test_tv_prox_dual,
    test_tv_norm_nonnegativity,
)
from tests.test_physics import (
    test_downscaling_shapes_and_adjoint,
    test_downscaling_dagger_exact_consistency,
    test_downscaling_projection,
)
from tests.test_selection import (
    test_selection_operators_feasibility_and_optimality,
    test_tgv_operator_and_selector,
    test_inpainting_physics_and_range_penalty,
    test_single_pixel_hadamard_and_selectors,
)
from tests.test_gdnsn import (
    test_unet_shape_and_zero_init,
    test_gdnsn_with_moore_penrose_is_classical_dnsn,
    test_gdnsn_tv_data_consistency,
    test_gdnsn_direct_residual_baseline_and_target,
    test_gdnsn_gradients_reach_network,
)
from tests.test_data import (
    test_afhq_cat_ordered_split,
    test_download_afhq_cat_export_and_resume,
    test_centre_crops_shape_and_range,
    test_find_bsds500_split_layout,
    test_selection_pairs_cache_roundtrip,
    test_selector_factory_and_metadata,
)
from tests.test_training import (
    test_residual_loss_matches_definition,
    test_huber_residual_loss,
    test_ssim_reconstruction_loss,
    test_new_losses_training_and_checkpointing,
    test_training_reduces_residual_loss,
    test_evaluate_metrics_and_consistency,
    test_fit_writes_restorable_checkpoints,
)
from tests.test_wavelet import (
    test_wavelet_defaults_and_cache_metadata,
    test_wavelet_frame_adjoint_and_parseval,
    test_wavelet_prox_dual,
    test_wavelet_selection_feasibility_and_optimality,
)
from tests.test_mri import (
    test_mri_algebra_and_selectors,
    test_mri_cache_roundtrip,
    test_morozov_discrepancy_and_joint_training,
)
from tests.test_reproducibility import (
    test_spi_gaussian_projection_and_consistency,
    test_mri_radial_shift_data_consistency,
    test_l1_ssim_loss_1ch_and_2ch,
    test_headless_plotting_signatures_and_lazy_tensorboard,
    test_repository_hygiene,
)


class TestDeepNullspace(unittest.TestCase):
    def test_mri_physics_and_training(self):
        test_mri_algebra_and_selectors()

    def test_mri_caches(self):
        test_mri_cache_roundtrip()

    def test_mri_morozov_noisy(self):
        test_morozov_discrepancy_and_joint_training()

    def test_data_afhq_split(self):
        test_afhq_cat_ordered_split()

    def test_data_afhq_download(self):
        test_download_afhq_cat_export_and_resume()

    def test_operators_shapes(self):
        test_tv_gradient_and_adjoint_shapes()

    def test_operators_adjoint(self):
        test_tv_adjointness()

    def test_operators_prox(self):
        test_tv_prox_dual()

    def test_operators_tv_norm(self):
        test_tv_norm_nonnegativity()

    def test_physics_shapes_adjoint(self):
        test_downscaling_shapes_and_adjoint()

    def test_physics_dagger(self):
        test_downscaling_dagger_exact_consistency()

    def test_physics_projection(self):
        test_downscaling_projection()

    def test_selection_feasibility_optimality(self):
        test_selection_operators_feasibility_and_optimality()

    def test_selection_tgv(self):
        test_tgv_operator_and_selector()

    def test_inpainting_and_range_penalty(self):
        test_inpainting_physics_and_range_penalty()

    def test_single_pixel_hadamard(self):
        test_single_pixel_hadamard_and_selectors()

    def test_unet_shape_zero_init(self):
        test_unet_shape_and_zero_init()

    def test_gdnsn_classical_dnsn(self):
        test_gdnsn_with_moore_penrose_is_classical_dnsn()

    def test_gdnsn_data_consistency(self):
        test_gdnsn_tv_data_consistency()

    def test_gdnsn_baseline_and_target(self):
        test_gdnsn_direct_residual_baseline_and_target()

    def test_gdnsn_gradients(self):
        test_gdnsn_gradients_reach_network()

    def test_data_centre_crops(self):
        test_centre_crops_shape_and_range()

    def test_data_bsds500_layout(self):
        test_find_bsds500_split_layout()

    def test_data_cache_roundtrip(self):
        test_selection_pairs_cache_roundtrip()

    def test_data_selector_factory(self):
        test_selector_factory_and_metadata()

    def test_training_loss_definition(self):
        test_residual_loss_matches_definition()

    def test_training_huber(self):
        test_huber_residual_loss()

    def test_training_ssim(self):
        test_ssim_reconstruction_loss()

    def test_training_new_losses_checkpoints(self):
        test_new_losses_training_and_checkpointing()

    def test_training_reduces_loss(self):
        test_training_reduces_residual_loss()

    def test_training_evaluate(self):
        test_evaluate_metrics_and_consistency()

    def test_training_checkpoints(self):
        test_fit_writes_restorable_checkpoints()

    def test_wavelet_frame(self):
        test_wavelet_frame_adjoint_and_parseval()

    def test_wavelet_defaults(self):
        test_wavelet_defaults_and_cache_metadata()

    def test_wavelet_prox(self):
        test_wavelet_prox_dual()

    def test_wavelet_selection(self):
        test_wavelet_selection_feasibility_and_optimality()

    def test_repro_spi_gaussian_projection(self):
        test_spi_gaussian_projection_and_consistency()

    def test_repro_mri_radial_shift(self):
        test_mri_radial_shift_data_consistency()

    def test_repro_l1_ssim_1ch_2ch(self):
        test_l1_ssim_loss_1ch_and_2ch()

    def test_repro_headless_and_lazy_tb(self):
        test_headless_plotting_signatures_and_lazy_tensorboard()

    def test_repro_repository_hygiene(self):
        test_repository_hygiene()


if __name__ == "__main__":
    suite = unittest.TestLoader().loadTestsFromTestCase(TestDeepNullspace)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
