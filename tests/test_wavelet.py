"""Unit tests for the undecimated Haar frame and the wavelet selection operator."""

import torch
from deep_nullspace.physics import DownscalingPhysics
from deep_nullspace.operators import WaveletOperator
from deep_nullspace.selection import MoorePenroseSelector, TotalVariationSelector, WaveletSelector
from deep_nullspace.metrics import calculate_relative_residual


def test_wavelet_frame_adjoint_and_parseval():
    torch.manual_seed(0)
    u = torch.randn(2, 3, 32, 24, dtype=torch.float64)
    for wavelet in ("haar", "db2", "sym4", "db8"):
        op = WaveletOperator(levels=3, wavelet=wavelet)
        w = op.gradient(u)
        assert w.shape == (2, 3, 10, 32, 24), f"{wavelet}: unexpected shape {tuple(w.shape)}"

        z = torch.randn_like(w)
        lhs = torch.sum(w * z).item()
        rhs = torch.sum(u * op.adjoint(z)).item()
        assert abs(lhs - rhs) / max(abs(lhs), abs(rhs)) < 1e-12, \
            f"{wavelet}: <Wu, z> != <u, W*z>: {lhs} vs {rhs}"

        # Parseval frame: W^* W = I and ||W u|| = ||u||.
        assert torch.allclose(op.adjoint(w), u, atol=1e-12), f"{wavelet}: W^* W is not the identity"
        assert abs(w.norm().item() - u.norm().item()) < 1e-10, f"{wavelet}: not norm preserving"

        unbatched = op.gradient(u[0])
        assert torch.allclose(unbatched, w[0]) and torch.allclose(op.adjoint(unbatched), u[0])


def test_wavelet_prox_dual():
    op = WaveletOperator(levels=2)
    z = 3.0 * torch.randn(1, 1, 7, 8, 8)
    p = op.prox_dual(z, alpha=0.5)
    assert p[:, :, :-1].abs().max() <= 0.5, "Detail duals must lie in the l-inf ball"
    assert torch.count_nonzero(p[:, :, -1]) == 0, "Unpenalised approximation must have zero dual"
    assert op.norm_bound() == 1.0


def test_wavelet_defaults_and_cache_metadata():
    from deep_nullspace.data import compute_selection_pairs, selector_from_metadata
    from deep_nullspace.selection import build_selector, selector_tag

    physics = DownscalingPhysics(img_size=(1, 32, 32), factor=2, filter=None)
    selectors = (WaveletSelector(physics), build_selector(physics, "wavelet"))
    for selector in selectors:
        assert isinstance(selector.tv_op, WaveletOperator)
        assert selector.tv_op.wavelet == "db8" and selector.tv_op.levels == 3
    assert WaveletOperator().wavelet == "db8"
    assert selector_tag("wavelet") == "_db8L3"
    metadata = {"selector": "wavelet", "wavelet": "db8", "wavelet_levels": 3}
    selector = selector_from_metadata(physics, metadata, max_iters=100)
    pairs = compute_selection_pairs(torch.rand(2, 1, 32, 32), physics, selector, verbose=False)
    assert pairs["rel_residual"].max() < 1e-6
    assert torch.equal(selector(pairs["f"]), pairs["selection"])
    legacy = selector_from_metadata(physics, {"selector": "wavelet"})
    assert legacy.tv_op.wavelet == "db2" and legacy.tv_op.levels == 1


def test_wavelet_selection_feasibility_and_optimality():
    img_size = (3, 32, 32)
    physics = DownscalingPhysics(img_size=img_size, factor=4, filter=None)
    torch.manual_seed(42)
    g = physics.A(torch.rand(1, *img_size))

    wav_selector = WaveletSelector(physics, levels=3, wavelet="db2", max_iters=2000,
                                   method="projected")
    u_wav = wav_selector(g)
    u_mp = MoorePenroseSelector(physics)(g)
    u_tv = TotalVariationSelector(physics, max_iters=2000, method="projected")(g)

    res = calculate_relative_residual(physics.A(u_wav), g)
    assert res < 1e-6, f"Wavelet selector not feasible: {res}"

    w_op = wav_selector.tv_op
    l1_wav, l1_mp, l1_tv = (w_op.tv_norm(u) for u in (u_wav, u_mp, u_tv))
    assert l1_wav < 0.6 * l1_mp, f"Wavelet selection ({l1_wav}) not well below MP ({l1_mp})"
    assert l1_wav <= l1_tv * 1.001, f"Wavelet selection ({l1_wav}) above TV selection ({l1_tv})"
