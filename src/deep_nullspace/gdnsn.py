r"""Generalised Deep Null Space Network (G-DNSN).

For data f and a selection operator S (with K S(f) = f in the noiseless case,
or Morozov regulariser R_delta in the noisy case), the estimator is

    Lambda_theta(f) = S(f) + (I - K^\dagger K) T_theta(f),

which satisfies K Lambda_theta(f) = K S(f) = f for every network T_theta:
the orthogonal projection (I - K^\dagger K) T_theta(f) extracts the exact
null-space component of the hallucination without non-linear error
amplification or a second variational solve. With S = K^\dagger this reduces
to the classical DNSN  K^\dagger f + (I - K^\dagger K) T_theta(f).

The hallucination network acts on the selected image,
T_theta(f) := U_theta(S(f)), so a U-Net sees an image at the target resolution.
It is trained on the residual target u - S(K u) (residual learning strategy).
"""

from __future__ import annotations

from typing import Optional, Union
import torch
import torch.nn as nn

from deep_nullspace.physics import DownscalingPhysics, InpaintingPhysics, MRIPhysics, SinglePixelPhysics
from deep_nullspace.selection import SelectionOperator


class GeneralisedDNSN(nn.Module):
    """Generalised DNSN with an arbitrary (fixed, non-learned) selection operator,
    exact orthogonal pseudoinverse null-space projection (I - K^dagger K),
    and T_theta(f) = U_theta(S(f)).

    Attributes:
        physics: Forward operator K.
        selector: Selection operator S (e.g. TotalVariationSelector, TGVSelector).
            Evaluated without gradient tracking.
        network: Hallucination network U_theta acting on S(f).
        subtract_selection: If False, return S(f) + T_theta(f) without the
            null-space projection, i.e. the matched direct-residual baseline
            that is not data consistent.
    """

    def __init__(
        self,
        physics: Union[DownscalingPhysics, InpaintingPhysics, MRIPhysics, SinglePixelPhysics],
        selector: SelectionOperator,
        network: nn.Module,
        subtract_selection: bool = True,
    ) -> None:
        super().__init__()
        self.physics = physics
        self.selector = selector
        self.network = network
        self.subtract_selection = subtract_selection

    @torch.no_grad()
    def select(self, f: torch.Tensor) -> torch.Tensor:
        """Selection S(f) of a measurement batch."""
        return self.selector(f)

    def hallucinate(self, base: torch.Tensor) -> torch.Tensor:
        """Hallucination T_theta(f) = U_theta(S(f)) from a precomputed base S(f)."""
        return self.network(base)

    def null_space_component(self, t: torch.Tensor) -> torch.Tensor:
        """Exact orthogonal null-space projection (I - K^dagger K) t."""
        return t - self.physics.A_dagger(self.physics.A(t))

    @torch.no_grad()
    def residual_target(self, u: torch.Tensor) -> torch.Tensor:
        """Residual training target u - S(K u), i.e. what the selection misses."""
        return u - self.select(self.physics.A(u))

    def forward(
        self,
        f: torch.Tensor,
        base: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Evaluate Lambda_theta(f) = S(f) + (I - K^dagger K) T_theta(f).

        Args:
            f: Measurement batch.
            base: Optional precomputed S(f) of shape (B, C, H, W), which skips
                the first selection (e.g. cached during training).

        Returns:
            Reconstruction of shape (B, C, H, W).
        """
        if base is None:
            base = self.select(f)
        t = self.hallucinate(base)
        if not self.subtract_selection:
            return base + t
        return base + self.null_space_component(t)
