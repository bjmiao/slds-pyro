"""
Skeleton switching linear dynamical system (SLDS) in Pyro with Funsor hooks.

Generative structure (time t = 0 .. T-1)::

    s_0 ~ Categorical(pi_0)
    s_t ~ Categorical(P[s_{t-1}])           for t > 0

    x_0 ~ N(mu_0[s_0], Sigma_0[s_0])
    x_t ~ N(A[s_t] x_{t-1}, Sigma_x[s_t])   for t > 0

    y_t ~ N(C[s_t] x_t, Sigma_y[s_t])

Intermediate quantities are (1) registered in the Pyro trace via
``pyro.deterministic``, and (2) optionally copied into ``SLDSIntermediateStore``
for easy inspection outside the trace.

Dependencies::

    pip install torch pyro-ppl funsor

For full Funsor-based SLDS (moment matching / Gaussian filtering style), see the
upstream example:
https://funsor.pyro.ai/en/latest/examples/eeg_slds.html
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

import pyro
import pyro.contrib.funsor  # noqa: F401 — register Funsor-backed Pyro handlers
import pyro.distributions as dist
import pyro.poutine as poutine

import funsor  # type: ignore[import-untyped]


@dataclass
class SLDSParams:
    """Fixed tensors for a single SLDS instance (replace with nn.Parameter for learning)."""

    num_modes: int
    x_dim: int
    y_dim: int
    transition: torch.Tensor  # [K, K] rows are s_{t-1} -> s_t
    dynamics_A: torch.Tensor  # [K, x_dim, x_dim]
    dynamics_scale_tril: torch.Tensor  # [K, x_dim, x_dim]
    emission_C: torch.Tensor  # [K, y_dim, x_dim]
    emission_scale_tril: torch.Tensor  # [K, y_dim, y_dim]
    init_s_probs: torch.Tensor  # [K]
    x0_loc: torch.Tensor  # [K, x_dim]
    x0_scale_tril: torch.Tensor  # [K, x_dim, x_dim]


@dataclass
class SLDSIntermediateStore:
    """
    Per-time-step buffers for poking at the generative process.

    Use ``as_stacked()`` to get tensors shaped [T, ...]. Tensor values are
    detached copies unless you change the ``detach`` flag in ``record_step``.
    """

    s: List[torch.Tensor] = field(default_factory=list)
    x: List[torch.Tensor] = field(default_factory=list)
    y_mean: List[torch.Tensor] = field(default_factory=list)
    trans_probs: List[torch.Tensor] = field(default_factory=list)
    x_prior_mean: List[torch.Tensor] = field(default_factory=list)
    innovation: List[torch.Tensor] = field(default_factory=list)
    y_scale_tril: List[torch.Tensor] = field(default_factory=list)

    def clear(self) -> None:
        self.s.clear()
        self.x.clear()
        self.y_mean.clear()
        self.trans_probs.clear()
        self.x_prior_mean.clear()
        self.innovation.clear()
        self.y_scale_tril.clear()

    def record_step(
        self,
        *,
        s_t: torch.Tensor,
        x_t: torch.Tensor,
        y_mean_t: torch.Tensor,
        trans_probs_t: torch.Tensor,
        x_prior_mean_t: torch.Tensor,
        innovation_t: torch.Tensor,
        y_scale_tril_t: torch.Tensor,
        detach: bool = True,
    ) -> None:
        def _maybe_detach(z: torch.Tensor) -> torch.Tensor:
            return z.detach().clone() if detach else z

        self.s.append(_maybe_detach(s_t))
        self.x.append(_maybe_detach(x_t))
        self.y_mean.append(_maybe_detach(y_mean_t))
        self.trans_probs.append(_maybe_detach(trans_probs_t))
        self.x_prior_mean.append(_maybe_detach(x_prior_mean_t))
        self.innovation.append(_maybe_detach(innovation_t))
        self.y_scale_tril.append(_maybe_detach(y_scale_tril_t))

    def as_stacked(self) -> Dict[str, torch.Tensor]:
        return {
            "s": torch.stack(self.s),
            "x": torch.stack(self.x),
            "y_mean": torch.stack(self.y_mean),
            "trans_probs": torch.stack(self.trans_probs),
            "x_prior_mean": torch.stack(self.x_prior_mean),
            "innovation": torch.stack(self.innovation),
            "y_scale_tril": torch.stack(self.y_scale_tril),
        }


def default_slds_params(
    num_modes: int = 3,
    x_dim: int = 2,
    y_dim: int = 2,
    *,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
) -> SLDSParams:
    """Random but numerically mild default parameters on the simplex / SPD cholesky factors."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    def rt(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device=device, dtype=dtype, generator=g)

    K, xd, yd = num_modes, x_dim, y_dim
    transition = torch.softmax(rt(K, K), dim=-1)
    dynamics_A = torch.eye(xd, device=device, dtype=dtype).expand(K, xd, xd) + 0.05 * rt(K, xd, xd)
    dynamics_scale_tril = torch.eye(xd, device=device, dtype=dtype).expand(K, xd, xd) * 0.1
    emission_C = rt(K, yd, xd) * 0.2
    emission_scale_tril = torch.eye(yd, device=device, dtype=dtype).expand(K, yd, yd) * 0.15
    init_s_probs = torch.softmax(rt(K), dim=-1)
    x0_loc = rt(K, xd) * 0.01
    x0_scale_tril = torch.eye(xd, device=device, dtype=dtype).expand(K, xd, xd) * 0.2
    return SLDSParams(
        num_modes=K,
        x_dim=xd,
        y_dim=yd,
        transition=transition,
        dynamics_A=dynamics_A,
        dynamics_scale_tril=dynamics_scale_tril,
        emission_C=emission_C,
        emission_scale_tril=emission_scale_tril,
        init_s_probs=init_s_probs,
        x0_loc=x0_loc,
        x0_scale_tril=x0_scale_tril,
    )


def slds_model(
    y: Optional[torch.Tensor],
    T: Optional[int],
    params: SLDSParams,
    *,
    s_obs: Optional[torch.Tensor] = None,
    store: Optional[SLDSIntermediateStore] = None,
) -> None:
    """
    Pyro generative model for an SLDS.

    Pass ``y`` with shape ``[T, y_dim]`` for conditioning; then ``T`` may be
    omitted. For unconditional forward simulation, pass ``y=None`` and set
    ``T``.

    If ``s_obs`` is provided (shape ``[T]``, integer dtype), discrete states are
    **observed** (supervised SLDS). Transition and initial probabilities still
    define the prior on ``s`` and receive gradients when fitting.

    For enumeration-based inference over discrete ``s``, add e.g.
    ``infer={"enumerate": "parallel"}`` to ``pyro.sample`` sites for ``s`` and
    use ``TraceEnum_ELBO`` (see Pyro HMM / Funsor tutorials).
    """
    if y is not None:
        if y.dim() != 2 or y.shape[-1] != params.y_dim:
            raise ValueError(f"y must be [T, {params.y_dim}], got {tuple(y.shape)}")
        t_eff = y.shape[0]
        if T is not None and T != t_eff:
            raise ValueError("T must match y.shape[0] when y is given.")
        t_final = t_eff
    else:
        if T is None:
            raise ValueError("Provide either observation tensor y or integer T.")
        t_final = int(T)

    s_prev: Optional[torch.Tensor] = None
    x_prev: Optional[torch.Tensor] = None

    for t in pyro.markov(range(t_final)):
        if t == 0:
            trans_probs_t = params.init_s_probs
        else:
            assert s_prev is not None
            trans_probs_t = params.transition[s_prev]

        if s_obs is not None:
            s_t = pyro.sample(
                f"s/{t}",
                dist.Categorical(trans_probs_t),
                obs=s_obs[t],
            )
        else:
            s_t = pyro.sample(f"s/{t}", dist.Categorical(trans_probs_t))

        if t == 0:
            x_prior_mean_t = params.x0_loc[s_t]
            x_scale_t = params.x0_scale_tril[s_t]
        else:
            assert x_prev is not None
            x_prior_mean_t = (params.dynamics_A[s_t] @ x_prev.unsqueeze(-1)).squeeze(-1)
            x_scale_t = params.dynamics_scale_tril[s_t]

        x_t = pyro.sample(f"x/{t}", dist.MultivariateNormal(x_prior_mean_t, scale_tril=x_scale_t))

        y_mean_t = (params.emission_C[s_t] @ x_t.unsqueeze(-1)).squeeze(-1)
        y_scale_tril_t = params.emission_scale_tril[s_t]

        pyro.deterministic(f"trans_probs/{t}", trans_probs_t)
        pyro.deterministic(f"x_prior_mean/{t}", x_prior_mean_t)
        pyro.deterministic(f"y_mean/{t}", y_mean_t)
        innovation_t = x_t - x_prior_mean_t
        pyro.deterministic(f"innovation/{t}", innovation_t)

        if y is not None:
            pyro.sample(
                f"y/{t}",
                dist.MultivariateNormal(y_mean_t, scale_tril=y_scale_tril_t),
                obs=y[t],
            )
        else:
            pyro.sample(f"y/{t}", dist.MultivariateNormal(y_mean_t, scale_tril=y_scale_tril_t))

        if store is not None:
            store.record_step(
                s_t=s_t,
                x_t=x_t,
                y_mean_t=y_mean_t,
                trans_probs_t=trans_probs_t,
                x_prior_mean_t=x_prior_mean_t,
                innovation_t=innovation_t,
                y_scale_tril_t=y_scale_tril_t,
            )

        s_prev = s_t
        x_prev = x_t


class SwitchingLinearDynamicalSystemSkeleton:
    """Thin holder for ``SLDSParams`` + callable model (extend with ``nn.Module`` when learning)."""

    def __init__(self, params: SLDSParams):
        self.params = params

    def forward(
        self,
        y: Optional[torch.Tensor],
        T: Optional[int] = None,
        *,
        store: Optional[SLDSIntermediateStore] = None,
    ) -> None:
        slds_model(y, T, self.params, store=store)


def funsor_discrete_axes(num_modes: int, time_steps: int) -> Dict[str, Any]:
    """
    Named Funsor domains/variables for discrete switching state and time index.

    Use these when building explicit Funsor factors (einsum / variable elimination)
    alongside or instead of Pyro's automatic enumeration.
    """
    K, T = int(num_modes), int(time_steps)
    return {
        "s_domain": funsor.Bint[K],
        "t_domain": funsor.Bint[T],
        "s": funsor.Variable("s", funsor.Bint[K]),
        "t": funsor.Variable("t", funsor.Bint[T]),
    }


def trace_slds(
    y: Optional[torch.Tensor],
    T: Optional[int],
    params: SLDSParams,
    *,
    s_obs: Optional[torch.Tensor] = None,
    store: Optional[SLDSIntermediateStore] = None,
) -> Any:
    """Run the model once and return a Pyro trace (all ``sample``/``deterministic`` sites)."""
    tr = poutine.trace(slds_model)
    return tr.get_trace(y, T, params, s_obs=s_obs, store=store)


def demo() -> Tuple[SLDSIntermediateStore, Any, Dict[str, torch.Tensor]]:
    """Sample one trajectory and return store, trace, and stacked intermediates."""
    pyro.set_rng_seed(0)
    params = default_slds_params()
    store = SLDSIntermediateStore()
    tr = trace_slds(None, 25, params, store=store)
    stacked = store.as_stacked()
    return store, tr, stacked


if __name__ == "__main__":
    _, tr, stacked = demo()
    print("Stacked intermediate keys:", list(stacked.keys()))
    print("s shape:", stacked["s"].shape, "x shape:", stacked["x"].shape)
    print("Trace nodes (sample + deterministic):", sorted(tr.nodes.keys()))
