"""
Mock or real (Neuropixels spike rates + pupil) SLDS demo: SVI with supervised
discrete states, plus plots:

1. State transition graph (directed, edge weight = learned P[i->j]).
2. Latent vector fields x -> A_k @ x, one color per mode k.
3. State-sequence epigram: discrete mode s_t vs time (colored runs + switch markers).

Requires: torch, pyro-ppl, funsor, matplotlib, networkx

    pip install torch pyro-ppl funsor matplotlib networkx

Run:

    python slds_fit_demo.py
    python slds_fit_demo.py --real
    python slds_fit_demo.py --real --spike-path "C:/path/spike_rate_matrix_100ms.npy" --pupil-path "C:/path/pupil_size.npy"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch

import pyro
import pyro.contrib.funsor  # noqa: F401
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.infer.autoguide import AutoDiagonalNormal
from pyro.optim import ClippedAdam

from slds_skeleton import SLDSParams, default_slds_params, slds_model, trace_slds

# Default session (spike matrix and pupil in the same folder).
_DEFAULT_IMEC0 = Path(
    r"C:\Users\bjmiao\The Augustine Lab Dropbox\Benjie Miao\Benjie_Jonny\SSA_Benjie"
    r"\DPcachedata\iso\14T_5378529_AP_Amy_Day1_g0\14T_5378529_AP_Amy_Day1_g0_imec0"
)
DEFAULT_SPIKE_NPY = _DEFAULT_IMEC0 / "spike_rate_matrix_100ms.npy"
DEFAULT_PUPIL_NPY = _DEFAULT_IMEC0 / "pupil_size.npy"


def spikes_to_time_by_features(X: np.ndarray) -> np.ndarray:
    """
    Return spikes shaped [T, N] (time x units).

    Heuristic: if rows < columns, treat as [units, time] and transpose; else
    assume already [time, units].
    """
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        return X.reshape(-1, 1)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D spike matrix, got shape {X.shape}")
    r, c = X.shape
    if r <= c:
        return X.T
    return X


def zscore_time_by_features(Y: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-neuron z-score over time (columns)."""
    m = Y.mean(axis=0, keepdims=True)
    s = Y.std(axis=0, keepdims=True)
    return (Y - m) / (s + eps)


def pupil_equal_count_states(pupil: np.ndarray, num_modes: int) -> np.ndarray:
    """
    Map continuous pupil to labels 0 .. num_modes-1 using equal-count (quantile) bins.
    """
    p = np.asarray(pupil, dtype=np.float64).reshape(-1)
    med = np.nanmedian(p[np.isfinite(p)])
    p = np.where(np.isfinite(p), p, med)
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=np.int64)
    ranks[order] = np.arange(len(p), dtype=np.int64)
    n = len(p)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    s = np.minimum((ranks * num_modes) // n, num_modes - 1)
    return s.astype(np.int64)


def load_real_slds_arrays(
    spike_path: Path | str,
    pupil_path: Path | str,
    *,
    num_pupil_modes: int = 5,
    zscore_spikes: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Load spike rates as observations y [T, N] and pupil-derived discrete states s [T].

    Truncates to the minimum length over time if spike and pupil lengths differ.
    """
    spike_path = Path(spike_path)
    pupil_path = Path(pupil_path)
    if not spike_path.is_file():
        raise FileNotFoundError(f"Spike file not found: {spike_path}")
    if not pupil_path.is_file():
        raise FileNotFoundError(f"Pupil file not found: {pupil_path}")

    S = np.load(spike_path)
    from sklearn.decomposition import PCA
    pca = PCA(n_components=5)
    S = pca.fit_transform(S.T).T
    S = spikes_to_time_by_features(S)
    if zscore_spikes:
        S = zscore_time_by_features(S)

    p = np.load(pupil_path)
    p = np.asarray(p, dtype=np.float64).reshape(-1)

    T_y, n_units = S.shape
    T_p = p.shape[0]
    T = min(T_y, T_p)
    if T != T_y or T != T_p:
        S = S[:T]
        p = p[:T]

    s_np = pupil_equal_count_states(p, num_pupil_modes)
    y = torch.as_tensor(S, dtype=torch.float32)
    s = torch.as_tensor(s_np, dtype=torch.long)

    meta = {
        "T": T,
        "y_dim": n_units,
        "num_modes": num_pupil_modes,
        "spike_path": str(spike_path),
        "pupil_path": str(pupil_path),
    }
    return y, s, meta


def trajectory_from_trace(tr: object, T: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stack y, s, x from a Pyro trace (generative run without obs)."""
    y = torch.stack([tr.nodes[f"y/{t}"]["value"] for t in range(T)])
    s = torch.stack([tr.nodes[f"s/{t}"]["value"] for t in range(T)])
    x = torch.stack([tr.nodes[f"x/{t}"]["value"] for t in range(T)])
    return y, s, x


def make_mock_dataset(
    T: int = 200,
    *,
    seed: int = 42,
    num_modes: int = 3,
    x_dim: int = 2,
    y_dim: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, SLDSParams]:
    """Simulate one trajectory from a fixed ground-truth SLDS."""
    pyro.set_rng_seed(seed)
    torch.manual_seed(seed)
    true_params = default_slds_params(
        num_modes=num_modes, x_dim=x_dim, y_dim=y_dim, seed=seed
    )
    tr = trace_slds(None, T, true_params)
    y, s, x = trajectory_from_trace(tr, T)
    return y, s, x, true_params


def init_learnable_params(true: SLDSParams, *, noise: float = 0.15) -> None:
    """Register pyro.param tensors (noisy copy of truth)."""
    pyro.clear_param_store()
    K, xd, yd = true.num_modes, true.x_dim, true.y_dim
    dev, dt = true.transition.device, true.transition.dtype

    def nudge(x: torch.Tensor) -> torch.Tensor:
        return x + noise * torch.randn_like(x)

    pyro.param(
        "transition_logits",
        nudge(torch.log(true.transition.clamp(min=1e-6))),
        constraint=dist.constraints.real,
    )
    pyro.param(
        "init_s_logits",
        nudge(torch.log(true.init_s_probs.clamp(min=1e-6))),
        constraint=dist.constraints.real,
    )
    pyro.param("dynamics_A", nudge(true.dynamics_A), constraint=dist.constraints.real)
    pyro.param("emission_C", nudge(true.emission_C), constraint=dist.constraints.real)
    pyro.param("x0_loc", nudge(true.x0_loc), constraint=dist.constraints.real)


def params_from_store(K: int, xd: int, yd: int, fixed_noise: SLDSParams) -> SLDSParams:
    transition = torch.softmax(pyro.param("transition_logits"), dim=-1)
    init_s_probs = torch.softmax(pyro.param("init_s_logits"), dim=-1)
    return SLDSParams(
        num_modes=K,
        x_dim=xd,
        y_dim=yd,
        transition=transition,
        dynamics_A=pyro.param("dynamics_A"),
        dynamics_scale_tril=fixed_noise.dynamics_scale_tril,
        emission_C=pyro.param("emission_C"),
        emission_scale_tril=fixed_noise.emission_scale_tril,
        init_s_probs=init_s_probs,
        x0_loc=pyro.param("x0_loc"),
        x0_scale_tril=fixed_noise.x0_scale_tril,
    )


def make_training_model(fixed_noise: SLDSParams):
    def training_model(y: torch.Tensor, s_obs: torch.Tensor) -> None:
        T, _yd = y.shape[0], y.shape[1]
        K = int(pyro.param("transition_logits").shape[0])
        xd = int(pyro.param("dynamics_A").shape[1])
        params = params_from_store(K, xd, _yd, fixed_noise)
        slds_model(y, T, params, s_obs=s_obs.long())

    return training_model


def fit_slds_supervised(
    y: torch.Tensor,
    s_obs: torch.Tensor,
    init_template: SLDSParams,
    *,
    steps: int = 1500,
    lr: float = 0.04,
) -> None:
    """SVI with observed discrete states; ``init_template`` sets dims and fixed noise covariances."""
    init_learnable_params(init_template)
    true = init_template
    fixed_noise = SLDSParams(
        num_modes=true.num_modes,
        x_dim=true.x_dim,
        y_dim=true.y_dim,
        transition=true.transition,
        dynamics_A=true.dynamics_A,
        dynamics_scale_tril=true.dynamics_scale_tril.detach().clone(),
        emission_C=true.emission_C,
        emission_scale_tril=true.emission_scale_tril.detach().clone(),
        init_s_probs=true.init_s_probs,
        x0_loc=true.x0_loc,
        x0_scale_tril=true.x0_scale_tril.detach().clone(),
    )
    training_model = make_training_model(fixed_noise)
    guide = AutoDiagonalNormal(training_model)
    optim = ClippedAdam({"lr": lr, "clip_norm": 10.0})
    svi = SVI(training_model, guide, optim, loss=Trace_ELBO())

    y = y.detach()
    s_obs = s_obs.detach().long()

    for step in range(steps):
        loss = svi.step(y, s_obs)
        if step % 10 == 0 or step == steps - 1:
            print(f"SVI step {step:5d}  ELBO loss: {loss:.2f}")


def transition_matrix_from_store() -> np.ndarray:
    return torch.softmax(pyro.param("transition_logits"), dim=-1).detach().cpu().numpy()


def dynamics_matrices_from_store() -> np.ndarray:
    return pyro.param("dynamics_A").detach().cpu().numpy()


def gaussian_centers_from_store() -> np.ndarray:
    """
    Return per-state Gaussian centers in latent space.

    Here we use the learned `x0_loc[k]` as each state's center.
    """
    return pyro.param("x0_loc").detach().cpu().numpy()


def plot_voronoi_assigned_vector_field(
    A: np.ndarray,
    centers: np.ndarray,
    out_path: Path,
    *,
    lim: float = 2.0,
    n_grid: int = 45,
    title: str = "Voronoi-assigned state dynamics",
) -> None:
    """
    Build a Voronoi-like partition from state centers and draw x -> A_k x,
    where k is the nearest-center class for each grid point.
    """
    if A.ndim != 3 or A.shape[1:] != (2, 2):
        raise ValueError(f"A must have shape [K,2,2], got {A.shape}")
    if centers.ndim != 2 or centers.shape[1] != 2:
        raise ValueError(f"centers must have shape [K,2], got {centers.shape}")
    K = A.shape[0]
    if centers.shape[0] != K:
        raise ValueError("A and centers must have matching K.")

    colors = plt.cm.tab10(np.linspace(0, 1, min(K, 10)))
    xs = np.linspace(-lim, lim, n_grid)
    ys = np.linspace(-lim, lim, n_grid)
    X, Y = np.meshgrid(xs, ys)
    grid = np.stack([X.ravel(), Y.ravel()], axis=-1)  # [M,2]

    # Voronoi assignment by nearest center (Euclidean distance).
    d2 = ((grid[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)  # [M,K]
    cls = d2.argmin(axis=1)  # [M]

    U = np.zeros(grid.shape[0], dtype=np.float64)
    V = np.zeros(grid.shape[0], dtype=np.float64)
    for k in range(K):
        mask = cls == k
        if not np.any(mask):
            continue
        pts = grid[mask]
        vec = (A[k] @ pts.T).T
        U[mask] = vec[:, 0]
        V[mask] = vec[:, 1]

    U = U.reshape(X.shape)
    V = V.reshape(Y.shape)
    cls_img = cls.reshape(X.shape)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.pcolormesh(
        X,
        Y,
        cls_img,
        shading="nearest",
        cmap=plt.cm.tab10,
        alpha=0.18,
        vmin=0,
        vmax=max(K - 1, 1),
    )
    ax.quiver(
        X,
        Y,
        U,
        V,
        cls_img,
        cmap=plt.cm.tab10,
        angles="xy",
        scale_units="xy",
        scale=14.0,
        width=0.003,
        alpha=0.9,
    )
    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        c=[colors[k % 10] for k in range(K)],
        s=95,
        marker="X",
        edgecolors="k",
        linewidths=0.9,
        zorder=5,
    )
    for k in range(K):
        ax.text(
            centers[k, 0],
            centers[k, 1],
            f"  k={k}",
            fontsize=9,
            color="k",
            va="center",
            ha="left",
            zorder=6,
        )

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_path, dpi=170)
    plt.close()


def plot_transition_graph(
    P: np.ndarray,
    out_path: Path,
    *,
    title: str = "Learned state transition graph",
    edge_threshold: float = 0.02,
) -> None:
    K = P.shape[0]
    G = nx.DiGraph()
    for i in range(K):
        G.add_node(i, label=f"{i}")
    for i in range(K):
        for j in range(K):
            w = float(P[i, j])
            if w >= edge_threshold:
                G.add_edge(i, j, weight=w)

    pos = nx.circular_layout(G)
    plt.figure(figsize=(6, 6))
    node_color = list(range(K))
    nx.draw_networkx_nodes(G, pos, node_color=node_color, cmap=plt.cm.tab10, node_size=900)
    nx.draw_networkx_labels(G, pos, labels={i: str(i) for i in range(K)}, font_size=12)
    edges = list(G.edges(data=True))
    if edges:
        weights = [d["weight"] for _, _, d in edges]
        w_max = max(weights) if weights else 1.0
        widths = [3.0 * (w / w_max) for w in weights]
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=[(u, v) for u, v, _ in edges],
            width=widths,
            edge_color="0.35",
            arrows=True,
            arrowsize=18,
            connectionstyle="arc3,rad=0.08",
        )
        edge_labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in edges}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_vector_fields(
    A: np.ndarray,
    out_path: Path,
    *,
    lim: float = 2.0,
    n_grid: int = 18,
    title: str = r"Latent fields $x \mapsto A_k x$ (colors = modes)",
) -> None:
    """Overlay quiver plots for each mode k with a distinct color."""
    K = A.shape[0]
    colors = plt.cm.tab10(np.linspace(0, 1, min(K, 10)))

    xs = np.linspace(-lim, lim, n_grid)
    ys = np.linspace(-lim, lim, n_grid)
    X, Y = np.meshgrid(xs, ys)

    plt.figure(figsize=(7, 6))
    for k in range(K):
        Ak = A[k]
        U = Ak[0, 0] * X + Ak[0, 1] * Y
        V = Ak[1, 0] * X + Ak[1, 1] * Y
        plt.quiver(
            X,
            Y,
            U,
            V,
            color=colors[k % 10],
            alpha=0.75,
            angles="xy",
            scale_units="xy",
            scale=12.0,
            width=0.004,
            headwidth=3,
            headlength=4,
            label=f"mode {k}",
        )

    plt.axhline(0, color="0.85", linewidth=0.8, zorder=0)
    plt.axvline(0, color="0.85", linewidth=0.8, zorder=0)
    plt.xlim(-lim, lim)
    plt.ylim(-lim, lim)
    plt.xlabel(r"$x_1$")
    plt.ylabel(r"$x_2$")
    plt.title(title)
    plt.legend(loc="upper right", fontsize=9)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_state_sequence_epigram(
    s: torch.Tensor | np.ndarray,
    out_path: Path,
    *,
    num_modes: int | None = None,
    title: str = "State sequence (discrete mode vs time)",
) -> None:
    """
    Timeline of the switching sequence s_t: colored horizontal runs and
    vertical markers at transitions (often called an epigram / ribbon diagram).
    """
    s_np = np.asarray(s, dtype=np.int64).reshape(-1)
    T = int(s_np.shape[0])
    if T == 0:
        return
    K = int(s_np.max()) + 1
    if num_modes is not None:
        K = max(K, int(num_modes))
    colors = plt.cm.tab10(np.linspace(0, 1, min(max(K, 1), 10)))
    t = np.arange(T, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(min(14, max(8, T / 18)), 3.2))

    # Colored horizontal segments (constant s within each [t, t+1))
    for tt in range(T - 1):
        ax.hlines(
            float(s_np[tt]),
            t[tt],
            t[tt + 1],
            colors=colors[int(s_np[tt]) % 10],
            linewidth=8,
            zorder=2,
        )
    ax.hlines(
        float(s_np[-1]),
        t[-1],
        t[-1] + 1.0,
        colors=colors[int(s_np[-1]) % 10],
        linewidth=8,
        zorder=2,
    )

    # Vertical connectors at switches
    for tt in range(1, T):
        if s_np[tt] != s_np[tt - 1]:
            ax.vlines(
                float(tt),
                float(min(s_np[tt - 1], s_np[tt])),
                float(max(s_np[tt - 1], s_np[tt])),
                colors="0.25",
                linewidth=1.2,
                linestyles="-",
                zorder=3,
            )
            ax.axvline(float(tt), color="0.7", linestyle="--", linewidth=0.7, zorder=1, alpha=0.9)

    ax.scatter(
        t,
        s_np.astype(np.float64),
        c=[colors[int(k) % 10] for k in s_np],
        s=28,
        zorder=4,
        edgecolors="0.15",
        linewidths=0.35,
    )

    ax.set_xlim(-0.5, float(T) - 0.5)
    ax.set_ylim(-0.5, float(max(K, 1)) - 0.5)
    ax.set_xlabel("time $t$")
    ax.set_ylabel("discrete state $s_t$")
    ax.set_yticks(np.arange(K))
    ax.set_title(title)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    handles = [
        plt.Line2D([0], [0], color=colors[k % 10], lw=6, label=f"mode {k}") for k in range(K)
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8, ncol=min(K, 4))
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _fro_relative(learned: np.ndarray, truth: np.ndarray) -> float:
    return float(np.linalg.norm(learned - truth) / (np.linalg.norm(truth) + 1e-12))


def run_mock(
    out_dir: Path,
    *,
    T: int = 220,
    K: int = 3,
    steps: int = 1500,
    lr: float = 0.04,
    seed: int = 7,
) -> None:
    pyro.set_rng_seed(seed)
    torch.manual_seed(seed)
    y, s, _x, true_p = make_mock_dataset(T=T, num_modes=K, seed=seed)
    print(f"Mock data: y {tuple(y.shape)}, s {tuple(s.shape)}, K={K}")

    plot_state_sequence_epigram(
        s,
        out_dir / "slds_state_sequence_epigram.png",
        num_modes=K,
        title=r"Mock trajectory: discrete state $s_t$ over time (colors = modes, dashed lines = switches)",
    )

    print("Fitting SLDS (SVI, discrete states observed, latent x amortized in guide)...")
    fit_slds_supervised(y, s, true_p, steps=steps, lr=lr)

    P_learned = transition_matrix_from_store()
    A_learned = dynamics_matrices_from_store()
    centers_learned = gaussian_centers_from_store()
    P_true = true_p.transition.detach().cpu().numpy()
    A_true = true_p.dynamics_A.detach().cpu().numpy()
    centers_true = true_p.x0_loc.detach().cpu().numpy()

    print(f"Relative Fro error on P: {_fro_relative(P_learned, P_true):.4f}")
    print(f"Relative Fro error on A: {_fro_relative(A_learned, A_true):.4f}")

    plot_transition_graph(
        P_learned,
        out_dir / "slds_transition_graph.png",
        title="Learned state transition graph (edge label = P[i→j])",
    )
    if true_p.x_dim == 2:
        plot_vector_fields(
            A_learned,
            out_dir / "slds_vector_fields.png",
            title=r"Learned latent linear maps $x \mapsto A_k x$ (one color per mode)",
        )
        plot_voronoi_assigned_vector_field(
            A_learned,
            centers_learned,
            out_dir / "slds_voronoi_assigned_dynamics.png",
            title=r"Learned Voronoi-assigned dynamics: nearest center $\rightarrow$ class $k$, vector $A_k x$",
        )

    plot_transition_graph(
        P_true,
        out_dir / "slds_transition_graph_true.png",
        title="True transition graph (simulation)",
    )
    if true_p.x_dim == 2:
        plot_vector_fields(
            A_true,
            out_dir / "slds_vector_fields_true.png",
            title=r"True latent maps $x \mapsto A_k x$",
        )
        plot_voronoi_assigned_vector_field(
            A_true,
            centers_true,
            out_dir / "slds_voronoi_assigned_dynamics_true.png",
            title=r"True Voronoi-assigned dynamics",
        )

    print(f"Saved figures under: {out_dir}")


def run_real(
    out_dir: Path,
    *,
    spike_path: Path,
    pupil_path: Path,
    num_pupil_modes: int = 5,
    x_dim: int = 2,
    steps: int = 800,
    lr: float = 0.02,
    template_seed: int = 0,
    zscore_spikes: bool = True,
) -> None:
    pyro.set_rng_seed(template_seed)
    torch.manual_seed(template_seed)

    y, s, meta = load_real_slds_arrays(
        spike_path,
        pupil_path,
        num_pupil_modes=num_pupil_modes,
        zscore_spikes=zscore_spikes,
    )
    K = meta["num_modes"]
    y_dim = meta["y_dim"]
    T = meta["T"]
    print(f"Real data: T={T}, y_dim={y_dim}, pupil modes K={K}, x_dim={x_dim}")
    print(f"  spikes: {meta['spike_path']}")
    print(f"  pupil:  {meta['pupil_path']}")

    init_template = default_slds_params(
        num_modes=K,
        x_dim=x_dim,
        y_dim=y_dim,
        seed=template_seed,
    )

    plot_state_sequence_epigram(
        s,
        out_dir / "slds_state_sequence_epigram_real.png",
        num_modes=K,
        title=r"Real data: pupil-derived discrete state $s_t$ (quantile bins) vs time",
    )

    print("Fitting SLDS on real spikes + pupil-binned states...")
    fit_slds_supervised(y, s, init_template, steps=steps, lr=lr)

    P_learned = transition_matrix_from_store()
    A_learned = dynamics_matrices_from_store()
    centers_learned = gaussian_centers_from_store()

    plot_transition_graph(
        P_learned,
        out_dir / "slds_transition_graph_real.png",
        title="Learned transition graph (real spikes + pupil states)",
    )
    if x_dim == 2:
        plot_vector_fields(
            A_learned,
            out_dir / "slds_vector_fields_real.png",
            title=r"Learned $x \mapsto A_k x$ (real data; $x$ dim = 2)",
        )
        plot_voronoi_assigned_vector_field(
            A_learned,
            centers_learned,
            out_dir / "slds_voronoi_assigned_dynamics_real.png",
            title=r"Real data: Voronoi-assigned dynamics (centers from learned $x0\_loc$)",
        )
    else:
        print(f"Skipping vector-field plot (x_dim={x_dim} ≠ 2).")

    print(f"Saved figures under: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="SLDS mock or real (spikes + pupil) fit demo.")
    parser.add_argument(
        "--real",
        action="store_true",
        help="Use spike_rate_matrix_100ms.npy as y and pupil_size.npy → discrete s.",
    )
    parser.add_argument("--spike-path", type=Path, default=DEFAULT_SPIKE_NPY)
    parser.add_argument("--pupil-path", type=Path, default='./pupil_size.npy')
    parser.add_argument("--n-pupil-modes", type=int, default=5, help="Quantile bins for pupil → s_t.")
    parser.add_argument("--x-dim", type=int, default=2, help="Continuous latent dimension (2 enables quiver plot).")
    parser.add_argument("--steps", type=int, default=None, help="SVI steps (default: 1500 mock, 800 real).")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (defaults: mock 0.04, real 0.02).")
    parser.add_argument("--no-zscore-spikes", action="store_true", help="Do not z-score spike columns.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or (Path(__file__).resolve().parent / "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.real:
        steps = args.steps if args.steps is not None else 800
        lr = args.lr if args.lr is not None else 0.02
        run_real(
            out_dir,
            spike_path=args.spike_path,
            pupil_path=args.pupil_path,
            num_pupil_modes=args.n_pupil_modes,
            x_dim=args.x_dim,
            steps=steps,
            lr=lr,
            zscore_spikes=not args.no_zscore_spikes,
        )
    else:
        steps = args.steps if args.steps is not None else 1500
        lr = args.lr if args.lr is not None else 0.04
        run_mock(out_dir, steps=steps, lr=lr)


if __name__ == "__main__":
    main()
