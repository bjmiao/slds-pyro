import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam


def model(data: torch.Tensor) -> None:
    """Simple model: observations come from Normal(mu, 1)."""
    mu = pyro.sample("mu", dist.Normal(0.0, 5.0))
    with pyro.plate("data", len(data)):
        pyro.sample("obs", dist.Normal(mu, 1.0), obs=data)


def guide(data: torch.Tensor) -> None:
    """Variational posterior q(mu) = Normal(loc, scale)."""
    loc = pyro.param("loc", torch.tensor(0.0))
    scale = pyro.param(
        "scale",
        torch.tensor(1.0),
        constraint=dist.constraints.positive,
    )
    pyro.sample("mu", dist.Normal(loc, scale))


def main() -> None:
    pyro.clear_param_store()
    pyro.set_rng_seed(0)

    # Synthetic data with true mean = 2.0
    data = torch.tensor([1.8, 2.2, 2.1, 1.9, 2.4, 1.7, 2.0, 2.3])
    for i in range(10):
        print(pyro.sample("miumiu", dist.Normal(0.0, 5.0)))
        print(pyro.sample("mu", dist.Normal(0.0, 5.0), obs = data))
    svi = SVI(model, guide, Adam({"lr": 0.03}), loss=Trace_ELBO())

    for step in range(1000):
        loss = svi.step(data)
        if step % 200 == 0:
            print(f"step={step:4d} loss={loss:.2f}")

    learned_mu = pyro.param("loc").item()
    learned_scale = pyro.param("scale").item()
    print(f"\nLearned posterior mean for mu: {learned_mu:.3f}")
    print(f"Learned posterior std  for mu: {learned_scale:.3f}")


if __name__ == "__main__":
    main()
