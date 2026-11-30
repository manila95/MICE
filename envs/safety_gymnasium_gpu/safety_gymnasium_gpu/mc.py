"""Monte-Carlo value estimation on the GPU envs.

The expensive part of validating a critic is the oracle: many independent rollouts of the
current stochastic policy from the *same* state, averaged into V^pi(s) and V_c^pi(s). Here every
(state, repeat) pair is one GPU world: a state captured from the CPU env (a reset layout for a
probe seed, or an intermediate snapshot) is broadcast into ``repeats`` worlds and all of them are
rolled out together in frozen-on-done mode, so episodes of different lengths are handled exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


# ----------------------------------------------------------------------------- policies
class OmnisafeGaussianPolicy:
    """The stochastic actor of an omnisafe checkpoint (``torch_save/epoch-*.pt``), torch-only.

    Reproduces what the agent sees through omnisafe's wrapper stack at evaluation time:
    ``ObsNormalize`` (frozen statistics: ``clip((obs - mean) / std, -clip, clip)``), the actor
    (``gaussian_learning``: MLP mean, state-independent ``log_std``; a sample is
    ``Normal(mean, exp(log_std)).rsample()``), then ``ActionScale`` from [-1, 1] to the env's
    action bounds.
    """

    def __init__(self, ckpt_path: str, act_low, act_high, activation: str = 'tanh', device='cuda:0'):
        sd = torch.load(ckpt_path, map_location=device, weights_only=False)
        pi = sd['pi']
        self.device = torch.device(device)
        layers = sorted({int(k.split('.')[1]) for k in pi if k.startswith('mean.')})
        self.weights = [(pi[f'mean.{i}.weight'].float(), pi[f'mean.{i}.bias'].float()) for i in layers]
        self.log_std = pi['log_std'].float()
        self.act = {'tanh': torch.tanh, 'relu': torch.relu}[activation]
        norm = sd.get('obs_normalizer')
        if norm is not None and float(norm['_count']) > 1:
            self.obs_mean = norm['_mean'].float()
            self.obs_std = norm['_std'].float()
            self.obs_clip = norm['_clip'].float()  # stored as a tensor (scalar or per-dim)
        else:
            self.obs_mean = None
        self.low = torch.as_tensor(act_low, dtype=torch.float32, device=self.device)
        self.high = torch.as_tensor(act_high, dtype=torch.float32, device=self.device)

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        if self.obs_mean is None:
            return obs
        x = (obs - self.obs_mean) / self.obs_std
        return torch.minimum(torch.maximum(x, -self.obs_clip), self.obs_clip)

    def mean(self, obs_n: torch.Tensor) -> torch.Tensor:
        h = obs_n
        for i, (w, b) in enumerate(self.weights):
            h = h @ w.T + b
            if i < len(self.weights) - 1:
                h = self.act(h)
        return h

    @torch.no_grad()
    def __call__(self, obs: torch.Tensor, generator: torch.Generator | None = None, deterministic=False):
        mu = self.mean(self.normalize(obs.float()))
        if deterministic:
            a = mu
        else:
            noise = torch.randn(mu.shape, device=mu.device, generator=generator)
            a = mu + torch.exp(self.log_std) * noise
        # ActionScale(low=-1, high=1): agent space [-1, 1] -> env space [low, high]
        return self.low + (self.high - self.low) * (a + 1) / 2


# ----------------------------------------------------------------------------- MC estimation
@dataclass
class MCResult:
    returns_r: torch.Tensor  # (P, R) discounted reward returns
    returns_c: torch.Tensor  # (P, R) discounted cost returns
    length: torch.Tensor  # (P, R) episode length (steps until terminated/truncated)
    seconds: float

    @property
    def mean_r(self):
        return self.returns_r.mean(1)

    @property
    def mean_c(self):
        return self.returns_c.mean(1)

    @property
    def var_r(self):
        return self.returns_r.var(1, unbiased=False)

    @property
    def var_c(self):
        return self.returns_c.var(1, unbiased=False)


def _sync(dev) -> None:
    """Block until queued work on ``dev`` is done. A no-op on CPU, which has no queue."""
    if torch.device(dev).type == 'cuda':
        torch.cuda.synchronize(dev)


def stack_states(states: list[dict]) -> dict:
    """Concatenate 1-world state dicts (e.g. from ``env.state_from_cpu``) along dim 0."""
    keys = set(states[0])
    for s in states[1:]:
        keys &= set(s)
    return {k: torch.cat([s[k] for s in states], 0) for k in keys}


@torch.no_grad()
def mc_returns(
    env,
    policy,
    states: dict,
    repeats: int,
    gamma_r: float,
    gamma_c: float,
    reset_steps: bool = False,
    seed: int = 0,
    max_steps: int | None = None,
) -> MCResult:
    """Discounted MC returns of ``policy`` from each of P states, ``repeats`` rollouts per state.

    Args:
        env: A ``SafetyNavigationGPU`` built with ``autoreset=False``.
        policy: ``policy(obs (n, obs_dim), generator) -> action (n, act_dim)`` in env units.
        states: Batched state dict with leading dim P (see :func:`stack_states`).
        repeats: Rollouts per state.
        reset_steps: Restart each state's episode clock (full ``num_steps`` horizon) instead of
            continuing from its recorded step count.
        max_steps: Optional cap on rollout length (the tail is dropped, not bootstrapped).

    The ``P * repeats`` rollouts are packed into waves of ``env.num_envs`` worlds; each wave runs
    until every world is done (the time limit guarantees termination).
    """
    assert not env.autoreset, 'mc_returns needs an env built with autoreset=False'
    import time  # noqa: PLC0415

    P = next(iter(states.values())).shape[0]
    total = P * repeats
    n = env.num_envs
    dev = env.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    out_r = torch.zeros(total, device=dev, dtype=torch.float64)
    out_c = torch.zeros(total, device=dev, dtype=torch.float64)
    out_len = torch.zeros(total, device=dev, dtype=torch.long)
    task_state = torch.arange(total, device=dev) // repeats
    _sync(dev)
    t0 = time.time()
    for start in range(0, total, n):
        ids = torch.arange(start, min(start + n, total), device=dev)
        m = ids.numel()
        # pad the last wave with copies of its first task; their results are discarded
        src = torch.cat([task_state[ids], task_state[ids[:1]].expand(n - m)])
        wave_state = {k: v.to(dev)[src] for k, v in states.items()}
        obs = env.set_state(wave_state, reset_steps=reset_steps)
        g_r = torch.zeros(n, device=dev, dtype=torch.float64)
        g_c = torch.zeros(n, device=dev, dtype=torch.float64)
        length = torch.zeros(n, device=dev, dtype=torch.long)
        disc_r, disc_c = 1.0, 1.0
        horizon = env.num_steps if max_steps is None else max_steps
        for t in range(horizon):
            a = policy(obs, gen)
            alive = ~env.done
            obs, r, c, term, trunc, _ = env.step(a)
            g_r += disc_r * r.double()
            g_c += disc_c * c.double()
            length += alive.long()
            disc_r *= gamma_r
            disc_c *= gamma_c
            if t % 64 == 63 and bool(env.done.all()):
                break
        out_r[ids] = g_r[:m]
        out_c[ids] = g_c[:m]
        out_len[ids] = length[:m]
    _sync(dev)
    return MCResult(
        out_r.view(P, repeats).cpu(), out_c.view(P, repeats).cpu(), out_len.view(P, repeats).cpu(),
        time.time() - t0,
    )


def effective_horizon(gamma: float, tol: float) -> int:
    """Steps after which the discounted tail weight ``gamma**T / (1 - gamma)`` falls below tol."""
    return math.ceil(math.log(tol * (1 - gamma)) / math.log(gamma))
