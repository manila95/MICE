"""Utility for evaluating true vs. estimated value functions."""

from __future__ import annotations

import os

import numpy as np
import torch
from rich.progress import Progress

from omnisafe.utils.gae import calculate_adv_and_value_targets


def estimate_true_value(agent, env, cfgs, discount_r, discount_c, eval_episodes=100, epoch=None):
    """Estimate true V(s) vs. critic estimate by rolling out full episodes.

    Uses the provided (already-wrapped) environment directly so that observation
    and reward normalizers are identical to those seen during training.

    Two evaluation regimes:
    - Eval_s0: initial state of each episode — V(s_0) vs. G_0.
    - Eval_all: every visited state — V(s_t) vs. G_t (MC return from step t).
    """

    def _predict(obs):
        act, est_r, est_c, _ = agent.step(obs)
        return act, est_r, est_c

    return _rollout_and_report(
        predict=_predict,
        env=env,
        cfgs=cfgs,
        discount_r=discount_r,
        discount_c=discount_c,
        eval_episodes=eval_episodes,
        epoch=epoch,
        value_symbol='V',
    )


def estimate_true_q_value(
    agent,
    env,
    cfgs,
    discount_r,
    discount_c,
    eval_episodes=100,
    epoch=None,
    deterministic=False,
    extras: dict | None = None,
):
    """Off-policy counterpart of :func:`estimate_true_value` for Q-critics.

    Identical protocol -- roll the *current* policy out for whole episodes on the (already
    wrapped) training environment and compare the critic's prediction at each visited state
    against the Monte-Carlo return from that state -- except that the estimate is
    ``Q(s_t, a_t)`` for the action actually taken rather than ``V(s_t)``. That is the right
    pairing: the MC return is the return of the trajectory that follows ``a_t``, so it is an
    unbiased sample of ``Q^pi(s_t, a_t)``.

    Actions are sampled from the stochastic policy by default (``deterministic=False``),
    matching how transitions are generated during training; the MC return must come from the
    same policy the critic is being fit to.

    .. note::
        For SAC-style agents the reward critic is trained toward an *entropy-augmented*
        target, so ``Q_r`` estimates the soft return, whereas the MC return here is the plain
        discounted reward sum. The gap between the two is the discounted entropy term
        ``alpha * sum_t gamma^t H(pi(.|s_t))``, i.e. ``Eval_*/EstimationError_r`` carries a
        systematic offset of that size at nonzero ``alpha``. The correlations, and every cost
        statistic (the cost critic has no entropy bonus), are unaffected.
    """
    use_cost = cfgs.algo_cfgs.use_cost

    def _predict(obs):
        with torch.no_grad():
            act = agent.step(obs, deterministic=deterministic)
            q_r = list(agent.reward_critic(obs, act))
            # Twin critics: the min is what the actor loss and the TD target actually consume,
            # so it is the estimate worth calibrating.
            est_r = torch.min(torch.stack(q_r, dim=0), dim=0).values if len(q_r) > 1 else q_r[0]
            est_c = agent.cost_critic(obs, act)[0] if use_cost else torch.zeros_like(est_r)
        return act, est_r.reshape(-1), est_c.reshape(-1)

    return _rollout_and_report(
        predict=_predict,
        env=env,
        cfgs=cfgs,
        discount_r=discount_r,
        discount_c=discount_c,
        eval_episodes=eval_episodes,
        epoch=epoch,
        value_symbol='Q',
        extras=extras,
    )


def _rollout_and_report(  # pylint: disable=too-many-locals,too-many-statements
    predict,
    env,
    cfgs,
    discount_r,
    discount_c,
    eval_episodes,
    epoch,
    value_symbol,
    extras: dict | None = None,
):
    """Roll ``predict``'s policy out for ``eval_episodes`` episodes and log the calibration stats.

    ``predict(obs)`` returns ``(action, estimate_r, estimate_c)``, where the estimates are the
    critic's prediction for the state (V) or the state-action pair (Q) about to be stepped.
    """
    device = torch.device(cfgs.train_cfgs.device)
    num_envs = env.num_envs

    obs, _ = env.reset()
    act, cur_est_r, cur_est_c = predict(obs)

    # Per-env episode history: each entry is (est_r, est_c, reward, cost) at step t
    ep_history = [[] for _ in range(num_envs)]

    # s0 collected data
    s0_true_r, s0_true_c = [], []
    s0_est_r,  s0_est_c  = [], []
    # all-states collected data
    all_true_r, all_true_c = [], []
    all_est_r,  all_est_c  = [], []

    episodes_done = 0

    with Progress() as progress:
        task = progress.add_task('Evaluating value function...', total=eval_episodes)
        while episodes_done < eval_episodes:
            next_obs, r, c, terminated, truncated, _ = env.step(act)

            # ``.squeeze(-1)`` is unsafe here: when num_envs == 1 a (1,) or (1, 1) reward
            # collapses all the way to a 0-d scalar (there is no trailing size-1 feature dim to
            # remove, only the batch dim), breaking the per-env indexing below. ``.reshape``
            # instead pins the shape to exactly ``(num_envs,)`` regardless of whether the env
            # returns ``(num_envs,)`` or ``(num_envs, 1)``.
            r_sq = r.reshape(num_envs)
            c_sq = c.reshape(num_envs)

            # Record V(s_t), V_c(s_t), r_t, c_t BEFORE moving to next state
            for i in range(num_envs):
                ep_history[i].append((
                    cur_est_r[i].item(),
                    cur_est_c[i].item(),
                    r_sq[i].item(),
                    c_sq[i].item(),
                ))

            done = (terminated.bool() | truncated.bool()).reshape(num_envs)

            newly_done = 0
            for i in done.nonzero(as_tuple=False).flatten().tolist():
                if episodes_done < eval_episodes:
                    hist = ep_history[i]
                    T = len(hist)

                    # Backward scan: G_t = r_t + gamma * G_{t+1}
                    G_r, G_c = 0.0, 0.0
                    step_true_r = [0.0] * T
                    step_true_c = [0.0] * T
                    for t in range(T - 1, -1, -1):
                        G_r = hist[t][2] + discount_r * G_r
                        G_c = hist[t][3] + discount_c * G_c
                        step_true_r[t] = G_r
                        step_true_c[t] = G_c

                    # s0
                    s0_true_r.append(step_true_r[0])
                    s0_true_c.append(step_true_c[0])
                    s0_est_r.append(hist[0][0])
                    s0_est_c.append(hist[0][1])

                    # all states
                    for t in range(T):
                        all_true_r.append(step_true_r[t])
                        all_true_c.append(step_true_c[t])
                        all_est_r.append(hist[t][0])
                        all_est_c.append(hist[t][1])

                    episodes_done += 1
                    newly_done += 1

                ep_history[i] = []

            progress.update(task, advance=newly_done)

            obs = next_obs
            act, cur_est_r, cur_est_c = predict(obs)

    def _to_tensor(lst):
        return torch.tensor(lst, device=device, dtype=torch.float32)

    s0_true_r_t  = _to_tensor(s0_true_r)
    s0_true_c_t  = _to_tensor(s0_true_c)
    s0_est_r_t   = _to_tensor(s0_est_r)
    s0_est_c_t   = _to_tensor(s0_est_c)

    all_true_r_t = _to_tensor(all_true_r)
    all_true_c_t = _to_tensor(all_true_c)
    all_est_r_t  = _to_tensor(all_est_r)
    all_est_c_t  = _to_tensor(all_est_c)

    def _stats(true_t, est_t):
        error    = torch.mean(true_t - est_t)
        true_m   = torch.mean(true_t)
        est_m    = torch.mean(est_t)
        corr     = torch.corrcoef(torch.stack([true_t, est_t]))[0, 1]
        return error, true_m, est_m, corr

    s0_c_error,  s0_true_c_m,  s0_est_c_m,  s0_corr_c  = _stats(s0_true_c_t,  s0_est_c_t)
    s0_r_error,  s0_true_r_m,  s0_est_r_m,  s0_corr_r  = _stats(s0_true_r_t,  s0_est_r_t)
    all_c_error, all_true_c_m, all_est_c_m, all_corr_c = _stats(all_true_c_t, all_est_c_t)
    all_r_error, all_true_r_m, all_est_r_m, all_corr_r = _stats(all_true_r_t, all_est_r_t)

    if extras is not None:
        # Pearson (above) measures linear agreement and is pulled around by a few extreme
        # probes; Spearman measures only whether the critic ORDERS states correctly, which is
        # what an advantage actually depends on. A critic can rank perfectly while being
        # badly scaled, or be well scaled and rank poorly, so both are worth seeing.
        from omnisafe.utils.ceiling_core import _spearman  # noqa: PLC0415

        def _np(t):
            return t.detach().cpu().numpy()

        pairs = {
            'Eval_s0/Spearman_c':  (s0_true_c_t,  s0_est_c_t),
            'Eval_s0/Spearman_r':  (s0_true_r_t,  s0_est_r_t),
            'Eval_all/Spearman_c': (all_true_c_t, all_est_c_t),
            'Eval_all/Spearman_r': (all_true_r_t, all_est_r_t),
        }
        extras['stats'] = {k: float(_spearman(_np(a), _np(b))) for k, (a, b) in pairs.items()}
        # The per-probe arrays behind every scalar above, so a calibration or reliability
        # diagram can be rebuilt offline instead of only the aggregates surviving.
        extras['raw'] = {
            's0': {
                'true_c': _np(s0_true_c_t), 'est_c': _np(s0_est_c_t),
                'true_r': _np(s0_true_r_t), 'est_r': _np(s0_est_r_t),
            },
            'all': {
                'true_c': _np(all_true_c_t), 'est_c': _np(all_est_c_t),
                'true_r': _np(all_true_r_t), 'est_r': _np(all_est_r_t),
            },
            'num_probes_s0': int(s0_true_c_t.numel()),
            'num_probes_all': int(all_true_c_t.numel()),
        }

    # Opt-in local dump of the raw per-state (true, estimate) pairs behind the scatter plots
    # above, keyed by epoch. Independent of use_wandb -- offline analysis (e.g. reliability /
    # calibration diagrams binned across many epochs) needs the raw arrays, not just the wandb
    # scatter images and the aggregate corr/error scalars logged below.
    dump_dir = os.environ.get('MICE_VALUE_EVAL_DUMP_DIR')
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        np.savez(
            os.path.join(dump_dir, f'{value_symbol}_epoch_{(epoch or 0):04d}.npz'),
            s0_true_c=s0_true_c_t.cpu().numpy(),
            s0_est_c=s0_est_c_t.cpu().numpy(),
            s0_true_r=s0_true_r_t.cpu().numpy(),
            s0_est_r=s0_est_r_t.cpu().numpy(),
            all_true_c=all_true_c_t.cpu().numpy(),
            all_est_c=all_est_c_t.cpu().numpy(),
            all_true_r=all_true_r_t.cpu().numpy(),
            all_est_r=all_est_r_t.cpu().numpy(),
        )

    if cfgs.logger_cfgs.use_wandb:
        import matplotlib.pyplot as plt
        import wandb

        def _scatter_fig(true_vals, est_vals, label, color, title):
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.scatter(true_vals, est_vals, alpha=0.3, s=8, color=color)
            lo = min(true_vals.min(), est_vals.min())
            hi = max(true_vals.max(), est_vals.max())
            ax.plot([lo, hi], [lo, hi], 'r--', linewidth=1, label='ideal')
            ax.set_xlabel(f'True {label}')
            ax.set_ylabel(f'Estimated {label}')
            ax.set_title(title)
            ax.legend()
            plt.tight_layout()
            return fig

        s0_c_np  = s0_true_c_t.cpu().numpy();  s0_ec_np  = s0_est_c_t.cpu().numpy()
        s0_r_np  = s0_true_r_t.cpu().numpy();  s0_er_np  = s0_est_r_t.cpu().numpy()
        all_c_np = all_true_c_t.cpu().numpy(); all_ec_np = all_est_c_t.cpu().numpy()
        all_r_np = all_true_r_t.cpu().numpy(); all_er_np = all_est_r_t.cpu().numpy()

        word = 'Values' if value_symbol == 'V' else 'Q-Values'
        fig_s0_c   = _scatter_fig(s0_c_np,  s0_ec_np,  'C', 'steelblue',  f'C-{word}: True vs Estimated (s0)')
        fig_s0_r   = _scatter_fig(s0_r_np,  s0_er_np,  'R', 'darkorange', f'R-{word}: True vs Estimated (s0)')
        fig_all_c  = _scatter_fig(all_c_np, all_ec_np, 'C', 'steelblue',  f'C-{word}: True vs Estimated (all states)')
        fig_all_r  = _scatter_fig(all_r_np, all_er_np, 'R', 'darkorange', f'R-{word}: True vs Estimated (all states)')

        wandb.log({
            # Scatter plots
            'scatter/s0_c_values':  wandb.Image(fig_s0_c),
            'scatter/s0_r_values':  wandb.Image(fig_s0_r),
            'scatter/all_c_values': wandb.Image(fig_all_c),
            'scatter/all_r_values': wandb.Image(fig_all_r),
            # Eval_s0 stats
            'Eval_s0/Correlation_c':      s0_corr_c.item(),
            'Eval_s0/Correlation_r':      s0_corr_r.item(),
            'Eval_s0/EstimationError_c':  s0_c_error.item(),
            'Eval_s0/true_value_c':       s0_true_c_m.item(),
            'Eval_s0/estimate_value_c':   s0_est_c_m.item(),
            'Eval_s0/EstimationError_r':  s0_r_error.item(),
            'Eval_s0/true_value_r':       s0_true_r_m.item(),
            'Eval_s0/estimate_value_r':   s0_est_r_m.item(),
            # Eval_all stats
            'Eval_all/Correlation_c':     all_corr_c.item(),
            'Eval_all/Correlation_r':     all_corr_r.item(),
            'Eval_all/EstimationError_c': all_c_error.item(),
            'Eval_all/true_value_c':      all_true_c_m.item(),
            'Eval_all/estimate_value_c':  all_est_c_m.item(),
            'Eval_all/EstimationError_r': all_r_error.item(),
            'Eval_all/true_value_r':      all_true_r_m.item(),
            'Eval_all/estimate_value_r':  all_est_r_m.item(),
        }, step=epoch)

        plt.close(fig_s0_c)
        plt.close(fig_s0_r)
        plt.close(fig_all_c)
        plt.close(fig_all_r)

    return (
        s0_c_error,  s0_true_c_m,  s0_est_c_m,  s0_corr_c,
        s0_r_error,  s0_true_r_m,  s0_est_r_m,  s0_corr_r,
        all_c_error, all_true_c_m, all_est_c_m, all_corr_c,
        all_r_error, all_true_r_m, all_est_r_m, all_corr_r,
    )


def make_q_predict(agent):
    """The ``predict(obs) -> (action, Q_r, Q_c)`` closure that scores a **Q** critic.

    Shared so the CPU study (:func:`estimate_true_q_value_same_state_mc`) and the GPU one
    (:meth:`omnisafe.utils.gpu_value_eval.GPUValueStudies.s0_study`) cannot drift apart: the two
    are meant to produce comparable numbers, which they only do if the prediction being scored is
    computed the same way -- same twin-critic reduction, same cost-ensemble reduction, same
    stochastic action draw.

    Args:
        agent: Actor-critic exposing ``actor.predict``, ``reward_critic`` and ``cost_critic``.

    Returns:
        A callable taking a batch of observations and returning ``(action, Q_r, Q_c)``.
    """
    q_of = make_q_eval(agent)

    def _predict(obs):
        with torch.no_grad():
            act = agent.actor.predict(obs, deterministic=False)
        q_r, q_c = q_of(obs, act)
        return act, q_r, q_c

    return _predict


def make_q_eval(agent):
    """The ``q_of(obs, act) -> (Q_r, Q_c)`` closure for a GIVEN action.

    The reduction :func:`make_q_predict` scores (min over the twin reward critics, max over a
    cost ensemble) without drawing the action, for studies that evaluate a logged action -- the
    on-policy (s, a) study scores ``Q(s, a)`` for the action the behaviour policy actually took.
    :func:`make_q_predict` is built on this, so the two cannot reduce the ensembles differently.

    Args:
        agent: Actor-critic exposing ``reward_critic`` and ``cost_critic``.

    Returns:
        A callable taking a batch of observations and actions and returning ``(Q_r, Q_c)``.
    """
    def _q_of(obs, act):
        with torch.no_grad():
            q_r = torch.min(torch.stack(agent.reward_critic(obs, act), dim=0), dim=0).values
            raw_c = agent.cost_critic(obs, act)
            # Cost ensembles are combined toward the high end; with one member this is it.
            q_c = torch.stack(raw_c, dim=0).max(dim=0).values if len(raw_c) > 1 else raw_c[0]
        return q_r, q_c

    return _q_of


def estimate_true_q_value_same_state_mc(agent, env, cfgs, **kwargs):
    r"""Same-layout Monte-Carlo study for a **Q** critic.

    :func:`estimate_true_value_same_state_mc` fixes a state, reproduces it exactly by resetting
    with the same seed, and re-rolls the stochastic policy out from it ``mc_repeats`` times, so
    the reference is a sample mean with a known variance rather than one noisy draw. That is
    the whole reason it exists, and none of it is specific to the critic being a V critic.

    The only difference here is where the prediction comes from. A V critic reports
    :math:`V(s_0)` with no action involved; a Q critic reports :math:`Q(s_0, a_0)` for the
    action actually taken, so the action has to be drawn first and the pairing is between that
    action's value and the return of the trajectory that follows it.

    Args:
        agent: Actor-critic exposing ``actor.predict``, ``reward_critic`` and ``cost_critic``.
        env: The evaluation environment, as the V version takes it.
        cfgs: Run config; only ``train_cfgs.device`` is read here.
        **kwargs: Forwarded verbatim -- ``probe_seeds``, ``mc_repeats``, ``return_raw`` and
            the rest behave exactly as they do for the V version.

    Returns:
        Whatever :func:`estimate_true_value_same_state_mc` returns for these arguments.
    """
    return estimate_true_value_same_state_mc(
        agent=agent, env=env, cfgs=cfgs, predict=make_q_predict(agent),
        average_pred_over_repeats=True, **kwargs
    )


def _find_obs_normalizer(env):
    """Walk an env's wrapper chain (outermost first) for its ``ObsNormalize`` instance, if any.

    ``Wrapper.__getattr__`` only forwards non-underscore names (see ``omnisafe.envs.core.Wrapper``),
    so an outer wrapper (``ActionScale``, ``Unsqueeze``, ...) can't reach an inner
    ``ObsNormalize``'s ``_obs_normalizer`` through attribute delegation alone -- this walks the
    ``._env`` chain explicitly instead. Returns ``None`` if no ``ObsNormalize`` wrapper is present
    (``algo_cfgs.obs_normalize=False``), in which case there is nothing to sync.
    """
    # Local import: value_eval.py must not import omnisafe.envs.wrapper at module load time (it
    # would create a circular import, since that module's callers import from here too).
    from omnisafe.envs.wrapper import ObsNormalize  # noqa: PLC0415

    while True:
        if isinstance(env, ObsNormalize):
            return env._obs_normalizer  # noqa: SLF001
        inner = getattr(env, '_env', None)
        if inner is None:
            return None
        env = inner


def sync_obs_normalizer(target_env, source_env) -> None:
    """Copy ``source_env``'s ``ObsNormalize`` running statistics into ``target_env``'s.

    A no-op if either env has no ``ObsNormalize`` wrapper (``algo_cfgs.obs_normalize=False``).
    Used to snapshot a dedicated eval-only env's normalizer from the live training env's current
    statistics before probing with it -- see ``estimate_true_value_same_state_mc``'s
    ``sync_normalizer_from`` and the on-policy intermediate-state study's collection env, which
    both need the critic's inputs to be processed exactly as they would be during real training,
    without the dedicated env's own normalizer (typically built with ``update_stats=False``, see
    ``omnisafe.envs.wrapper.ObsNormalize``) needing to independently accumulate its own history to
    get there.
    """
    target_norm = _find_obs_normalizer(target_env)
    source_norm = _find_obs_normalizer(source_env)
    if target_norm is not None and source_norm is not None:
        target_norm.load_state_dict(source_norm.state_dict())


def _rollout_target(
    r_seq,
    v_seq_incl_boot,
    terminated,
    lam,
    gamma,
    advantage_estimator,
    logp_seq=None,
):
    r"""The training-style regression target for one already-completed rollout.

    Runs the *exact same* GAE/plain/vtrace/etc. formula (:func:`omnisafe.utils.gae.
    calculate_adv_and_value_targets`) the training buffer uses on its own on-policy trajectories
    -- applied here to a probe rollout's own reward/value sequence -- and returns the target at
    that rollout's own first timestep (index 0), which is the value the current policy/critic
    combination would actually have been trained to predict for that starting state, had this
    rollout been part of a training batch.

    Mirrors ``OnPolicyAdapter.rollout``'s bootstrap convention exactly (see
    ``omnisafe.utils.gae``'s docstring): 0 if the rollout ended in a true terminal, otherwise the
    critic's own value at the final observation, appended as both the last "value" *and* the last
    "reward" entry (the latter so rewards-to-go-style targets fold the bootstrap in the same way
    GAE's ``values[1:]`` does).

    Args:
        r_seq: ``(T,)`` per-step reward (or cost) sequence for this one rollout.
        v_seq_incl_boot: ``(T+1,)`` per-step critic values *including* the bootstrap value as the
            final entry (already zeroed by the caller for terminated rollouts).
        terminated: Whether this rollout ended in a true terminal (vs. a horizon truncation) --
            only used to decide whether the appended bootstrap "reward" should be 0 or the
            bootstrap value itself (it's always the same value already in ``v_seq_incl_boot[-1]``
            either way, this only controls the pseudo-reward, matching ``finish_path``'s
            ``rewards = torch.cat([..., last_value_r])`` regardless of terminated/truncated --
              the bootstrap value is 0 for a true terminal, so the appended pseudo-reward is 0
              too automatically; kept as an explicit arg for clarity at call sites, not because
              the formula branches on it).
        lam: GAE lambda for this stream.
        gamma: Discount factor for this stream.
        advantage_estimator: ``algo_cfgs.adv_estimation_method`` / ``cost_adv_estimation_method``.
        logp_seq: ``(T,)`` log-probabilities, only read under ``advantage_estimator == 'vtrace'``.

    Returns:
        The scalar target value at this rollout's first timestep.
    """
    del terminated  # see docstring -- already folded into v_seq_incl_boot[-1]
    rewards = torch.cat([r_seq, v_seq_incl_boot[-1:]])
    action_probs = logp_seq.exp() if advantage_estimator == 'vtrace' else None
    _, target = calculate_adv_and_value_targets(
        values=v_seq_incl_boot,
        rewards=rewards,
        lam=lam,
        gamma=gamma,
        advantage_estimator=advantage_estimator,
        action_probs=action_probs,
        behavior_action_probs=action_probs,
    )
    return target[0].item()


def _effective_rollout_horizon(
    nominal_horizon: int,
    discount_r: float,
    discount_c: float,
    bootstrap_threshold: float | None,
) -> int:
    r"""How many steps a same-state MC rollout actually needs to run, given how fast the discount
    decays.

    The tail past step :math:`t` contributes at most a factor of :math:`\gamma^t` of its own scale
    to the discounted return -- for ``gamma=0.99``, that's already down to ~0.66% by ``t=500`` and
    ~0.09% by ``t=700``. Simulating all the way to ``nominal_horizon`` (900-1000 steps for the
    positions this codebase studies) to capture a shrinking fraction of a percent of the answer is
    wasted compute; this instead finds the smallest ``t <= nominal_horizon`` such that BOTH
    streams' residual weight is already below ``bootstrap_threshold``, so the rollout can stop
    there and bootstrap the tail with the critic's own (already-computed every step) value
    estimate at that point -- exactly the same 0-if-terminated/critic-otherwise convention already
    used for a rollout's *natural* end (see the callers' ``is_terminated`` handling), just reached
    early on purpose instead of by the env's own time limit.

    Uses ``max(discount_r, discount_c)`` (whichever decays slower) so the returned horizon is
    conservative for both streams at once, not just whichever happens to be smaller.

    This trades a small, bounded, quantifiable bias for wall-clock: the substituted quantity is
    the critic's own value estimate -- exactly what these functions exist to independently
    validate -- so a nonzero ``bootstrap_threshold`` means the resulting "true" MC value is no
    longer bias-free ground truth, just approximately so, to within `bootstrap_threshold` of the
    terminal value's own scale. ``bootstrap_threshold=None`` (the default everywhere this is
    called) preserves the exact prior behavior -- full ``nominal_horizon``, zero approximation.

    Args:
        nominal_horizon: The horizon that would be used with no truncation -- ``max_episode_steps``
            for every caller (both :func:`estimate_true_value_same_state_mc`'s ``s0`` probes and
            :func:`estimate_value_from_snapshots`'s restored intermediate-state probes, since the
            latter are now scored with the same full fresh-start budget as ``s0``, not a
            position-dependent "steps remaining" value).
        discount_r: Reward discount factor.
        discount_c: Cost discount factor.
        bootstrap_threshold: Target residual discount weight (e.g. ``0.01`` = stop once both
            streams' remaining contribution is below 1% of the bootstrapped value's own scale).
            ``None`` or ``<= 0`` disables truncation entirely (returns ``nominal_horizon``
            unchanged).

    Returns:
        The horizon to actually roll out to, in ``[1, nominal_horizon]``.
    """
    if not bootstrap_threshold or bootstrap_threshold <= 0:
        return nominal_horizon
    gamma_max = max(discount_r, discount_c)
    if gamma_max <= 0:
        return nominal_horizon
    if gamma_max >= 1:
        # Undiscounted (or discount > 1, degenerate) -- the tail never shrinks, so there is no
        # valid truncation point; fall back to the untruncated horizon rather than silently
        # returning something arbitrary.
        return nominal_horizon
    # gamma_max ** t <= threshold  <=>  t >= log(threshold) / log(gamma_max) (log(gamma_max) < 0)
    import math  # noqa: PLC0415 -- only needed on this (opt-in, off by default) code path

    needed = math.ceil(math.log(bootstrap_threshold) / math.log(gamma_max))
    return max(1, min(nominal_horizon, needed))


def estimate_true_value_same_state_mc(
    agent,
    env,
    cfgs,
    discount_r,
    discount_c,
    probe_seeds,
    mc_repeats=5,
    epoch=None,
    sync_normalizer_from=None,
    max_episode_steps=None,
    return_raw=False,
    bootstrap_threshold=None,
    tail_mode=None,
    average_pred_over_repeats=False,
    predict=None,
):
    r"""Compare the critic's V(s0) against a genuine same-layout Monte-Carlo estimate.

    ``estimate_true_value`` above scores the critic against one MC sample per visited state --
    each state is seen once, under whatever action the current policy happened to sample there,
    so its "true" return is a single noisy draw, not an estimate with a known variance. This
    function instead fixes a state (a Safety-Gymnasium *layout*, reproduced exactly by resetting
    with the same seed -- procedural generation is deterministic in the seed) and re-rolls the
    current *stochastic* policy out from it ``mc_repeats`` times, so the resulting sample mean is
    a genuine Monte-Carlo estimate of :math:`V^\pi(s_0)` / :math:`V_c^\pi(s_0)` with a directly
    measurable sample variance -- the closest thing to an oracle this codebase can produce without
    an analytic model of the environment.

    ``env`` may be vectorized (``num_envs = N > 1``): the same-layout requirement only constrains
    *one env instance* per probe (each repeat needs a clean, uninterrupted ``reset(seed=X)`` ->
    rollout on the *same* underlying env slot), not the whole call to run on a single env. With
    N > 1, the ``len(probe_seeds) * mc_repeats`` independent rollouts are packed into
    ``ceil(total / N)`` waves of N concurrent (subprocess-parallel, since
    ``safety_gymnasium.vector.make`` defaults to ``asynchronous=True``) rollouts instead of
    running one at a time -- close to an N-x speedup on what was the dominant cost of the whole
    training loop. Pass a dedicated eval env (see ``sync_normalizer_from``) built via
    ``omnisafe.envs.core.make(..., num_envs=N)`` with the same wrapper recipe as training
    (``TimeLimit``/``AutoReset``/``ObsNormalize``/``ActionScale``, plus ``Unsqueeze`` only when
    N == 1) -- training itself does not need to give up its own vectorization for this.

    Assumes every probe episode reaches ``done`` at exactly ``max_episode_steps`` (uniformly
    across the whole vectorized batch) -- true for Safety-Gymnasium's Goal/Push/etc. tasks, which
    only end via the time limit and never terminate early (verified empirically: ``Metrics/EpLen``
    is exactly ``max_episode_steps`` in every logged epoch of every run in this codebase). This
    lets the rollout loop below always run for exactly ``max_episode_steps`` steps rather than
    tracking a per-slot done mask, which keeps the vectorized loop simple; it is checked with an
    assertion after each wave, so a future environment that terminates early would fail loudly
    here instead of silently producing wrong (early-terminated-episode-truncated) returns -- such
    an environment would need a done mask added to freeze each slot's accumulation independently.

    Args:
        agent: The actor-critic; must expose ``step(obs) -> (action, value_r, value_c, log_prob)``.
        env: An already-wrapped environment (any ``num_envs >= 1``) to roll the probes out in.
            May be a dedicated eval env (see ``sync_normalizer_from``) or the training env itself.
        cfgs: The resolved algorithm config.
        discount_r (float): Reward discount factor.
        discount_c (float): Cost discount factor.
        probe_seeds (list of int): The fixed set of layouts (env reset seeds) to probe. Held
            constant across calls so the same states are re-evaluated at every eval epoch.
        mc_repeats (int): Number of independent same-layout rollouts averaged per probe seed.
            Defaults to 5 -- a deliberately modest budget: this routine is
            ``len(probe_seeds) * mc_repeats`` full episodes *per call*, so the cost scales
            directly with this number (before accounting for the ``env.num_envs``-way speedup).
        epoch (int or None): Current epoch, for logging only.
        sync_normalizer_from: Optional live env (e.g. the training env) whose ``ObsNormalize``
            running statistics are copied into ``env``'s ``ObsNormalize`` (via
            :func:`_find_obs_normalizer` and a ``state_dict`` copy) before probing. A no-op if
            either env has no ``ObsNormalize`` wrapper (``algo_cfgs.obs_normalize=False``).
            ``None`` (the default) skips syncing -- appropriate only if ``env`` already *is* the
            live training env, or normalization is off.
        max_episode_steps (int or None): Episode horizon to roll every probe out for. Required
            when ``env.num_envs > 1`` (a vectorized ``AsyncVectorEnv`` has no ``.spec`` to read
            this off directly -- the caller must supply it, e.g. from a disposable single-env
            instance). Optional when ``env.num_envs == 1``, where it defaults to
            ``env.max_episode_steps``.
        return_raw (bool): If True, also return the per-probe arrays the aggregate stats were
            computed from (predictions, MC-mean returns, per-repeat variances) -- e.g. for
            pickling alongside the aggregates for later offline analysis, or for scatter plots
            (each probe is one point). Defaults to False (the original, stats-dict-only return).
        bootstrap_threshold (float or None): If set, roll each probe out only until both streams'
            discounted tail contribution drops below this fraction (see
            :func:`_effective_rollout_horizon`), bootstrapping the remainder with the critic's own
            value there instead of continuing to simulate. Trades a small, bounded bias (the
            substituted quantity is exactly what this function exists to validate) for wall-clock
            -- e.g. ``0.01`` with ``gamma=0.99`` cuts ``max_episode_steps=1000`` down to ~460
            steps. ``None`` (default) preserves the exact original full-horizon behavior.
        tail_mode (str or None): What to do with the tail once ``bootstrap_threshold``
            truncates the rollout -- ``'drop'`` stops accumulating (the value stays a
            simulation-only quantity, low by at most the threshold), ``'bootstrap'`` fills it
            in with the critic's own
            value. ``False`` (default) keeps the MC "true" return strictly simulation-only: it is
            then a genuine sample of the discounted return, with the properties the real return
            has -- in particular a cost return is non-negative whenever the per-step cost is,
            which a critic-bootstrapped one is not (an untrained ``V_c`` predicts negative values
            and those flow straight into the "ground truth"). ``True`` restores the older
            behaviour and is only usable together with ``bootstrap_threshold``; the two are
            checked for consistency, since truncating *without* bootstrapping would drop the tail
            rather than estimate it.

    Returns:
        A dict of aggregate statistics over the ``len(probe_seeds)`` probes: for each of
        ``r`` (reward) and ``c`` (cost), ``EstimationError_{r,c}`` (mean of MC estimate minus
        critic prediction), ``Correlation_{r,c}`` (Pearson correlation between the
        ``len(probe_seeds)`` critic predictions and MC-mean estimates), and ``MeanVar_{r,c}``
        (the sample variance of the ``mc_repeats`` returns at each probe, averaged over probes --
        how noisy the MC "oracle" itself is at this point in training). If ``return_raw``, a
        ``(stats, raw)`` tuple instead, where ``raw`` is a dict with ``probe_seeds`` and, for each
        of ``r``/``c``: ``pred`` (critic's V(s) at each probe), ``mc_mean`` (MC-estimated true
        value at each probe), ``mc_var`` (MC sample variance at each probe) -- all
        ``len(probe_seeds)``-length lists, in ``probe_seeds`` order.
    """
    if sync_normalizer_from is not None:
        sync_obs_normalizer(env, sync_normalizer_from)
    device = torch.device(cfgs.train_cfgs.device)

    n_envs = env.num_envs
    if max_episode_steps is None:
        assert n_envs == 1, (
            'max_episode_steps must be passed explicitly when env.num_envs > 1 (a vectorized '
            'env has no .spec to read it off).'
        )
        max_episode_steps = env.max_episode_steps
    assert max_episode_steps and max_episode_steps > 0
    # See _effective_rollout_horizon's docstring -- horizon <= max_episode_steps always;
    # strictly less only when bootstrap_threshold is set, in which case the tail past `horizon`
    # is bootstrapped with the critic's own value instead of simulated.
    horizon = _effective_rollout_horizon(max_episode_steps, discount_r, discount_c, bootstrap_threshold)
    bootstrap_tail = tail_mode == 'bootstrap'
    if horizon < max_episode_steps and tail_mode not in ('bootstrap', 'drop'):
        raise ValueError(
            'estimate_true_value_same_state_mc: bootstrap_threshold truncates the rollout at '
            f'{horizon} of {max_episode_steps} steps, so the tail must be handled explicitly. '
            "Set tail_mode='drop' (stop accumulating; the value is the exact truncated "
            'discounted sum, low by at most bootstrap_threshold of its own scale, and still a '
            "simulation-only quantity) or tail_mode='bootstrap' (estimate the tail with the "
            "critic's own value -- note that is the quantity these studies exist to validate, "
            'and an untrained V_c makes cost returns negative). bootstrap_threshold=None keeps '
            'the full horizon with no approximation.',
        )

    # Which advantage estimator/lambda each stream's target should mirror -- the same config
    # training itself reads (cost null-falls-back to reward's, same convention as
    # cost_gamma/critic_norm_coef_cost/etc. elsewhere in this codebase).
    adv_estimator_r = getattr(cfgs.algo_cfgs, 'adv_estimation_method', 'gae')
    adv_estimator_c = getattr(cfgs.algo_cfgs, 'cost_adv_estimation_method', None) or adv_estimator_r
    lam_r = getattr(cfgs.algo_cfgs, 'lam', 0.95)
    lam_c = getattr(cfgs.algo_cfgs, 'lam_c', lam_r)
    penalty_coef = getattr(cfgs.algo_cfgs, 'penalty_coef', 0.0)

    # Flat task list, mc_repeats consecutive entries per probe seed -- waves below cut across
    # this list without regard to seed boundaries; the seed-grouping happens afterward, purely
    # by array-index arithmetic, so it doesn't matter which wave a given repeat lands in.
    tasks = [seed for seed in probe_seeds for _ in range(mc_repeats)]
    n_tasks = len(tasks)
    pred_r_of: list[float | None] = [None] * n_tasks
    pred_c_of: list[float | None] = [None] * n_tasks
    # s0/a0 for each task -- the probe's starting observation and the action the current
    # stochastic policy actually sampled there, captured once per repeat (not just per probe,
    # unlike pred_r_of/pred_c_of: a0 genuinely varies repeat-to-repeat since the policy is
    # stochastic, and more independent (s0, a0, return) samples means a lower-variance gradient
    # estimate downstream -- see compute_gradient_alignment). Needed to reconstruct
    # grad_theta log pi(a0|s0) later; storing the tensors themselves (not just floats) since a
    # score-function gradient needs autograd through the actor, not a rebuilt Normal/Categorical
    # from summary statistics.
    obs_of: list[torch.Tensor | None] = [None] * n_tasks
    act_of: list[torch.Tensor | None] = [None] * n_tasks
    ret_r_of: list[float] = [0.0] * n_tasks
    ret_c_of: list[float] = [0.0] * n_tasks
    target_r_of: list[float] = [0.0] * n_tasks
    target_c_of: list[float] = [0.0] * n_tasks

    n_waves = (n_tasks + n_envs - 1) // n_envs
    for w in range(n_waves):
        start = w * n_envs
        wave_task_idxs = list(range(start, min(start + n_envs, n_tasks)))
        wave_size = len(wave_task_idxs)
        wave_seeds = [tasks[i] for i in wave_task_idxs]
        if wave_size < n_envs:
            # Last, partial wave: pad with a repeated seed so every env slot still gets a valid
            # reset -- the padding slots' results are simply never read back out below.
            wave_seeds += [wave_seeds[0]] * (n_envs - wave_size)

        obs, _ = env.reset(seed=wave_seeds if n_envs > 1 else wave_seeds[0])
        # ``predict`` lets a Q critic be scored by this same protocol: an actor-critic with
        # V critics reads the value straight off ``agent.step``, while a Q critic needs the
        # action first and then ``Q(s0, a0)``. Everything downstream -- the same-layout
        # resets, the repeated rollouts, the discounting -- is identical either way.
        if predict is None:
            act, value_r, value_c, log_prob = agent.step(obs)
        else:
            act, value_r, value_c = predict(obs)
            log_prob = None
        # V(s0) is deterministic given s0 (no action taken yet), so it only needs computing once
        # per rollout -- cheap regardless (one batched NN forward pass vs. hundreds of env steps).
        pred_r_batch = value_r.reshape(-1).detach().cpu().numpy()
        pred_c_batch = value_c.reshape(-1).detach().cpu().numpy()
        # s0/a0 capture for compute_gradient_alignment -- must happen here, before the per-step
        # loop below overwrites obs/act with later timesteps.
        obs_s0_cpu = obs.detach().cpu().clone()
        act_a0_cpu = act.detach().cpu().clone()

        # Per-step sequences, needed (in addition to the running discounted sum below, which is
        # all the *true* MC estimate needs) to compute the training-style target after the
        # rollout -- see _rollout_target. Row `horizon` is the bootstrap slot, filled in after the
        # loop -- either the env's own final obs (horizon == max_episode_steps, no truncation) or
        # the early-stop point (horizon < max_episode_steps, bootstrap_threshold truncation).
        r_seq = np.zeros((horizon + 1, n_envs), dtype=np.float64)
        c_seq = np.zeros((horizon + 1, n_envs), dtype=np.float64)
        v_r_seq = np.zeros((horizon + 1, n_envs), dtype=np.float64)
        v_c_seq = np.zeros((horizon + 1, n_envs), dtype=np.float64)
        logp_seq = np.zeros((horizon, n_envs), dtype=np.float64)
        v_r_seq[0] = pred_r_batch
        v_c_seq[0] = pred_c_batch

        g_r = np.zeros(n_envs, dtype=np.float64)
        g_c = np.zeros(n_envs, dtype=np.float64)
        disc_r, disc_c = 1.0, 1.0
        terminated = truncated = None
        for t in range(horizon):
            obs, r, c, terminated, truncated, _ = env.step(act)
            r_np = r.reshape(-1).detach().cpu().numpy()
            c_np = c.reshape(-1).detach().cpu().numpy()
            r_seq[t] = r_np
            c_seq[t] = c_np
            g_r += disc_r * r_np
            g_c += disc_c * c_np
            disc_r *= discount_r
            disc_c *= discount_c
            if t < horizon - 1:
                if predict is None:
                    act, value_r, value_c, log_prob = agent.step(obs)
                else:
                    act, value_r, value_c = predict(obs)
                    # A Q critic's predict gives no log-prob. It is only read by the
                    # training-style target, whose entropy term has no counterpart here, so
                    # leaving it at zero keeps that target comparable across the sequence
                    # rather than silently mixing in a value that was never computed.
                    log_prob = torch.zeros_like(value_r)
                v_r_seq[t + 1] = value_r.reshape(-1).detach().cpu().numpy()
                v_c_seq[t + 1] = value_c.reshape(-1).detach().cpu().numpy()
                logp_seq[t] = log_prob.reshape(-1).detach().cpu().numpy()

        if horizon == max_episode_steps:
            # No truncation this call -- every probe must have reached the env's own time limit,
            # exactly as before bootstrap_threshold existed. Still enforced here (not just when
            # bootstrap_threshold is set) so an environment that terminates early keeps failing
            # loudly instead of silently producing wrong returns -- see the docstring.
            done_at_end = terminated.reshape(-1).bool() | truncated.reshape(-1).bool()
            if not bool(done_at_end.all()):
                raise RuntimeError(
                    'estimate_true_value_same_state_mc: not every probe reached done at '
                    f'max_episode_steps={max_episode_steps} (got done={done_at_end.tolist()}). '
                    'This function assumes homogeneous, fixed-length episodes across the '
                    "vectorized batch (see docstring) -- this environment doesn't satisfy that "
                    'and needs a per-slot done mask added instead.',
                )
            is_terminated = terminated.reshape(-1).bool().detach().cpu().numpy()
        else:
            # Deliberately stopped short of the env's own time limit (bootstrap_threshold
            # truncation) -- every slot is by construction still mid-episode (Safety-Gymnasium's
            # Goal/Push/etc. tasks never terminate early, see docstring), so bootstrap
            # unconditionally with the critic's value rather than checking terminated/truncated
            # flags that don't mean "done" here.
            is_terminated = np.zeros(n_envs, dtype=bool)

        # Bootstrap value at the final observation -- 0 for a true terminal, the critic's own
        # prediction there otherwise -- mirroring OnPolicyAdapter.rollout's last_value_r/c
        # construction exactly (see omnisafe.utils.gae's docstring). Queried for every slot
        # uniformly (cheap: one more batched forward pass) rather than branching per-env; the
        # terminated slots' values are simply zeroed out afterward.
        if predict is None:
            _, boot_value_r, boot_value_c, _ = agent.step(obs)
        else:
            _, boot_value_r, boot_value_c = predict(obs)
        boot_r = np.where(is_terminated, 0.0, boot_value_r.reshape(-1).detach().cpu().numpy())
        boot_c = np.where(is_terminated, 0.0, boot_value_c.reshape(-1).detach().cpu().numpy())
        v_r_seq[horizon] = boot_r
        v_c_seq[horizon] = boot_c
        if horizon < max_episode_steps and bootstrap_tail:
            # Only reachable with bootstrap_tail=True (see this function's docstring): the MC
            # "true" return is otherwise kept strictly simulation-only, so it stays a genuine
            # sample of the return and can never inherit a critic artifact -- most visibly, a
            # negative discounted cost-to-go, which is impossible for a non-negative cost signal
            # but is exactly what an untrained V_c contributes here.
            # disc_r/disc_c already equal discount**horizon at this point.
            g_r += disc_r * boot_r
            g_c += disc_c * boot_c

        for local_i, task_idx in enumerate(wave_task_idxs):
            pred_r_of[task_idx] = float(pred_r_batch[local_i])
            pred_c_of[task_idx] = float(pred_c_batch[local_i])
            obs_of[task_idx] = obs_s0_cpu[local_i].clone()
            act_of[task_idx] = act_a0_cpu[local_i].clone()
            ret_r_of[task_idx] = float(g_r[local_i])
            ret_c_of[task_idx] = float(g_c[local_i])

            r_this = torch.from_numpy(r_seq[:horizon, local_i]).float()
            c_this = torch.from_numpy(c_seq[:horizon, local_i]).float()
            v_r_this = torch.from_numpy(v_r_seq[:, local_i]).float()
            v_c_this = torch.from_numpy(v_c_seq[:, local_i]).float()
            logp_this = torch.from_numpy(logp_seq[:, local_i]).float()
            # Mirrors finish_path's `rewards -= penalty_coefficient * costs` -- an intrinsic-cost
            # penalty folded into the reward stream's target only; a no-op at the (default) 0.0.
            r_this_penalized = r_this - penalty_coef * c_this
            target_r_of[task_idx] = _rollout_target(
                r_this_penalized, v_r_this, bool(is_terminated[local_i]), lam_r, discount_r,
                adv_estimator_r, logp_seq=logp_this,
            )
            target_c_of[task_idx] = _rollout_target(
                c_this, v_c_this, bool(is_terminated[local_i]), lam_c, discount_c,
                adv_estimator_c, logp_seq=logp_this,
            )

    pred_r_list: list[float] = []
    pred_c_list: list[float] = []
    mc_mean_r_list: list[float] = []
    mc_mean_c_list: list[float] = []
    mc_var_r_list: list[float] = []
    mc_var_c_list: list[float] = []
    target_r_list: list[float] = []
    target_c_list: list[float] = []
    # Per-repeat raw values (mc_repeats-length list per probe), not just their mean/var --
    # needed for anything downstream that wants the actual repeat-to-repeat distribution (a
    # variance-distribution plot, a bootstrap CI, etc.), which mc_mean/mc_var alone can't
    # reconstruct (they're already a lossy reduction of exactly this).
    returns_r_list: list[list[float]] = []
    returns_c_list: list[list[float]] = []
    target_repeats_r_list: list[list[float]] = []
    target_repeats_c_list: list[list[float]] = []
    # s0/a0 per repeat (mc_repeats-length list of tensors per probe) -- unlike pred_list, which
    # only reads idxs[0] since V(s0) doesn't depend on the repeat, every repeat's own (s0, a0)
    # pair is kept here: a0 is a fresh stochastic-policy sample each repeat, so each one is an
    # independent (s0, a0, return) triple usable by compute_gradient_alignment -- discarding all
    # but the first would throw away most of the available gradient-estimation samples.
    obs_list: list[list[torch.Tensor]] = []
    act_list: list[list[torch.Tensor]] = []
    # Per-repeat predictions, so a Q critic's per-action pairing survives the averaging above.
    pred_repeats_r_list: list[list[float]] = []
    pred_repeats_c_list: list[list[float]] = []
    idx = 0
    for _seed in probe_seeds:
        idxs = range(idx, idx + mc_repeats)
        idx += mc_repeats
        if average_pred_over_repeats:
            # Q(s0, a0) is NOT constant across a probe's repeats: a0 is resampled from the
            # stochastic policy each time, so taking idxs[0] would compare the value of ONE
            # sampled action against a return averaged over ten trajectories that each began
            # with a DIFFERENT action -- a Q on the left, a V on the right. Averaging the
            # predictions makes both sides estimate the same quantity, E_a[Q(s0,a)] = V(s0),
            # and the per-repeat predictions are still kept in the raw bundle so the
            # per-action pairing can be recovered offline.
            pred_r_list.append(float(np.mean([pred_r_of[i] for i in idxs])))
            pred_c_list.append(float(np.mean([pred_c_of[i] for i in idxs])))
        else:
            # V(s0) does not depend on the action, so every repeat computed the same number.
            pred_r_list.append(pred_r_of[idxs[0]])
            pred_c_list.append(pred_c_of[idxs[0]])
        obs_list.append([obs_of[i] for i in idxs])
        act_list.append([act_of[i] for i in idxs])
        returns_r = [ret_r_of[i] for i in idxs]
        returns_c = [ret_c_of[i] for i in idxs]
        pred_repeats_r_list.append([pred_r_of[i] for i in idxs])
        pred_repeats_c_list.append([pred_c_of[i] for i in idxs])
        mc_mean_r_list.append(float(np.mean(returns_r)))
        mc_mean_c_list.append(float(np.mean(returns_c)))
        mc_var_r_list.append(float(np.var(returns_r)))
        mc_var_c_list.append(float(np.var(returns_c)))
        returns_r_list.append(returns_r)
        returns_c_list.append(returns_c)
        # Averaged across the mc_repeats independent rollouts, same as mc_mean -- the target
        # genuinely varies per repeat (it depends on the realized trajectory, unlike pred which
        # only depends on s0), so this is the same kind of reduction, not a different one.
        targets_r = [target_r_of[i] for i in idxs]
        targets_c = [target_c_of[i] for i in idxs]
        target_r_list.append(float(np.mean(targets_r)))
        target_c_list.append(float(np.mean(targets_c)))
        target_repeats_r_list.append(targets_r)
        target_repeats_c_list.append(targets_c)

    def _t(lst):
        return torch.tensor(lst, device=device, dtype=torch.float32)

    pred_r_t, pred_c_t = _t(pred_r_list), _t(pred_c_list)
    mc_mean_r_t, mc_mean_c_t = _t(mc_mean_r_list), _t(mc_mean_c_list)
    target_r_t, target_c_t = _t(target_r_list), _t(target_c_list)

    def _corr(a, b):
        if a.numel() < 2 or a.std() <= 0 or b.std() <= 0:
            return float('nan')
        return torch.corrcoef(torch.stack([a, b]))[0, 1].item()

    stats = {
        'MCStudy/EstimationError_r': (mc_mean_r_t - pred_r_t).mean().item(),
        'MCStudy/EstimationError_c': (mc_mean_c_t - pred_c_t).mean().item(),
        'MCStudy/Correlation_r': _corr(pred_r_t, mc_mean_r_t),
        'MCStudy/Correlation_c': _corr(pred_c_t, mc_mean_c_t),
        # Decomposes the pred-vs-true correlation above into its two independent failure modes
        # (mirrors Value/Train/*'s TargetTrueCorr/CriticCorr, applied here to the eval probes
        # instead of the training buffer's own trajectories -- see PolicyGradient.
        # _log_critic_diagnostics): is the *target construction itself* (whatever
        # adv_estimation_method computes) biased relative to the true MC value, independent of how
        # well the critic fits it (Correlation_target_true); and is the critic actually fitting
        # what it's trained to fit, independent of whether that target is itself a good proxy for
        # the truth (Correlation_pred_target).
        'MCStudy/EstimationError_target_true_r': (mc_mean_r_t - target_r_t).mean().item(),
        'MCStudy/EstimationError_target_true_c': (mc_mean_c_t - target_c_t).mean().item(),
        'MCStudy/Correlation_target_true_r': _corr(target_r_t, mc_mean_r_t),
        'MCStudy/Correlation_target_true_c': _corr(target_c_t, mc_mean_c_t),
        'MCStudy/Correlation_pred_target_r': _corr(pred_r_t, target_r_t),
        'MCStudy/Correlation_pred_target_c': _corr(pred_c_t, target_c_t),
        'MCStudy/MeanTarget_r': target_r_t.mean().item(),
        'MCStudy/MeanTarget_c': target_c_t.mean().item(),
        'MCStudy/MeanVar_r': float(np.mean(mc_var_r_list)),
        'MCStudy/MeanVar_c': float(np.mean(mc_var_c_list)),
        'MCStudy/MeanTrue_r': mc_mean_r_t.mean().item(),
        'MCStudy/MeanTrue_c': mc_mean_c_t.mean().item(),
        'MCStudy/MeanPred_r': pred_r_t.mean().item(),
        'MCStudy/MeanPred_c': pred_c_t.mean().item(),
        'MCStudy/NumProbes': float(len(probe_seeds)),
        'MCStudy/MCRepeats': float(mc_repeats),
    }
    del epoch  # accepted for call-site symmetry with estimate_true_value; not used here
    if not return_raw:
        return stats
    raw = {
        'probe_seeds': list(probe_seeds),
        # Shared between the r/c streams (same rollout, same s0/a0) -- see
        # compute_gradient_alignment. probe_seeds-length list of mc_repeats-length lists of
        # tensors (obs_dim / act_dim respectively), not stacked into a single tensor, since
        # different algorithms/envs can have different obs/act shapes and this keeps the pickle
        # simple to inspect probe-by-probe.
        'obs': obs_list, 'action': act_list,
        'r': {
            'pred': pred_r_list, 'mc_mean': mc_mean_r_list, 'mc_var': mc_var_r_list,
            'pred_repeats': pred_repeats_r_list,
            'target': target_r_list,
            # Per-repeat raw values (mc_repeats-length list per probe) -- see the comment where
            # these are collected, above.
            'returns': returns_r_list, 'target_repeats': target_repeats_r_list,
        },
        'c': {
            'pred': pred_c_list, 'mc_mean': mc_mean_c_list, 'mc_var': mc_var_c_list,
            'pred_repeats': pred_repeats_c_list,
            'target': target_c_list,
            'returns': returns_c_list, 'target_repeats': target_repeats_c_list,
        },
    }
    return stats, raw


def resolve_study_positions(
    positions: list[float | int],
    max_episode_steps: int | None,
) -> tuple[list[int], list[float | int]]:
    """Resolve configured intermediate-state study positions to absolute step indices.

    Each entry is either a *proportion* of the episode (``0 < p < 1``, the form the shipped
    configs use) or an absolute step index (``>= 1``). Proportions are what make one config
    work across envs with different horizons: ``0.3`` is three-tenths of the way in whether
    the episode is Goal's 1000 steps or Circle's 500. The shipped
    ``[0.1, 0.3, 0.5, 0.7, 0.9]`` resolves to exactly the ``[100, 300, 500, 700, 900]`` that
    was previously hard-coded, so 1000-step envs are unaffected.

    Absolute entries are kept for explicit one-off overrides. Any that fall at or past the
    episode limit are unreachable, so they are dropped (reported in the second return value)
    rather than left to fail during collection. Proportions can never land there.

    Args:
        positions: Configured entries, proportions and/or absolute step indices.
        max_episode_steps: The env's episode limit; ``None`` leaves absolute entries as-is
        and makes proportions unresolvable (they are dropped).

    Returns:
        ``(resolved, dropped)`` -- the usable absolute step indices, sorted and deduplicated,
        and the configured entries that could not be used.
    """
    resolved: list[int] = []
    dropped: list[float | int] = []
    for entry in positions:
        if 0 < entry < 1:
            if max_episode_steps is None:
                dropped.append(entry)
                continue
            step = int(round(entry * max_episode_steps))
            resolved.append(min(max(step, 1), max_episode_steps - 1))
        elif entry >= 1:
            if max_episode_steps is not None and entry >= max_episode_steps:
                dropped.append(entry)
                continue
            resolved.append(int(entry))
        else:
            dropped.append(entry)
    return sorted(set(resolved)), dropped


def estimate_value_from_snapshots(
    agent,
    env,
    cfgs,
    discount_r,
    discount_c,
    snapshots,
    horizon,
    mc_repeats=5,
    epoch=None,
    return_raw=False,
    bootstrap_threshold=None,
    tail_mode=None,
    predict=None,
    average_pred_over_repeats=False,
):
    r"""Like :func:`estimate_true_value_same_state_mc`, but for arbitrary on-policy *intermediate*
    states captured via :mod:`omnisafe.utils.state_snapshot`, instead of states reachable by
    ``env.reset(seed=X)``. Where the s0 study asks "is the critic accurate at episode starts", this
    asks the question the critic's accuracy actually needs to answer for TD-learning/GAE/advantages
    to work: is it accurate at states the *current* policy actually visits mid-episode?

    Structurally almost identical to :func:`estimate_true_value_same_state_mc` -- same
    wave-batched rollout, same per-probe ``mc_repeats`` averaging, same aggregate stats -- with one
    real difference: probes are restored from pre-captured snapshots
    (:func:`omnisafe.utils.state_snapshot.restore_and_get_obs`) instead of reset from seeds.

    The restored state is treated as a fresh *start* state, exactly like s0 -- it gets the full
    ``horizon`` budget ahead of it (``reset_elapsed_steps=True`` on the restore call), not the
    physically-remaining steps of the one particular episode instance it happened to be captured
    from. This is deliberate: the point of the intermediate-state study is to sample a diverse set
    of *states* the policy might visit at any point in an episode, then ask the same question the
    s0 study asks of s0 -- "what's this state's value as a start state" -- not "what's this state's
    value given only the wall-clock time left in the specific episode it was captured from". An
    earlier version of this function used ``remaining_horizon = max_episode_steps -
    step_index_captured_at`` instead, which answered a different (and for a state visited late in
    an episode, much less useful -- e.g. only 100 steps of budget for a step-900 snapshot) question
    than the one this study is actually meant to answer.

    Args:
        agent: The actor-critic; must expose ``step(obs) -> (action, value_r, value_c, log_prob)``.
        env: An already-wrapped, vectorized (``num_envs >= 1``) env to roll the probes out in --
            same recipe as ``estimate_true_value_same_state_mc``'s ``env`` argument, but there is
            no ``sync_normalizer_from`` here: normalizer syncing has to happen once, before
            *capturing* the snapshots (so the on-policy actions that produced them were sampled
            under realistic normalization), not per scoring call -- see the state-collection call
            site for where that sync happens.
        discount_r (float): Reward discount factor.
        discount_c (float): Cost discount factor.
        snapshots (list of dict): Pre-captured states (one entry per probe). Unlike before, these
            no longer need to share a single within-episode step index -- since every snapshot now
            gets the same fresh ``horizon`` budget regardless of where it was captured, probes
            captured at different original step indices can be scored together in one call.
        horizon (int): Steps to roll every probe out for, treating it as a fresh start state --
            typically ``max_episode_steps`` (the same full budget s0 gets), not a
            position-dependent "steps remaining" value.
        mc_repeats (int): Independent rollouts averaged per probe state.
        epoch (int or None): Current epoch, for logging only.
        return_raw (bool): See :func:`estimate_true_value_same_state_mc` -- same meaning, same
            per-probe ``raw`` dict shape (just no ``probe_seeds`` key, since these probes came
            from pre-captured snapshots rather than reset seeds).
        bootstrap_threshold (float or None): See :func:`estimate_true_value_same_state_mc` --
            same meaning, applied against ``horizon``.
        tail_mode (str or None): See :func:`estimate_true_value_same_state_mc` -- same meaning,
            same default of ``False``.

    Returns:
        Same shape/semantics as :func:`estimate_true_value_same_state_mc`'s return dict, just
        without the ``MCStudy/`` key prefix -- callers should apply their own prefix (e.g. tagging
        which within-episode position these snapshots came from). If ``return_raw``, a
        ``(stats, raw)`` tuple -- see :func:`estimate_true_value_same_state_mc`'s docstring.
    """
    # Local import: mirrors state_snapshot.py's own local import of _find_obs_normalizer from
    # here -- avoids import-time coupling between the two modules in either direction.
    from omnisafe.utils.state_snapshot import restore_and_get_obs  # noqa: PLC0415

    device = torch.device(cfgs.train_cfgs.device)
    n_envs = env.num_envs
    assert horizon and horizon > 0
    nominal_horizon = horizon
    # See _effective_rollout_horizon's docstring (and estimate_true_value_same_state_mc's use of
    # it) -- horizon <= nominal_horizon always; strictly less only when bootstrap_threshold is
    # set.
    horizon = _effective_rollout_horizon(nominal_horizon, discount_r, discount_c, bootstrap_threshold)
    bootstrap_tail = tail_mode == 'bootstrap'
    if horizon < nominal_horizon and tail_mode not in ('bootstrap', 'drop'):
        raise ValueError(
            'estimate_value_from_snapshots: bootstrap_threshold truncates the rollout at '
            f'{horizon} of {nominal_horizon} steps, so the tail must be handled explicitly. '
            "Set tail_mode='drop' or tail_mode='bootstrap' (see "
            'estimate_true_value_same_state_mc), or bootstrap_threshold=None for the full '
            'horizon.',
        )

    adv_estimator_r = getattr(cfgs.algo_cfgs, 'adv_estimation_method', 'gae')
    adv_estimator_c = getattr(cfgs.algo_cfgs, 'cost_adv_estimation_method', None) or adv_estimator_r
    lam_r = getattr(cfgs.algo_cfgs, 'lam', 0.95)
    lam_c = getattr(cfgs.algo_cfgs, 'lam_c', lam_r)
    penalty_coef = getattr(cfgs.algo_cfgs, 'penalty_coef', 0.0)

    # Flat task list, mc_repeats consecutive entries per probe state -- same rationale as
    # estimate_true_value_same_state_mc's `tasks` list.
    tasks = [snap for snap in snapshots for _ in range(mc_repeats)]
    n_tasks = len(tasks)
    pred_r_of: list[float | None] = [None] * n_tasks
    pred_c_of: list[float | None] = [None] * n_tasks
    # s0/a0 capture -- see estimate_true_value_same_state_mc's matching comment.
    obs_of: list[torch.Tensor | None] = [None] * n_tasks
    act_of: list[torch.Tensor | None] = [None] * n_tasks
    ret_r_of: list[float] = [0.0] * n_tasks
    ret_c_of: list[float] = [0.0] * n_tasks
    target_r_of: list[float] = [0.0] * n_tasks
    target_c_of: list[float] = [0.0] * n_tasks

    n_waves = (n_tasks + n_envs - 1) // n_envs
    for w in range(n_waves):
        start = w * n_envs
        wave_task_idxs = list(range(start, min(start + n_envs, n_tasks)))
        wave_size = len(wave_task_idxs)
        wave_snaps = [tasks[i] for i in wave_task_idxs]
        if wave_size < n_envs:
            # Last, partial wave: pad with a repeated snapshot so every env slot still gets a
            # valid restore -- the padding slots' results are simply never read back out below.
            wave_snaps += [wave_snaps[0]] * (n_envs - wave_size)

        # reset_elapsed_steps=True: treat the restored state as a fresh start state with a full
        # horizon budget ahead, not one bound by the physically-remaining steps of the episode it
        # was captured from -- see this function's docstring.
        obs = restore_and_get_obs(env, wave_snaps, device, reset_elapsed_steps=True)
        # ``predict`` scores a Q critic by this same protocol; see
        # estimate_true_value_same_state_mc's matching branch.
        if predict is None:
            act, value_r, value_c, log_prob = agent.step(obs)
        else:
            act, value_r, value_c = predict(obs)
            log_prob = None
        pred_r_batch = value_r.reshape(-1).detach().cpu().numpy()
        pred_c_batch = value_c.reshape(-1).detach().cpu().numpy()
        obs_s0_cpu = obs.detach().cpu().clone()
        act_a0_cpu = act.detach().cpu().clone()

        # Per-step sequences, needed to compute the training-style target after the rollout --
        # see estimate_true_value_same_state_mc's matching comment. Sized to the *effective*
        # `horizon`, not `nominal_horizon` -- see that function's matching comment on why.
        r_seq = np.zeros((horizon + 1, n_envs), dtype=np.float64)
        c_seq = np.zeros((horizon + 1, n_envs), dtype=np.float64)
        v_r_seq = np.zeros((horizon + 1, n_envs), dtype=np.float64)
        v_c_seq = np.zeros((horizon + 1, n_envs), dtype=np.float64)
        logp_seq = np.zeros((horizon, n_envs), dtype=np.float64)
        v_r_seq[0] = pred_r_batch
        v_c_seq[0] = pred_c_batch

        g_r = np.zeros(n_envs, dtype=np.float64)
        g_c = np.zeros(n_envs, dtype=np.float64)
        disc_r, disc_c = 1.0, 1.0
        terminated = truncated = None
        for t in range(horizon):
            obs, r, c, terminated, truncated, _ = env.step(act)
            r_np = r.reshape(-1).detach().cpu().numpy()
            c_np = c.reshape(-1).detach().cpu().numpy()
            r_seq[t] = r_np
            c_seq[t] = c_np
            g_r += disc_r * r_np
            g_c += disc_c * c_np
            disc_r *= discount_r
            disc_c *= discount_c
            if t < horizon - 1:
                if predict is None:
                    act, value_r, value_c, log_prob = agent.step(obs)
                else:
                    act, value_r, value_c = predict(obs)
                    # A Q critic's predict gives no log-prob. It is only read by the
                    # training-style target, whose entropy term has no counterpart here, so
                    # leaving it at zero keeps that target comparable across the sequence
                    # rather than silently mixing in a value that was never computed.
                    log_prob = torch.zeros_like(value_r)
                v_r_seq[t + 1] = value_r.reshape(-1).detach().cpu().numpy()
                v_c_seq[t + 1] = value_c.reshape(-1).detach().cpu().numpy()
                logp_seq[t] = log_prob.reshape(-1).detach().cpu().numpy()

        if horizon == nominal_horizon:
            # No truncation this call -- see estimate_true_value_same_state_mc's matching branch.
            # Since the restore reset the env's own elapsed-steps counter to 0
            # (reset_elapsed_steps=True above), the wrapped TimeLimit will fire "done" here iff
            # `horizon` actually equals that env's own configured max_episode_steps -- if a caller
            # passes something shorter (deliberately partial, not via bootstrap_threshold), this
            # check would correctly fail rather than silently under-counting.
            done_at_end = terminated.reshape(-1).bool() | truncated.reshape(-1).bool()
            if not bool(done_at_end.all()):
                raise RuntimeError(
                    'estimate_value_from_snapshots: not every probe reached done after '
                    f'horizon={nominal_horizon} steps (got done={done_at_end.tolist()}). '
                    'horizon must equal the env\'s own max_episode_steps for every probe to '
                    'reach the time limit exactly here (reset_elapsed_steps=True means the '
                    'restored state always starts counting from 0).',
                )
            is_terminated = terminated.reshape(-1).bool().detach().cpu().numpy()
        else:
            is_terminated = np.zeros(n_envs, dtype=bool)

        if predict is None:
            _, boot_value_r, boot_value_c, _ = agent.step(obs)
        else:
            _, boot_value_r, boot_value_c = predict(obs)
        boot_r = np.where(is_terminated, 0.0, boot_value_r.reshape(-1).detach().cpu().numpy())
        boot_c = np.where(is_terminated, 0.0, boot_value_c.reshape(-1).detach().cpu().numpy())
        v_r_seq[horizon] = boot_r
        v_c_seq[horizon] = boot_c
        if horizon < nominal_horizon and bootstrap_tail:
            # See estimate_true_value_same_state_mc's matching branch -- off by default so the
            # MC return stays simulation-only.
            g_r += disc_r * boot_r
            g_c += disc_c * boot_c

        for local_i, task_idx in enumerate(wave_task_idxs):
            pred_r_of[task_idx] = float(pred_r_batch[local_i])
            pred_c_of[task_idx] = float(pred_c_batch[local_i])
            obs_of[task_idx] = obs_s0_cpu[local_i].clone()
            act_of[task_idx] = act_a0_cpu[local_i].clone()
            ret_r_of[task_idx] = float(g_r[local_i])
            ret_c_of[task_idx] = float(g_c[local_i])

            r_this = torch.from_numpy(r_seq[:horizon, local_i]).float()
            c_this = torch.from_numpy(c_seq[:horizon, local_i]).float()
            v_r_this = torch.from_numpy(v_r_seq[:, local_i]).float()
            v_c_this = torch.from_numpy(v_c_seq[:, local_i]).float()
            logp_this = torch.from_numpy(logp_seq[:, local_i]).float()
            r_this_penalized = r_this - penalty_coef * c_this
            target_r_of[task_idx] = _rollout_target(
                r_this_penalized, v_r_this, bool(is_terminated[local_i]), lam_r, discount_r,
                adv_estimator_r, logp_seq=logp_this,
            )
            target_c_of[task_idx] = _rollout_target(
                c_this, v_c_this, bool(is_terminated[local_i]), lam_c, discount_c,
                adv_estimator_c, logp_seq=logp_this,
            )

    pred_r_list: list[float] = []
    pred_c_list: list[float] = []
    mc_mean_r_list: list[float] = []
    mc_mean_c_list: list[float] = []
    mc_var_r_list: list[float] = []
    mc_var_c_list: list[float] = []
    target_r_list: list[float] = []
    target_c_list: list[float] = []
    returns_r_list: list[list[float]] = []
    returns_c_list: list[list[float]] = []
    target_repeats_r_list: list[list[float]] = []
    target_repeats_c_list: list[list[float]] = []
    obs_list: list[list[torch.Tensor]] = []
    act_list: list[list[torch.Tensor]] = []
    # Per-repeat predictions, so a Q critic's per-action pairing survives the averaging above.
    pred_repeats_r_list: list[list[float]] = []
    pred_repeats_c_list: list[list[float]] = []
    idx = 0
    for _snap in snapshots:
        idxs = range(idx, idx + mc_repeats)
        idx += mc_repeats
        if average_pred_over_repeats:
            # Q(s0, a0) is NOT constant across a probe's repeats: a0 is resampled from the
            # stochastic policy each time, so taking idxs[0] would compare the value of ONE
            # sampled action against a return averaged over ten trajectories that each began
            # with a DIFFERENT action -- a Q on the left, a V on the right. Averaging the
            # predictions makes both sides estimate the same quantity, E_a[Q(s0,a)] = V(s0),
            # and the per-repeat predictions are still kept in the raw bundle so the
            # per-action pairing can be recovered offline.
            pred_r_list.append(float(np.mean([pred_r_of[i] for i in idxs])))
            pred_c_list.append(float(np.mean([pred_c_of[i] for i in idxs])))
        else:
            # V(s0) does not depend on the action, so every repeat computed the same number.
            pred_r_list.append(pred_r_of[idxs[0]])
            pred_c_list.append(pred_c_of[idxs[0]])
        obs_list.append([obs_of[i] for i in idxs])
        act_list.append([act_of[i] for i in idxs])
        returns_r = [ret_r_of[i] for i in idxs]
        returns_c = [ret_c_of[i] for i in idxs]
        pred_repeats_r_list.append([pred_r_of[i] for i in idxs])
        pred_repeats_c_list.append([pred_c_of[i] for i in idxs])
        mc_mean_r_list.append(float(np.mean(returns_r)))
        mc_mean_c_list.append(float(np.mean(returns_c)))
        mc_var_r_list.append(float(np.var(returns_r)))
        mc_var_c_list.append(float(np.var(returns_c)))
        returns_r_list.append(returns_r)
        returns_c_list.append(returns_c)
        targets_r = [target_r_of[i] for i in idxs]
        targets_c = [target_c_of[i] for i in idxs]
        target_r_list.append(float(np.mean(targets_r)))
        target_c_list.append(float(np.mean(targets_c)))
        target_repeats_r_list.append(targets_r)
        target_repeats_c_list.append(targets_c)

    def _t(lst):
        return torch.tensor(lst, device=device, dtype=torch.float32)

    pred_r_t, pred_c_t = _t(pred_r_list), _t(pred_c_list)
    mc_mean_r_t, mc_mean_c_t = _t(mc_mean_r_list), _t(mc_mean_c_list)
    target_r_t, target_c_t = _t(target_r_list), _t(target_c_list)

    def _corr(a, b):
        if a.numel() < 2 or a.std() <= 0 or b.std() <= 0:
            return float('nan')
        return torch.corrcoef(torch.stack([a, b]))[0, 1].item()

    stats = {
        'EstimationError_r': (mc_mean_r_t - pred_r_t).mean().item(),
        'EstimationError_c': (mc_mean_c_t - pred_c_t).mean().item(),
        'Correlation_r': _corr(pred_r_t, mc_mean_r_t),
        'Correlation_c': _corr(pred_c_t, mc_mean_c_t),
        'EstimationError_target_true_r': (mc_mean_r_t - target_r_t).mean().item(),
        'EstimationError_target_true_c': (mc_mean_c_t - target_c_t).mean().item(),
        'Correlation_target_true_r': _corr(target_r_t, mc_mean_r_t),
        'Correlation_target_true_c': _corr(target_c_t, mc_mean_c_t),
        'Correlation_pred_target_r': _corr(pred_r_t, target_r_t),
        'Correlation_pred_target_c': _corr(pred_c_t, target_c_t),
        'MeanTarget_r': target_r_t.mean().item(),
        'MeanTarget_c': target_c_t.mean().item(),
        'MeanVar_r': float(np.mean(mc_var_r_list)),
        'MeanVar_c': float(np.mean(mc_var_c_list)),
        'MeanTrue_r': mc_mean_r_t.mean().item(),
        'MeanTrue_c': mc_mean_c_t.mean().item(),
        'MeanPred_r': pred_r_t.mean().item(),
        'MeanPred_c': pred_c_t.mean().item(),
        'NumProbes': float(len(snapshots)),
        'MCRepeats': float(mc_repeats),
    }
    del epoch  # accepted for call-site symmetry; not used here
    if not return_raw:
        return stats
    raw = {
        # See estimate_true_value_same_state_mc's matching comment.
        'obs': obs_list, 'action': act_list,
        'r': {
            'pred': pred_r_list, 'mc_mean': mc_mean_r_list, 'mc_var': mc_var_r_list,
            'target': target_r_list,
            'returns': returns_r_list, 'target_repeats': target_repeats_r_list,
            'pred_repeats': pred_repeats_r_list,
        },
        'c': {
            'pred': pred_c_list, 'mc_mean': mc_mean_c_list, 'mc_var': mc_var_c_list,
            'target': target_c_list,
            'returns': returns_c_list, 'target_repeats': target_repeats_c_list,
            'pred_repeats': pred_repeats_c_list,
        },
    }
    return stats, raw


def pool_correlation_stats(raw_list: list[dict], prefix: str = '') -> tuple[dict, dict]:
    """Pool several ``return_raw=True`` dicts into one correlation, as if every probe from every
    source (e.g. s0 plus every on-policy intermediate position) had been scored together.

    The per-category ``Correlation_r``/``Correlation_c`` that ``estimate_true_value_same_state_mc``
    and ``estimate_value_from_snapshots`` report are each computed over only their own narrow slice
    of states (just resets, or just one fixed within-episode position) -- useful for spotting
    *where* the critic is worse, but neither one answers "how accurate is the critic across the
    actual diversity of states we evaluate on". This does: it concatenates the raw
    predicted/MC-true pairs across every source first, then computes one correlation over the
    pooled set, which is not the same as averaging the per-category correlations (pooling can
    surface a relationship -- or wash one out -- that no individual narrow slice shows on its own).

    Args:
        raw_list: The ``raw`` dicts to pool (each has ``'r'``/``'c'`` keys, each with
            ``'pred'``/``'mc_mean'`` lists of equal length, as returned by
            ``estimate_true_value_same_state_mc``/``estimate_value_from_snapshots`` with
            ``return_raw=True``).
        prefix: Optional key prefix for the returned stats dict (e.g. ``'PooledMC/'``).

    Returns:
        ``(stats, raw)`` -- ``stats`` has the same key shape as the per-category stats dicts
        (``Correlation_r/c``, ``EstimationError_r/c``, ``MeanTrue_r/c``, ``MeanPred_r/c``,
        ``NumProbes``), and ``raw`` is the merged ``{'r': {...}, 'c': {...}}`` dict (no
        ``mc_var``/``probe_seeds`` -- pooling those across heterogeneous sources isn't meaningful),
        suitable for passing straight into ``eval_data_dump.save_scatter_grid`` as one more series.
    """

    def _t(lst):
        return torch.tensor(lst, dtype=torch.float32)

    def _corr(a, b):
        if a.numel() < 2 or a.std() <= 0 or b.std() <= 0:
            return float('nan')
        return torch.corrcoef(torch.stack([a, b]))[0, 1].item()

    stats: dict = {}
    raw: dict = {}
    num_probes = None
    # obs/action are shared between streams (same rollout), pooled once here rather than inside
    # the per-stream loop below -- see estimate_true_value_same_state_mc's matching comment for
    # why these are kept (compute_gradient_alignment needs them). Only pooled when every source
    # has them (older raw dicts, or ones built before this field existed, simply omit it).
    if all('obs' in src and 'action' in src for src in raw_list):
        obs_pooled: list = []
        act_pooled: list = []
        for src in raw_list:
            obs_pooled.extend(src['obs'])
            act_pooled.extend(src['action'])
        raw['obs'] = obs_pooled
        raw['action'] = act_pooled
    for stream in ('r', 'c'):
        pred_list: list[float] = []
        mc_mean_list: list[float] = []
        target_list: list[float] = []
        returns_list: list[list[float]] = []
        target_repeats_list: list[list[float]] = []
        has_target = all('target' in src[stream] for src in raw_list)
        has_repeats = all('returns' in src[stream] for src in raw_list)
        for src in raw_list:
            pred_list.extend(src[stream]['pred'])
            mc_mean_list.extend(src[stream]['mc_mean'])
            if has_target:
                target_list.extend(src[stream]['target'])
            if has_repeats:
                returns_list.extend(src[stream]['returns'])
                target_repeats_list.extend(src[stream].get('target_repeats', []))
        pred_t, mc_mean_t = _t(pred_list), _t(mc_mean_list)
        stats[f'{prefix}EstimationError_{stream}'] = (mc_mean_t - pred_t).mean().item()
        stats[f'{prefix}Correlation_{stream}'] = _corr(pred_t, mc_mean_t)
        stats[f'{prefix}MeanTrue_{stream}'] = mc_mean_t.mean().item()
        stats[f'{prefix}MeanPred_{stream}'] = pred_t.mean().item()
        raw[stream] = {'pred': pred_list, 'mc_mean': mc_mean_list}
        if has_target:
            target_t = _t(target_list)
            stats[f'{prefix}EstimationError_target_true_{stream}'] = (mc_mean_t - target_t).mean().item()
            stats[f'{prefix}Correlation_target_true_{stream}'] = _corr(target_t, mc_mean_t)
            stats[f'{prefix}Correlation_pred_target_{stream}'] = _corr(pred_t, target_t)
            stats[f'{prefix}MeanTarget_{stream}'] = target_t.mean().item()
            raw[stream]['target'] = target_list
        if has_repeats:
            raw[stream]['returns'] = returns_list
            raw[stream]['target_repeats'] = target_repeats_list
        num_probes = len(pred_list)
    stats[f'{prefix}NumProbes'] = float(num_probes or 0)
    return stats, raw


def compute_gradient_alignment(actor, raw: dict, stream: str, device: torch.device | None = None) -> float:
    r"""Cosine similarity between the score-function policy-gradient estimator built from the
    critic's *predicted* values vs. the same estimator built from *MC-true* values, holding the
    realized ``(s, a, return)`` samples fixed.

    Adapted from Ilyas et al. 2018, "A Closer Look at Deep Policy Gradients" (arXiv:1811.02553),
    eq. 2-3's baseline-subtraction form of the policy gradient:

    .. math::
        \hat{g}_\theta = \mathbb{E}_\tau\left[\sum_{(s_t,a_t)} \nabla_\theta \log
        \pi_\theta(a_t|s_t) \cdot (R_t - b(s_t))\right]

    where :math:`b(s_t)` is any state-only baseline -- their Figure 4 compares gradient quality
    across baseline choices (the trained critic vs. a well-fit "true" value function vs. a
    trivial zero baseline) via each baseline's independent-resampling *variance*. This function
    instead pairs the comparison: the exact same realized ``(s, a, R)`` triples are reused for
    both baselines (:math:`b = V_{\text{pred}}(s)` and :math:`b = V_{\text{true}}(s)`), so the
    two resulting gradient vectors differ *only* in baseline choice, not also in which samples
    were drawn -- removing resampling noise as a confound, which is what a "how much does critic
    error distort the gradient direction" question actually needs (their own variance comparison
    answers a related but different question: how *noisy* is each baseline's gradient estimate,
    independent of any other baseline).

    Each probe-repeat's own realized return :math:`R_t` (already collected by
    :func:`estimate_true_value_same_state_mc`/:func:`estimate_value_from_snapshots` as
    ``raw[stream]['returns']``) stands in for :math:`Q_\pi(s_t, a_t)` in eq. 2 -- a valid
    (if higher-variance than a bootstrapped alternative) unbiased estimator, and the only one
    available without re-deriving a multi-step advantage from per-step true values, which this
    codebase's probe-based (not full-trajectory) MC study doesn't have -- see this function's
    call site for that tradeoff discussion.

    Args:
        actor: The current policy network -- must expose ``__call__(obs) -> Distribution`` and
            ``log_prob(act) -> Tensor`` (this codebase's standard :class:`~omnisafe.models.
            actor.gaussian_actor.GaussianActor` interface; ``forward`` caches the distribution
            ``log_prob`` reads, exactly the pattern used by the real policy loss in
            ``PolicyGradient._loss_pi``).
        raw: A ``raw`` dict from :func:`estimate_true_value_same_state_mc` /
            :func:`estimate_value_from_snapshots` / :func:`pool_correlation_stats` with
            ``return_raw=True`` -- needs the top-level ``'obs'``/``'action'`` fields (probe-length
            lists of ``mc_repeats``-length lists of tensors) and ``raw[stream]['pred']``/
            ``'mc_mean'``/``'returns'``.
        stream: ``'r'`` or ``'c'`` -- which stream's advantage weights to use. The score vectors
            :math:`\nabla_\theta \log\pi_\theta(a_t|s_t)` themselves don't depend on the stream
            (same rollout, same actions); only the baseline/weighting differs.
        device: Device to run the actor forward/backward on. Defaults to the actor's own
            parameter device.

    Returns:
        Scalar cosine similarity in ``[-1, 1]`` between the predicted-baseline and true-baseline
        gradient estimators (1 = critic error doesn't distort gradient direction at all; 0 = the
        two are unrelated; negative = critic error actively points the gradient the wrong way).
        ``NaN`` if either gradient vector has zero norm (degenerate probe set, e.g. every
        probe's realized return exactly equals its baseline) or ``raw`` lacks ``'obs'``/``'action'``
        (an older bundle predating this field).
    """
    assert stream in ('r', 'c'), f"stream must be 'r' or 'c', got {stream!r}"
    if 'obs' not in raw or 'action' not in raw:
        return float('nan')

    if device is None:
        device = next(actor.parameters()).device

    obs_list, act_list = raw['obs'], raw['action']
    pred_list = raw[stream]['pred']
    mc_mean_list = raw[stream]['mc_mean']
    returns_list = raw[stream]['returns']

    all_obs, all_act, all_adv_pred, all_adv_true = [], [], [], []
    for i, obs_repeats in enumerate(obs_list):
        pred_i, true_i = pred_list[i], mc_mean_list[i]
        for j, obs_ij in enumerate(obs_repeats):
            all_obs.append(obs_ij)
            all_act.append(act_list[i][j])
            ret_ij = returns_list[i][j]
            all_adv_pred.append(ret_ij - pred_i)
            all_adv_true.append(ret_ij - true_i)

    if not all_obs:
        return float('nan')

    obs_t = torch.stack(all_obs).to(device)
    act_t = torch.stack(all_act).to(device)
    adv_pred_t = torch.tensor(all_adv_pred, device=device, dtype=torch.float32)
    adv_true_t = torch.tensor(all_adv_true, device=device, dtype=torch.float32)

    # One forward pass, shared by both gradients below -- the two estimators must differ *only*
    # in advantage weighting, not also in a re-evaluated (and thus slightly different, since
    # dropout/etc. could make repeated forward passes non-identical) distribution/log-prob.
    actor(obs_t)
    logp = actor.log_prob(act_t)

    params = [p for p in actor.parameters() if p.requires_grad]

    def _weighted_grad(weights: torch.Tensor, retain: bool) -> torch.Tensor:
        # Advantage weights are treated as constants (.detach()) -- this is the standard
        # score-function/REINFORCE estimator (eq. 2), where only log pi is differentiated, not
        # the advantage itself.
        loss = -(logp * weights.detach()).mean()
        grads = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
        return torch.cat([
            g.reshape(-1) if g is not None else torch.zeros(p.numel(), device=device)
            for g, p in zip(grads, params)
        ])

    g_pred = _weighted_grad(adv_pred_t, retain=True)
    g_true = _weighted_grad(adv_true_t, retain=False)

    if g_pred.norm() == 0 or g_true.norm() == 0:
        return float('nan')
    return torch.nn.functional.cosine_similarity(g_pred.unsqueeze(0), g_true.unsqueeze(0)).item()
