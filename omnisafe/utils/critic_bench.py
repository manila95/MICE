"""Critic benchmark: record one off-policy run, then retrain and score any critic on it.

Comparing two critics by training an agent with each confounds the critic with the data: a
different critic steers the policy elsewhere, so the two are fit on, and scored on, different
state distributions. This module removes the policy from the comparison.

**Record** (``algo_cfgs.bench_record: True``, GPU env). An ordinary training run additionally
writes, under ``<log_dir>/bench/``:

``stream/epoch_*.pt``
    Every transition handed to the replay buffer, in order, exactly as stored.
``actors/epoch_*.pt``
    The actor every ``bench_actor_every`` updates (and the initial one), keyed by update count.
``eval/step_*.pt``
    Every ``bench_eval_step_freq`` env steps: (s, a) pairs with a Monte-Carlo reference for the
    policy *frozen at that step* -- each pair is a simulator snapshot of a state the training
    run visited, rolled out ``bench_repeats`` times (the pair's action first, then the frozen
    policy) for ``H`` steps with ``gamma^H <= bench_tail_weight``, tail dropped.

**Replay** (``algo_cfgs.bench_replay_from: <recorded log_dir>``, any env class). The same
algorithm code, but the environment is never stepped and the actor is never trained: the buffer
is filled from the recorded stream, the actor is loaded from the recorded snapshots, and the
Lagrange multiplier is left alone. Only the critics learn, on the same minibatches for every
variant (the sampler has its own generator, seeded by ``bench_seed``). At each recorded
evaluation step the critic is scored on that step's pairs; predictions go to
``<log_dir>/bench_pred/`` and summary rows to ``<log_dir>/bench_scores.jsonl``.

Evaluation pairs come in groups, because a critic is queried on one distribution and trained on
another:

=====  ==================  =====================================  ===========================
group  name                states                                 action
=====  ==================  =====================================  ===========================
0      ``actor_query``     uniform over everything visited so far  sampled from the frozen actor
1      ``current``         visited in the last few epochs          sampled from the frozen actor
2      ``logged``          uniform over everything visited so far  the action actually taken
=====  ==================  =====================================  ===========================

Half of each group is drawn from states with a cost in the next ``bench_near_cost_steps``
recorded steps (most states have a cost-to-go of ~0 and say nothing about ranking); ``weight``
undoes that oversampling. A further ``action_pairs`` block holds states rolled out from two
different sampled actions with more repeats, for scoring the *difference* in Q across actions --
the quantity the actor's gradient actually uses.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from typing import Any

import numpy as np
import torch


GROUPS = ('actor_query', 'current', 'logged')

#: Config keys that fix which transitions each minibatch holds and when updates happen. A replay
#: must match the recording on all of them, or it is not seeing the same data.
_MATCH_KEYS = (
    'num_envs', 'steps_per_epoch', 'update_cycle', 'update_iters', 'start_learning_steps',
    'batch_size', 'size', 'policy_delay', 'gamma',
)


def _cfg(algo, key: str, default):
    return getattr(algo._cfgs.algo_cfgs, key, default)  # noqa: SLF001


def make_bench(algo):
    """The recorder, the replayer, or ``None``, according to ``algo_cfgs.bench_*``."""
    replay_from = _cfg(algo, 'bench_replay_from', None)
    if replay_from in ('', 'None', 'none', 'null'):
        replay_from = None
    record = bool(_cfg(algo, 'bench_record', False))
    if record and replay_from:
        raise ValueError('bench_record and bench_replay_from are mutually exclusive.')
    if replay_from:
        return BenchReplayer(algo, str(replay_from))
    if record:
        return BenchRecorder(algo)
    return None


def _run_facts(algo) -> dict:
    cfgs = algo._cfgs  # noqa: SLF001
    a = cfgs.algo_cfgs
    return {
        'num_envs': int(cfgs.train_cfgs.vector_env_nums),
        'steps_per_epoch': int(a.steps_per_epoch),
        'update_cycle': int(a.update_cycle),
        'update_iters': int(a.update_iters),
        'start_learning_steps': int(a.start_learning_steps),
        'batch_size': int(a.batch_size),
        'size': int(a.size),
        'policy_delay': int(a.policy_delay),
        'gamma': float(a.gamma),
    }


def _seed_sampler(algo, seed: int) -> None:
    """Give the replay buffer its own generator so every variant draws the same minibatches.

    Without it the buffer draws from the global RNG, which each critic variant advances by a
    different amount (random-feature initialisation, extra sampled actions, ...), so two variants
    would see different batches from the first update on.
    """
    buf = algo._buf  # noqa: SLF001
    gen = torch.Generator(device=buf._device)  # noqa: SLF001
    gen.manual_seed(int(seed))
    buf._generator = gen  # noqa: SLF001


def _actor_state(algo) -> dict:
    return {k: v.detach().cpu().clone() for k, v in algo._actor_critic.actor.state_dict().items()}  # noqa: SLF001


# =============================================================================== scoring
def _pearson(a: np.ndarray, b: np.ndarray, w: np.ndarray | None = None) -> float:
    if len(a) < 3:
        return float('nan')
    w = np.ones_like(a) if w is None else w
    w = w / w.sum()
    am, bm = (w * a).sum(), (w * b).sum()
    va, vb = (w * (a - am) ** 2).sum(), (w * (b - bm) ** 2).sum()
    if va <= 0 or vb <= 0:
        return float('nan')
    return float((w * (a - am) * (b - bm)).sum() / math.sqrt(va * vb))


def _slope(y: np.ndarray, x: np.ndarray, w: np.ndarray | None = None) -> float:
    """Least-squares slope of ``y`` on ``x``."""
    if len(x) < 3:
        return float('nan')
    w = np.ones_like(x) if w is None else w
    w = w / w.sum()
    xm, ym = (w * x).sum(), (w * y).sum()
    vx = (w * (x - xm) ** 2).sum()
    if vx <= 0:
        return float('nan')
    return float((w * (x - xm) * (y - ym)).sum() / vx)


def score_predictions(pred: np.ndarray, returns: np.ndarray, weight: np.ndarray | None = None) -> dict:
    """Agreement of ``pred`` (P,) with the mean of ``returns`` (P, R).

    ``gain`` is the slope of the prediction on the reference -- 1 for a correctly scaled critic,
    below 1 for a compressed one. It is attenuated by noise in the reference mean;
    ``reliability`` (the share of the reference means' variance that is between-pair signal,
    estimated from the repeats) says by how much, and ``gain_corrected`` divides it out.
    ``calibration`` is the slope of the reference on the prediction, which noise in the
    reference does not bias. ``*_w`` use the importance weights that undo the near-cost
    oversampling, so they describe the group's own state distribution.
    """
    pred = np.asarray(pred, dtype=np.float64)
    returns = np.asarray(returns, dtype=np.float64)
    ref = returns.mean(1)
    reps = returns.shape[1]
    within = float(returns.var(1, ddof=1).mean()) if reps > 1 else float('nan')
    between = float(ref.var(ddof=1)) if len(ref) > 1 else float('nan')
    reliability = (
        max(between - within / reps, 0.0) / between if reps > 1 and between > 0 else float('nan')
    )
    gain = _slope(pred, ref)
    out = {
        'n': int(len(ref)),
        'repeats': int(reps),
        'corr': _pearson(pred, ref),
        'gain': gain,
        'gain_corrected': gain / reliability if reliability and reliability > 0 else float('nan'),
        'calibration': _slope(ref, pred),
        'bias': float((pred - ref).mean()),
        'mse': float(((pred - ref) ** 2).mean()),
        'mse_noise_floor': within / reps if reps > 1 else float('nan'),
        'mean_ref': float(ref.mean()),
        'mean_pred': float(pred.mean()),
        'sd_ref': float(ref.std()),
        'sd_pred': float(pred.std()),
        'reliability': reliability,
        'frac_ref_nonzero': float((ref != 0).mean()),
    }
    if weight is not None:
        w = np.asarray(weight, dtype=np.float64)
        out['corr_w'] = _pearson(pred, ref, w)
        out['gain_w'] = _slope(pred, ref, w)
        out['bias_w'] = float((w * (pred - ref)).sum() / w.sum())
        out['mse_w'] = float((w * (pred - ref) ** 2).sum() / w.sum())
    return out


def score_eval_file(ev: dict, pred: dict) -> list[dict]:
    """Score rows for one evaluation file: one per (group, stream), plus the action pairs."""
    rows = []
    group = ev['group'].numpy()
    weight = ev['weight'].numpy()
    for stream in ('c', 'r'):
        p = pred[f'pred_{stream}'].numpy()
        ret = ev[f'ret_{stream}'].numpy()
        for g, name in enumerate(GROUPS):
            m = group == g
            if m.sum() < 3:
                continue
            rows.append({'group': name, 'stream': stream, **score_predictions(p[m], ret[m], weight[m])})
        rows.append({'group': 'all', 'stream': stream, **score_predictions(p, ret)})
    ap = ev.get('action_pairs')
    if ap is not None and 'pair_pred_c' in pred:
        for stream in ('c', 'r'):
            pp = pred[f'pair_pred_{stream}'].numpy().astype(np.float64)  # (M, 2)
            ret = ap[f'ret_{stream}'].numpy().astype(np.float64)  # (M, 2, R)
            d_pred = pp[:, 1] - pp[:, 0]
            d_ref = ret[:, 1].mean(1) - ret[:, 0].mean(1)
            reps = ret.shape[2]
            se = np.sqrt(ret[:, 0].var(1, ddof=1) / reps + ret[:, 1].var(1, ddof=1) / reps)
            clear = np.abs(d_ref) > 2 * se  # pairs whose reference difference is resolved
            rows.append({
                'group': 'action_pairs', 'stream': stream, 'n': int(len(d_ref)), 'repeats': int(reps),
                'corr': _pearson(d_pred, d_ref),
                'gain': _slope(d_pred, d_ref),
                'calibration': _slope(d_ref, d_pred),
                'sd_ref': float(d_ref.std()), 'sd_pred': float(d_pred.std()),
                'n_resolved': int(clear.sum()),
                'sign_agreement_resolved': (
                    float((np.sign(d_pred[clear]) == np.sign(d_ref[clear])).mean())
                    if clear.any() else float('nan')
                ),
            })
    return rows


# =============================================================================== rollouts
@torch.no_grad()
def mc_reference(studies, agent, normalizer, states: dict, first_actions: torch.Tensor,
                 repeats: int, horizon: int, gamma_r: float, gamma_c: float,
                 deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Truncated discounted returns of ``agent``'s policy from ``P`` (state, action) pairs.

    Every (pair, repeat) is one GPU world: ``states`` (leading dim P) are restored with the
    episode clock restarted, ``first_actions`` (P, act_dim, agent scale [-1, 1]) is applied, and
    the frozen actor drives the remaining ``horizon - 1`` steps. Returns ``(ret_r, ret_c)``, each
    ``(P, repeats)`` float32. The tail past ``horizon`` is dropped, never bootstrapped, so the
    reference does not depend on any critic.
    """
    P = int(first_actions.shape[0])
    total = P * repeats
    n = studies._wave_size(total)  # noqa: SLF001
    env = studies._env(n)  # noqa: SLF001
    dev = next(agent.parameters()).device
    low = torch.as_tensor(env.action_space.low, dtype=torch.float32, device=env.device)
    high = torch.as_tensor(env.action_space.high, dtype=torch.float32, device=env.device)
    out_r = torch.zeros(total, dtype=torch.float64)
    out_c = torch.zeros(total, dtype=torch.float64)
    task_state = torch.arange(total) // repeats
    for start in range(0, total, n):
        ids = torch.arange(start, min(start + n, total))
        m = ids.numel()
        # pad the last wave with copies of its first task; their results are discarded
        src = torch.cat([task_state[ids], task_state[ids[:1]].expand(n - m)])
        env.set_state({k: v[src].to(env.device) for k, v in states.items()}, reset_steps=True)
        act = first_actions[src].to(device=env.device, dtype=torch.float32)
        env_act = low + (high - low) * (act + 1) / 2  # ActionScale(-1, 1)
        g_r = torch.zeros(n, dtype=torch.float64, device=env.device)
        g_c = torch.zeros(n, dtype=torch.float64, device=env.device)
        disc_r = disc_c = 1.0
        for t in range(horizon):
            obs_raw, r, c, _te, _tr, _ = env.step(env_act)
            g_r += disc_r * r.double()
            g_c += disc_c * c.double()
            disc_r *= gamma_r
            disc_c *= gamma_c
            if t < horizon - 1:
                obs = obs_raw.to(dev)
                if normalizer is not None:
                    obs = normalizer.normalize(obs, update=False)
                a = agent.actor.predict(obs, deterministic=deterministic)
                env_act = low + (high - low) * (a.to(env.device) + 1) / 2
        out_r[ids] = g_r[:m].cpu()
        out_c[ids] = g_c[:m].cpu()
    return out_r.view(P, repeats).float(), out_c.view(P, repeats).float()


@torch.no_grad()
def q_predictions(agent, obs: torch.Tensor, act: torch.Tensor, device, chunk: int = 8192):
    """``(Q_r, Q_c)`` of ``agent``'s critics at the given pairs, as CPU float32 vectors."""
    from omnisafe.utils.value_eval import make_q_eval  # noqa: PLC0415

    q_of = make_q_eval(agent)
    out_r, out_c = [], []
    for i in range(0, obs.shape[0], chunk):
        q_r, q_c = q_of(obs[i:i + chunk].to(device), act[i:i + chunk].to(device))
        out_r.append(q_r.reshape(-1).float().cpu())
        out_c.append(q_c.reshape(-1).float().cpu())
    return torch.cat(out_r), torch.cat(out_c)


# =============================================================================== recorder
class BenchRecorder:
    """Writes the stream, the actor snapshots and the evaluation sets of a training run."""

    replaying = False

    def __init__(self, algo) -> None:
        self.algo = algo
        cfgs = algo._cfgs  # noqa: SLF001
        env_cfgs = getattr(cfgs, 'env_cfgs', None)
        cls = env_cfgs.get('class_name') if env_cfgs is not None and hasattr(env_cfgs, 'get') else None
        if cls != 'SafetyGymnasiumGPUEnv':
            raise ValueError(
                'bench_record needs the batched GPU env (env_cfgs.class_name = '
                'SafetyGymnasiumGPUEnv, i.e. --gpu-env true): the evaluation pairs are simulator '
                'snapshots, which a CPU env cannot restore mid-episode.',
            )
        a = cfgs.algo_cfgs
        if a.obs_normalize or getattr(a, 'cost_normalize', False) or getattr(a, 'reward_normalize', False):
            raise ValueError(
                'bench_record needs obs_normalize, reward_normalize and cost_normalize off: the '
                'recorded stream and the Monte-Carlo reference must be in the same raw units for '
                'every critic that is later trained on them.',
            )
        self.facts = _run_facts(algo)
        self.num_envs = self.facts['num_envs']
        self.rows_per_epoch = algo._samples_per_epoch * algo._update_cycle  # noqa: SLF001
        self.actor_every = int(_cfg(algo, 'bench_actor_every', 100))
        if self.actor_every % self.facts['policy_delay']:
            raise ValueError('bench_actor_every must be a multiple of policy_delay.')
        self.captures_per_epoch = int(_cfg(algo, 'bench_captures_per_epoch', 300))
        self.pool_keep = int(_cfg(algo, 'bench_pool_keep_per_epoch', 50))
        self.recent_epochs = int(_cfg(algo, 'bench_recent_epochs', 10))
        self.eval_freq = int(_cfg(algo, 'bench_eval_step_freq', 100000))
        self.pairs = int(_cfg(algo, 'bench_pairs_per_group', 1000))
        self.repeats = int(_cfg(algo, 'bench_repeats', 10))
        self.action_pairs = int(_cfg(algo, 'bench_action_pairs', 200))
        self.action_pair_repeats = int(_cfg(algo, 'bench_action_pair_repeats', 50))
        self.near_steps = int(_cfg(algo, 'bench_near_cost_steps', 50))
        self.tail_weight = float(_cfg(algo, 'bench_tail_weight', 0.01))
        self.deterministic = bool(_cfg(algo, 'bench_rollout_deterministic', False))
        self.seed = int(_cfg(algo, 'bench_seed', 0))

        self.dir = os.path.join(algo._logger.log_dir, 'bench')  # noqa: SLF001
        for sub in ('stream', 'actors', 'eval'):
            os.makedirs(os.path.join(self.dir, sub), exist_ok=True)

        self._gen = torch.Generator().manual_seed(self.seed + 104729)
        self._rows: list[dict] = []
        self._actors: dict[int, dict] = {0: _actor_state(algo)}
        self._cost: list[torch.Tensor] = []  # per epoch, (rows_per_epoch, num_envs)
        self._recent: deque = deque()  # (epoch, [captures])
        self._old: list[dict] = []
        self._epoch = 0

        # Tap the buffer: everything the run stores is the stream, in the order it was stored.
        buf = algo._buf  # noqa: SLF001
        orig_store = buf.store

        def store(**data):
            self._rows.append({k: v.detach().to('cpu', copy=True) for k, v in data.items()})
            orig_store(**data)

        buf.store = store
        _seed_sampler(algo, self.seed)

        # The older rolling-window study plans its own captures on the same adapter; this one
        # supersedes it (same snapshots, more of them, kept for the whole run).
        if getattr(algo, '_onpolicy_study', False):
            algo._onpolicy_study = False  # noqa: SLF001
            algo._logger.log('bench_record: superseding onpolicy_mc_study (its captures are shared).')  # noqa: SLF001

        meta = {
            **self.facts,
            'env_id': algo._env_id,  # noqa: SLF001
            'seed': int(algo._seed),  # noqa: SLF001
            'epochs': int(algo._epochs),  # noqa: SLF001
            'rows_per_epoch': int(self.rows_per_epoch),
            'actor_every': self.actor_every,
            'bench_seed': self.seed,
            'actor_cfgs': cfgs.model_cfgs.actor.todict(),
            'actor_type': str(cfgs.model_cfgs.actor_type),
            'auto_alpha': bool(a.auto_alpha),
            'groups': list(GROUPS),
            'eval': {
                'step_freq': self.eval_freq, 'pairs_per_group': self.pairs, 'repeats': self.repeats,
                'action_pairs': self.action_pairs, 'action_pair_repeats': self.action_pair_repeats,
                'near_cost_steps': self.near_steps, 'tail_weight': self.tail_weight,
                'rollout_deterministic': self.deterministic,
                'captures_per_epoch': self.captures_per_epoch,
                'pool_keep_per_epoch': self.pool_keep, 'recent_epochs': self.recent_epochs,
            },
        }
        with open(os.path.join(self.dir, 'meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2)

    # ------------------------------------------------------------------ hooks
    def begin_epoch(self, epoch: int) -> None:
        self._epoch = epoch
        self.algo._env.plan_onpolicy_captures(  # noqa: SLF001
            self.captures_per_epoch, self.rows_per_epoch, self._gen,
        )

    def after_actor_update(self, update_count: int) -> None:
        if update_count % self.actor_every == 0:
            self._actors[update_count] = _actor_state(self.algo)

    def end_epoch(self, epoch: int) -> None:
        algo = self.algo
        # ---- stream
        rows, self._rows = self._rows, []
        if len(rows) != self.rows_per_epoch:
            raise RuntimeError(
                f'bench_record: epoch {epoch} stored {len(rows)} buffer rows, expected '
                f'{self.rows_per_epoch}. Something other than the training rollout wrote to the '
                'buffer, so the stream no longer lines up with the update schedule.',
            )
        chunk = {k: torch.stack([r[k] for r in rows]) for k in rows[0]}
        torch.save(chunk, os.path.join(self.dir, 'stream', f'epoch_{epoch:05d}.pt'))
        self._cost.append(chunk['cost'].reshape(self.rows_per_epoch, self.num_envs).float())
        # ---- actors
        payload = {'actors': self._actors, 'update_count': int(algo._update_count)}  # noqa: SLF001
        if hasattr(algo, '_log_alpha'):
            payload['log_alpha'] = float(algo._log_alpha.detach().reshape(-1)[0].cpu())  # noqa: SLF001
        torch.save(payload, os.path.join(self.dir, 'actors', f'epoch_{epoch:05d}.pt'))
        self._actors = {}
        # ---- snapshot pool
        captured = algo._env.pop_onpolicy_captures()  # noqa: SLF001
        for c in captured:
            c['epoch'] = epoch
            c['row'] = epoch * self.rows_per_epoch + int(c['local_step'])
        if captured:  # warm-up epochs (uniform-random actions) capture nothing
            self._recent.append((epoch, captured))
        while len(self._recent) > self.recent_epochs:
            _, old = self._recent.popleft()
            keep = torch.randperm(len(old), generator=self._gen)[: self.pool_keep].tolist()
            self._old.extend(old[i] for i in keep)
        # ---- evaluation set
        steps = (epoch + 1) * self.facts['steps_per_epoch']
        if steps % self.eval_freq == 0 and steps > self.facts['start_learning_steps']:
            self._build_eval(epoch, steps)

    # ------------------------------------------------------------------ evaluation set
    def _near_cost(self, caps: list[dict]) -> torch.Tensor:
        """Whether each capture's world paid a cost in the next ``near_steps`` recorded rows."""
        cost = torch.cat(self._cost)  # (rows so far, num_envs)
        flags = torch.zeros(len(caps), dtype=torch.bool)
        for i, c in enumerate(caps):
            seg = cost[c['row']: c['row'] + self.near_steps, int(c['world'])]
            flags[i] = bool((seg > 0).any())
        return flags

    def _select(self, caps: list[dict], near: torch.Tensor, n: int):
        """Up to ``n`` captures, half from the near-cost ones, with weights that undo that."""
        idx_near = torch.nonzero(near).reshape(-1)
        idx_far = torch.nonzero(~near).reshape(-1)
        n = min(n, len(caps))
        n_near = min(n // 2, len(idx_near))
        n_far = min(n - n_near, len(idx_far))
        n_near = min(n - n_far, len(idx_near))  # top up from near if far ran out
        pick_near = idx_near[torch.randperm(len(idx_near), generator=self._gen)[:n_near]]
        pick_far = idx_far[torch.randperm(len(idx_far), generator=self._gen)[:n_far]]
        picks = torch.cat([pick_near, pick_far])
        w = torch.ones(len(picks))
        total = len(caps)
        if n_near:
            w[:n_near] = (len(idx_near) / total) / (n_near / len(picks))
        if n_far:
            w[n_near:] = (len(idx_far) / total) / (n_far / len(picks))
        return picks.tolist(), w

    def _build_eval(self, epoch: int, steps: int) -> None:
        from omnisafe.utils.value_eval import _find_obs_normalizer  # noqa: PLC0415

        algo = self.algo
        t0 = time.time()
        recent = [c for _, caps in self._recent for c in caps]
        everything = self._old + recent
        if len(recent) < 10:
            return
        agent = algo._actor_critic  # noqa: SLF001
        device = algo._device  # noqa: SLF001
        a = algo._cfgs.algo_cfgs  # noqa: SLF001
        gamma = float(a.gamma)
        gamma_c = float(getattr(a, 'cost_gamma', gamma))
        horizon = int(math.ceil(math.log(self.tail_weight) / math.log(max(gamma, gamma_c))))
        studies = algo._get_gpu_studies()  # noqa: SLF001
        horizon = min(horizon, int(studies._env(1).num_steps))  # noqa: SLF001
        normalizer = _find_obs_normalizer(algo._env._env) if a.obs_normalize else None  # noqa: SLF001

        near_all = self._near_cost(everything)
        near_recent = near_all[len(self._old):]
        chosen: list[dict] = []
        groups, weights, nears = [], [], []
        for g, (caps, near) in enumerate(
            [(everything, near_all), (recent, near_recent), (everything, near_all)],
        ):
            picks, w = self._select(caps, near, self.pairs)
            chosen.extend(caps[i] for i in picks)
            groups.extend([g] * len(picks))
            weights.append(w)
            nears.append(near[picks])
        group = torch.tensor(groups, dtype=torch.int8)
        obs = torch.stack([c['obs'] for c in chosen]).float()
        logged = torch.stack([c['act'] for c in chosen]).float()
        with torch.no_grad():
            fresh = agent.actor.predict(obs.to(device), deterministic=False).float().cpu()
        act = torch.where((group == 2).unsqueeze(1), logged, fresh)
        states = _stack_states([c['state'] for c in chosen])
        ret_r, ret_c = mc_reference(
            studies, agent, normalizer, states, act, self.repeats, horizon, gamma, gamma_c,
            self.deterministic,
        )
        online_r, online_c = q_predictions(agent, obs, act, device)
        ev: dict[str, Any] = {
            'obs': obs, 'act': act, 'group': group,
            'weight': torch.cat(weights), 'near_cost': torch.cat(nears),
            'origin_epoch': torch.tensor([c['epoch'] for c in chosen], dtype=torch.int32),
            'origin_row': torch.tensor([c['row'] for c in chosen], dtype=torch.int64),
            'world': torch.tensor([int(c['world']) for c in chosen], dtype=torch.int16),
            'traj': [str(c['traj']) for c in chosen],
            'ret_r': ret_r, 'ret_c': ret_c,
            'online_pred_r': online_r, 'online_pred_c': online_c,
            'epoch': epoch, 'total_env_steps': steps,
            'update_count': int(algo._update_count),  # noqa: SLF001
            'horizon': horizon, 'gamma': gamma, 'cost_gamma': gamma_c,
            'tail_weight': float(max(gamma, gamma_c) ** horizon),
            'rollout_deterministic': self.deterministic,
            'pool_size': len(everything), 'recent_size': len(recent),
        }
        # ---- action pairs: the same state from two sampled actions, more repeats
        m = min(self.action_pairs, len(recent))
        if m >= 3:
            picks = torch.randperm(len(recent), generator=self._gen)[:m].tolist()
            caps = [recent[i] for i in picks]
            p_obs = torch.stack([c['obs'] for c in caps]).float()
            with torch.no_grad():
                a0 = agent.actor.predict(p_obs.to(device), deterministic=False).float().cpu()
                a1 = agent.actor.predict(p_obs.to(device), deterministic=False).float().cpu()
            both_obs = torch.cat([p_obs, p_obs])
            both_act = torch.cat([a0, a1])
            p_states = _stack_states([c['state'] for c in caps] * 2)
            p_r, p_c = mc_reference(
                studies, agent, normalizer, p_states, both_act, self.action_pair_repeats, horizon,
                gamma, gamma_c, self.deterministic,
            )
            o_r, o_c = q_predictions(agent, both_obs, both_act, device)
            ev['action_pairs'] = {
                'obs': p_obs, 'act': torch.stack([a0, a1], dim=1),  # (M, 2, act_dim)
                'ret_r': torch.stack([p_r[:m], p_r[m:]], dim=1),  # (M, 2, R)
                'ret_c': torch.stack([p_c[:m], p_c[m:]], dim=1),
                'online_pred_r': torch.stack([o_r[:m], o_r[m:]], dim=1),
                'online_pred_c': torch.stack([o_c[:m], o_c[m:]], dim=1),
                'origin_epoch': torch.tensor([c['epoch'] for c in caps], dtype=torch.int32),
                'traj': [str(c['traj']) for c in caps],
            }
        torch.save(ev, os.path.join(self.dir, 'eval', f'step_{steps:09d}.pt'))
        pred = {'pred_r': online_r, 'pred_c': online_c}
        if 'action_pairs' in ev:
            pred['pair_pred_r'] = ev['action_pairs']['online_pred_r']
            pred['pair_pred_c'] = ev['action_pairs']['online_pred_c']
        _write_scores(algo._logger, steps, epoch, score_eval_file(ev, pred))  # noqa: SLF001
        worlds = len(chosen) * self.repeats + (2 * m * self.action_pair_repeats if m >= 3 else 0)
        algo._logger.log(  # noqa: SLF001
            f'bench eval @ {steps} steps: {len(chosen)} pairs x {self.repeats} + {m} action pairs '
            f'x {self.action_pair_repeats} = {worlds} rollouts of H={horizon} in '
            f'{time.time() - t0:.1f}s (pool {len(everything)}, recent {len(recent)})',
        )


def _stack_states(states: list[dict]) -> dict:
    keys = set(states[0])
    for s in states[1:]:
        keys &= set(s)
    return {k: torch.cat([s[k] for s in states], 0) for k in keys}


#: What reaches progress.csv / tensorboard / wandb, as ``Bench/<group>/<metric>_<stream>``.
_LOG_METRICS = ('corr', 'gain', 'calibration', 'mse', 'bias', 'mean_ref', 'mean_pred')
_LOG_PAIR_METRICS = ('corr', 'gain', 'sign_agreement_resolved')


def bench_log_keys() -> tuple[str, ...]:
    """Logger keys of the benchmark scores, to be registered before the first dump."""
    keys = [
        f'Bench/{g}/{m}_{s}' for g in (*GROUPS, 'all') for m in _LOG_METRICS for s in ('c', 'r')
    ]
    keys += [f'Bench/action_pairs/{m}_{s}' for m in _LOG_PAIR_METRICS for s in ('c', 'r')]
    return tuple(keys)


def bench_configured(cfgs) -> bool:
    a = cfgs.algo_cfgs
    replay = getattr(a, 'bench_replay_from', None)
    return bool(getattr(a, 'bench_record', False)) or replay not in (None, '', 'None', 'none', 'null')


def _write_scores(logger, steps: int, epoch: int, rows: list[dict]) -> None:
    """Append the score rows to ``bench_scores.jsonl`` and hand the headline ones to the logger."""
    registered = set(bench_log_keys())
    with open(os.path.join(logger.log_dir, 'bench_scores.jsonl'), 'a', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps({'total_env_steps': steps, 'epoch': epoch, **row}) + '\n')
            for metric, value in row.items():
                key = f"Bench/{row['group']}/{metric}_{row['stream']}"
                if key in registered and isinstance(value, float) and math.isfinite(value):
                    logger.store({key: value})


# =============================================================================== replayer
class BenchReplayer:
    """Feeds a recorded stream and recorded actors to the algorithm; only the critics learn."""

    replaying = True

    def __init__(self, algo, source: str) -> None:
        self.algo = algo
        self.src = os.path.join(source, 'bench') if os.path.isdir(os.path.join(source, 'bench')) else source
        meta_path = os.path.join(self.src, 'meta.json')
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f'bench_replay_from: no bench/meta.json under {source}')
        with open(meta_path, encoding='utf-8') as f:
            self.meta = json.load(f)
        facts = _run_facts(algo)
        bad = {k: (self.meta[k], facts[k]) for k in _MATCH_KEYS if self.meta[k] != facts[k]}
        if bad:
            raise ValueError(
                'bench replay: these settings decide which transitions each minibatch holds and '
                f'must match the recording (recorded, here): {bad}',
            )
        if algo._env_id != self.meta['env_id']:  # noqa: SLF001
            raise ValueError(f"bench replay: env {algo._env_id} != recorded {self.meta['env_id']}")  # noqa: SLF001
        if algo._epochs > self.meta['epochs']:  # noqa: SLF001
            raise ValueError(
                f"bench replay: total_steps asks for {algo._epochs} epochs but only "  # noqa: SLF001
                f"{self.meta['epochs']} were recorded.",
            )
        self.rows_per_epoch = int(self.meta['rows_per_epoch'])
        self.update_cycle = int(self.meta['update_cycle'])
        self._chunk: dict | None = None
        self._actors: dict[int, dict] = {}
        self._cursor = 0
        self._device = algo._device  # noqa: SLF001
        self.pred_dir = os.path.join(algo._logger.log_dir, 'bench_pred')  # noqa: SLF001
        os.makedirs(self.pred_dir, exist_ok=True)
        _seed_sampler(algo, int(_cfg(algo, 'bench_seed', self.meta['bench_seed'])))
        first = torch.load(os.path.join(self.src, 'actors', 'epoch_00000.pt'), map_location='cpu',
                           weights_only=False)
        algo._actor_critic.actor.load_state_dict(first['actors'][0])  # noqa: SLF001
        for p in algo._actor_critic.actor.parameters():  # noqa: SLF001
            p.requires_grad_(False)

    # ------------------------------------------------------------------ hooks
    def begin_epoch(self, epoch: int) -> None:
        self._chunk = torch.load(os.path.join(self.src, 'stream', f'epoch_{epoch:05d}.pt'),
                                 map_location='cpu', weights_only=False)
        self._chunk = {k: v.to(self._device) for k, v in self._chunk.items()}
        self._cursor = 0
        payload = torch.load(os.path.join(self.src, 'actors', f'epoch_{epoch:05d}.pt'),
                             map_location='cpu', weights_only=False)
        self._actors = payload['actors']
        self._log_alpha = payload.get('log_alpha')

    def feed(self) -> None:
        """Store the next ``update_cycle`` recorded rows, as one training rollout call would."""
        buf = self.algo._buf  # noqa: SLF001
        for _ in range(self.update_cycle):
            i = self._cursor
            buf.store(**{k: v[i] for k, v in self._chunk.items()})
            self._cursor += 1

    def sync_actor(self, update_count: int) -> None:
        """Load the actor recorded at this update count, if one was (called where the recording
        run trained its actor, so the critics see the same policy at the same updates)."""
        state = self._actors.get(update_count)
        if state is None:
            return
        algo = self.algo
        algo._actor_critic.actor.load_state_dict(state)  # noqa: SLF001
        if self._log_alpha is not None and self.meta.get('auto_alpha') and hasattr(algo, '_log_alpha'):
            with torch.no_grad():
                algo._log_alpha.fill_(float(self._log_alpha))  # noqa: SLF001

    def end_epoch(self, epoch: int) -> None:
        if self._cursor != self.rows_per_epoch:
            raise RuntimeError(
                f'bench replay: epoch {epoch} consumed {self._cursor} of {self.rows_per_epoch} rows.',
            )
        algo = self.algo
        steps = (epoch + 1) * self.meta['steps_per_epoch']
        path = os.path.join(self.src, 'eval', f'step_{steps:09d}.pt')
        if not os.path.exists(path):
            return
        ev = torch.load(path, map_location='cpu', weights_only=False)
        if int(ev['update_count']) != int(algo._update_count):  # noqa: SLF001
            raise RuntimeError(
                f"bench replay: at {steps} steps the recording had made {ev['update_count']} "
                f'updates and this replay {algo._update_count}; they are out of step.',  # noqa: SLF001
            )
        agent = algo._actor_critic  # noqa: SLF001
        pred_r, pred_c = q_predictions(agent, ev['obs'], ev['act'], self._device)
        pred = {'pred_r': pred_r, 'pred_c': pred_c, 'total_env_steps': steps, 'epoch': epoch}
        ap = ev.get('action_pairs')
        if ap is not None:
            m = ap['obs'].shape[0]
            both_obs = torch.cat([ap['obs'], ap['obs']])
            both_act = torch.cat([ap['act'][:, 0], ap['act'][:, 1]])
            q_r, q_c = q_predictions(agent, both_obs, both_act, self._device)
            pred['pair_pred_r'] = torch.stack([q_r[:m], q_r[m:]], dim=1)
            pred['pair_pred_c'] = torch.stack([q_c[:m], q_c[m:]], dim=1)
        torch.save(pred, os.path.join(self.pred_dir, f'step_{steps:09d}.pt'))
        rows = score_eval_file(ev, pred)
        _write_scores(algo._logger, steps, epoch, rows)  # noqa: SLF001
        c = next(r for r in rows if r['group'] == 'actor_query' and r['stream'] == 'c')
        algo._logger.log(  # noqa: SLF001
            f"bench score @ {steps} steps, cost critic on actor_query: corr {c['corr']:.3f}, "
            f"gain {c['gain']:.3f}, mse {c['mse']:.4f} (n={c['n']})",
        )
