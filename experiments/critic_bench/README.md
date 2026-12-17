# Critic benchmark: same data, same policy, same evaluation states

Training an agent with each critic and comparing the results confounds the critic with the
data: a different critic steers the policy elsewhere, so the critics are fit on, and scored on,
different state distributions. Here one ordinary run is recorded, and every critic variant is
then trained on exactly that run's transitions, against exactly that run's policy, and scored on
exactly the same (state, action) pairs. The critics never influence the policy.

Code: `omnisafe/utils/critic_bench.py` (hooks in `off_policy/ddpg.py`, `sac.py`, `sac_lag.py`).
Settings: the `bench_*` keys in `omnisafe/configs/off-policy/SACLag.yaml`.

## 1. Record (GPU env)

    python experiments/train_mice.py --algo SACLag --env-id SafetyPointGoal1-v0 --gpu-env true \
        --seed 0 --cost-limit 10 --train_cfgs:total_steps 3000000 \
        --algo_cfgs:bench_record True --algo_cfgs:gpu_value_eval_max_worlds 32768 \
        --logger_cfgs:log_dir runs/critic_bench/rec

Training is unchanged. Under `<log_dir>/bench/` the run also writes:

| Path | Contents |
|---|---|
| `meta.json` | The settings a replay must match, and the evaluation settings |
| `stream/epoch_*.pt` | Every transition stored in the replay buffer, in order: `(rows, envs, ...)` |
| `actors/epoch_*.pt` | The actor every `bench_actor_every` updates, keyed by update count |
| `eval/step_*.pt` | Evaluation pairs and their Monte-Carlo reference, every `bench_eval_step_freq` steps |

It needs `obs_normalize`, `reward_normalize` and `cost_normalize` off, and it replaces
`onpolicy_mc_study` (same snapshots, more of them).

### The evaluation files

At each evaluation step the actor is frozen. Each pair is a simulator snapshot of a state the
training run visited; it is rolled out `bench_repeats` times (the pair's action, then the frozen
actor) for `H` steps with `gamma^H <= bench_tail_weight` (459 at gamma 0.99). The tail is dropped,
not bootstrapped, so the reference depends on no critic. Future goals are drawn independently
per repeat.

| `group` | States | Action |
|---|---|---|
| 0 `actor_query` | Uniform over everything visited so far | Sampled from the frozen actor |
| 1 `current` | Visited in the last `bench_recent_epochs` epochs | Sampled from the frozen actor |
| 2 `logged` | Uniform over everything visited so far | The action actually taken |

Half of each group comes from states with a cost in the next `bench_near_cost_steps` recorded
steps; `weight` undoes that oversampling. Fields: `obs`, `act`, `group`, `weight`, `near_cost`,
`ret_c` / `ret_r` (`(pairs, repeats)` discounted returns), `online_pred_c` / `online_pred_r` (the
recording run's own critic), `origin_epoch`, `origin_row`, `world`, `traj`, `update_count`.

`action_pairs` holds `bench_action_pairs` recent states rolled out from two sampled actions,
`bench_action_pair_repeats` times each: `act (M, 2, act_dim)`, `ret_c (M, 2, repeats)`. It scores
the difference in Q between actions at one state, which is what the actor's gradient uses.

## 2. Replay each critic variant (GPU or CPU, no simulator needed)

    python experiments/train_mice.py --algo SACLag --env-id SafetyPointGoal1-v0 \
        --seed 0 --cost-limit 10 --train_cfgs:total_steps 3000000 --device cuda:0 \
        --algo_cfgs:bench_replay_from "<recorded log_dir>" \
        --algo_cfgs:mc_value_study False --algo_cfgs:onpolicy_mc_study False \
        --logger_cfgs:log_dir runs/critic_bench/base  [critic settings for this variant]

The environment is never stepped, the actor is loaded from the recording, and the Lagrange
multiplier is not updated. Only the critics train. Every variant draws the same minibatches (the
buffer's sampler has its own generator, seeded by `bench_seed`). At each recorded evaluation step
the critic is scored: predictions go to `<log_dir>/bench_pred/step_*.pt`, summary rows to
`<log_dir>/bench_scores.jsonl`.

These must equal the recording's values, and the run refuses to start otherwise:
`vector_env_nums`, `steps_per_epoch`, `update_cycle`, `update_iters`, `start_learning_steps`,
`batch_size`, `size`, `policy_delay`, `gamma`. The actor architecture must also match.
`total_steps` may be shorter than the recording.

## 3. Compare

    python experiments/critic_bench/compare.py <recorded log_dir> \
        base=<replay log_dir> sr_rff=<replay log_dir> ... [--stream c] [--after 0.5] [--csv out.csv]

Prints correlation, gain, squared error and bias per group, with a paired bootstrap interval for
each variant's difference from `online` (the recording run's own critic). `gain` is the slope of
the prediction on the reference: 1 for a correctly scaled critic, below 1 for a compressed one.

## Things to know

* Replaying the recording's own critic settings should reproduce `online` up to seed-level
  differences; `compare.py` shows that as `base` against `online`. Run it first as a check.
* The cost critic's target bootstraps with the deterministic next action, while the reference
  rolls out the stochastic policy (what actually runs). `bench_rollout_deterministic: True`
  switches the reference to the mean action.
* The actor is stale by at most `bench_actor_every` updates between snapshots.
* The result is conditional on the recording's policy. Record a second run with a different
  critic to check a conclusion does not depend on whose policy generated the data.
