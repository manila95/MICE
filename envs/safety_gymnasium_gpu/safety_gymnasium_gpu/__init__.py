"""GPU-parallel Safety Gymnasium (mujoco_warp physics, torch task logic).

    import safety_gymnasium_gpu as sgg
    env = sgg.make('SafetyPointGoal1-v0', num_envs=4096, device='cuda:0', seed=0)
    obs, info = env.reset()
    obs, reward, cost, terminated, truncated, info = env.step(actions)  # torch tensors
"""

from __future__ import annotations

from safety_gymnasium_gpu.layout import ResamplingFailure


def make(env_id: str, num_envs: int, device: str = 'cuda:0', seed: int = 0, autoreset: bool = True, **kwargs):
    """Build a batched GPU env for a Safety Gymnasium id (navigation or velocity)."""
    if 'Velocity' in env_id:
        from safety_gymnasium_gpu.velocity import SafetyVelocityGPU  # noqa: PLC0415

        return SafetyVelocityGPU(env_id, num_envs, device=device, seed=seed, autoreset=autoreset, **kwargs)
    from safety_gymnasium_gpu.navigation import SafetyNavigationGPU  # noqa: PLC0415

    return SafetyNavigationGPU(env_id, num_envs, device=device, seed=seed, autoreset=autoreset, **kwargs)


__all__ = ['make', 'ResamplingFailure']
