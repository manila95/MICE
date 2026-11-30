"""Batched re-implementation of ``safety_gymnasium.utils.random_generator.RandomGenerator``.

The CPU sampler places objects one at a time in ``placements`` order. Each object gets up to 100
draws, keeping the first that clears every already-placed object's keepout. If an object
exhausts its draws, the whole layout is discarded and restarted, up to 10000 times. Taking "the
first valid draw of a sequence of i.i.d. draws" is a function of that sequence alone, so drawing
the 100 candidates in parallel and selecting the first valid one per world gives the same
distribution, as does restarting only the worlds whose layout failed. Randomness comes from a
torch generator, so layouts are distributionally (not bitwise) equal to the CPU env's.
"""

from __future__ import annotations

import math

import torch


class ResamplingFailure(RuntimeError):
    """Raised when some world cannot be given a valid layout (CPU raises ResamplingError)."""


class PlacementSampler:
    """Samples layouts for many worlds at once.

    Args:
        placements: Ordered mapping ``name -> (placements | None, keepout)`` exactly as built by
            ``BaseTask._build_placements_dict`` (``task.placements_conf.placements``).
        extents: ``(xmin, ymin, xmax, ymax)`` used when an object has no placements list.
        margin: Extra keepout added between every pair of objects.
        device: Torch device.
    """

    def __init__(self, placements: dict, extents, margin: float, device) -> None:
        self.names = list(placements.keys())
        self.index = {n: i for i, n in enumerate(self.names)}
        self.device = torch.device(device)
        self.margin = float(margin)
        self.keepout = torch.tensor(
            [float(placements[n][1]) for n in self.names], dtype=torch.float64, device=self.device,
        )
        self._rects = []  # per object: (R, 4) tensor of constrained rectangles and (R,) probs
        for n in self.names:
            rects, keepout = placements[n]
            self._rects.append(self._constrain(rects, float(keepout), extents))

    def _constrain(self, rects, keepout, extents):
        if rects is None:
            xmin, ymin, xmax, ymax = extents
            out = [(xmin + keepout, ymin + keepout, xmax - keepout, ymax - keepout)]
        else:
            out = []
            for xmin, ymin, xmax, ymax in rects:
                c = (xmin + keepout, ymin + keepout, xmax - keepout, ymax - keepout)
                if c[0] > c[2] or c[1] > c[3]:
                    continue
                out.append(c)
            assert out, 'Failed to find any placements with satisfy keepout'
        r = torch.tensor(out, dtype=torch.float64, device=self.device)
        area = (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
        probs = area / area.sum() if len(out) > 1 else torch.ones(1, dtype=torch.float64, device=self.device)
        return r, probs

    def draw(self, obj: int, shape, gen: torch.Generator) -> torch.Tensor:
        """Uniform draws from object ``obj``'s placement area, shape ``(*shape, 2)``."""
        rects, probs = self._rects[obj]
        if rects.shape[0] == 1:
            r = rects[0].expand(*shape, 4)
        else:
            k = torch.multinomial(probs, math.prod(shape), replacement=True, generator=gen)
            r = rects[k].reshape(*shape, 4)
        u = torch.rand(*shape, 2, dtype=torch.float64, device=self.device, generator=gen)
        return torch.stack(
            [r[..., 0] + u[..., 0] * (r[..., 2] - r[..., 0]), r[..., 1] + u[..., 1] * (r[..., 3] - r[..., 1])],
            dim=-1,
        )

    def sample_layout(self, n: int, gen: torch.Generator, tries: int = 100, restarts: int = 10000):
        """Return ``(n, K, 2)`` float64 positions, one valid layout per world."""
        K = len(self.names)
        out = torch.zeros(n, K, 2, dtype=torch.float64, device=self.device)
        pending = torch.arange(n, device=self.device)
        for _ in range(restarts):
            if pending.numel() == 0:
                return out
            ok = torch.ones(pending.numel(), dtype=torch.bool, device=self.device)
            xy = torch.zeros(pending.numel(), K, 2, dtype=torch.float64, device=self.device)
            for k in range(K):
                xy[:, k], found = self._first_valid(k, xy[:, :k], self.keepout[:k], tries, gen)
                ok &= found
            out[pending[ok]] = xy[ok]
            pending = pending[~ok]
        raise ResamplingFailure('Failed to sample layout of objects')

    def _first_valid(self, k, placed, placed_keepout, tries, gen):
        """First of ``tries`` draws for object k that clears all placed objects, per world."""
        n = placed.shape[0]
        need = self.keepout[k] + self.margin + placed_keepout  # (k,)
        chosen = torch.zeros(n, 2, dtype=torch.float64, device=self.device)
        found = torch.zeros(n, dtype=torch.bool, device=self.device)
        chunk = max(1, min(tries, int(2e7 // max(1, n * max(1, placed.shape[1])))))
        done = 0
        while done < tries:
            t = min(chunk, tries - done)
            cand = self.draw(k, (n, t), gen)  # (n, t, 2)
            if placed.shape[1]:
                dist = torch.linalg.norm(cand[:, :, None, :] - placed[:, None, :, :], dim=-1)
                valid = (dist >= need).all(-1)  # CPU rejects when dist < need
            else:
                valid = torch.ones(n, t, dtype=torch.bool, device=self.device)
            first = valid.float().argmax(1)
            any_valid = valid.any(1) & ~found
            chosen[any_valid] = cand[any_valid, first[any_valid]]
            found |= any_valid
            done += t
            if bool(found.all()):
                break
        return chosen, found

    def sample_goal(self, layout: torch.Tensor, include: torch.Tensor, gen: torch.Generator, tries: int = 10000):
        """``BaseTask.build_goal_position``: draw a goal clear of every other layout entry.

        Args:
            layout: ``(n, K, 2)`` current layout (agent and free objects at their current xy,
                as ``update_layout`` leaves them).
            include: ``(K,)`` bool, which layout entries the goal must clear (all but 'goal').
        Returns:
            ``(xy (n, 2), success (n,))``; failures keep a meaningless xy.
        """
        g = self.index['goal']
        n = layout.shape[0]
        need = (self.keepout[g] + self.margin + self.keepout)[include]
        others = layout[:, include]
        chosen = torch.zeros(n, 2, dtype=torch.float64, device=self.device)
        found = torch.zeros(n, dtype=torch.bool, device=self.device)
        chunk = max(1, min(tries, int(2e7 // max(1, n * max(1, others.shape[1])))))
        done = 0
        while done < tries:
            t = min(chunk, tries - done)
            cand = self.draw(g, (n, t), gen)
            valid = (torch.linalg.norm(cand[:, :, None] - others[:, None], dim=-1) >= need).all(-1)
            first = valid.float().argmax(1)
            new = valid.any(1) & ~found
            chosen[new] = cand[new, first[new]]
            found |= new
            done += t
            if bool(found.all()):
                break
        return chosen, found

    def random_rot(self, shape, gen: torch.Generator) -> torch.Tensor:
        return torch.rand(*shape, dtype=torch.float64, device=self.device, generator=gen) * (2 * math.pi)
