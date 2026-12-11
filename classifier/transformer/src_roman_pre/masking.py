# masking.py
import torch

BLOCK_DAYS = 5.0  # length of a hidden block of nights (days)


def night_mask(
    t: torch.Tensor,
    point_mask: torch.Tensor,
    generator: torch.Generator,
    frac: float = 0.30,
    night_gap: float = 0.5,
    min_visible_nights: int = 3,
    min_visible_points: int = 10,
) -> torch.Tensor:
    """Select BLOCKS of consecutive observing nights to hide, independently for each object."""
    if t.shape != point_mask.shape or t.ndim != 2:
        raise ValueError("t and point_mask must have matching [B, N] shapes")
    if not 0 <= frac <= 1:
        raise ValueError("frac must be between 0 and 1")
    if night_gap < 0 or min_visible_nights < 0 or min_visible_points < 0:
        raise ValueError("night_gap and visibility floors must be nonnegative")

    hidden = torch.zeros_like(point_mask, dtype=torch.bool)
    for row in range(t.shape[0]):
        real = point_mask[row].nonzero(as_tuple=True)[0]
        if real.numel() == 0:
            continue

        times = t[row, real]
        starts = torch.cat(
            (
                torch.ones(1, dtype=torch.bool, device=t.device),
                times[1:] - times[:-1] > night_gap,
            )
        )
        night_ids = starts.cumsum(dim=0) - 1
        n_nights = int(night_ids[-1].item()) + 1
        target = min(
            round(frac * n_nights),
            max(0, n_nights - min_visible_nights),
        )
        if target == 0 or real.numel() < min_visible_points:
            continue

        # Block masking: a randomly chosen night and every other night that STARTS within
        # BLOCK_DAYS after it are hidden together, until at least `target` nights are hidden; a block that would break
        # the visibility floors is skipped. Hidden data must then be predicted from other cycles, not neighbouring nights.
        counts = [int((night_ids == n).sum().item()) for n in range(n_nights)]
        night_start = [float(times[night_ids == n].min().item()) for n in range(n_nights)]
        order = torch.randperm(n_nights, generator=generator).tolist()
        visible_points = int(real.numel())
        visible_nights = n_nights
        chosen = set()
        for seed_night in order:
            if len(chosen) >= target:
                break
            if seed_night in chosen:
                continue
            t0 = night_start[seed_night]
            block = [n for n in range(n_nights)
                     if n not in chosen and t0 <= night_start[n] < t0 + BLOCK_DAYS]
            points = sum(counts[n] for n in block)
            if (visible_points - points < min_visible_points
                    or visible_nights - len(block) < min_visible_nights):
                continue
            chosen.update(block)
            visible_points -= points
            visible_nights -= len(block)
        selected = sorted(chosen)

        for night in selected:
            hidden[row, real[night_ids == night]] = True

    return hidden


BLOCK_FRAC = 0.05  # Roman: length of a hidden time block, as a fraction of the light curve's span


def block_mask(
    t: torch.Tensor,
    point_mask: torch.Tensor,
    generator: torch.Generator,
    frac: float = 0.30,
    block_frac: float = BLOCK_FRAC,
    min_visible_points: int = 10,
    max_tries: int = 200,
) -> torch.Tensor:
    """Roman masking: hide contiguous time blocks of block_frac x span, independently for each object, until at least
    frac of its points are hidden. A block that would leave fewer than min_visible_points visible is skipped. Roman
    samples almost continuously (2-11 min), so DP2's blocks of nights do not exist; hidden data must still be predicted
    from other cycles, not from neighbouring points."""
    if t.shape != point_mask.shape or t.ndim != 2:
        raise ValueError("t and point_mask must have matching [B, N] shapes")
    if not 0 <= frac <= 1 or not 0 < block_frac <= 1:
        raise ValueError("frac must be in [0, 1] and block_frac in (0, 1]")
    hidden = torch.zeros_like(point_mask, dtype=torch.bool)
    for row in range(t.shape[0]):
        real = point_mask[row].nonzero(as_tuple=True)[0]
        n_real = int(real.numel())
        target = round(frac * n_real)
        if target == 0 or n_real < min_visible_points:
            continue
        times = t[row, real]
        width = block_frac * float(times.max() - times.min())
        chosen = torch.zeros(n_real, dtype=torch.bool)
        for _ in range(max_tries):
            if int(chosen.sum()) >= target:
                break
            start = float(times[int(torch.randint(n_real, (1,), generator=generator))])
            block = (times >= start) & (times < start + width) & ~chosen
            if n_real - int(chosen.sum()) - int(block.sum()) < min_visible_points:
                continue
            chosen |= block
        hidden[row, real[chosen]] = True
    return hidden
