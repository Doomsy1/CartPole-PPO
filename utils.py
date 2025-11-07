import math


def make_one_cycle_schedule(min_lr, max_lr, final_lr, pct_warmup=0.3):

    pct_warmup = max(1e-6, min(1 - 1e-6, pct_warmup))

    def schedule(progress_remaining):
        progress = 1.0 - progress_remaining
        if progress < 0.0:
            progress = 0.0
        if progress > 1.0:
            progress = 1.0

        if progress < pct_warmup:
            fraction = progress / pct_warmup
            return min_lr + (max_lr - min_lr) * fraction

        fraction = (progress - pct_warmup) / (1.0 - pct_warmup)
        fraction = min(max(fraction, 0.0), 1.0)

        scale = 0.5 * (1.0 + math.cos(math.pi * fraction))
        return final_lr + (max_lr - final_lr) * scale

    return schedule
