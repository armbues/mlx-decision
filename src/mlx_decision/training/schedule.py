"""The learning rate over a run, shared by the kinds that train in steps (head,
finetune, lora)."""

import mlx.core as mx

WARMUP = 0.05


def learning_rates(rate: float, total: int):
    """The learning rate at each of ``total`` steps: up to ``rate`` over the
    first ``WARMUP`` share (the first step already above zero, so a run of one
    step trains), then linear decay towards zero (the last step above it)."""
    warmup = max(1, round(total * WARMUP))
    rest = max(1, total - warmup)

    def at(step):
        step = mx.array(step, mx.float32)
        rising = rate * (step + 1) / warmup
        falling = rate * (total - step) / rest
        return mx.where(step < warmup, rising, mx.minimum(falling, rate))

    return at
