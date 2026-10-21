"""Weighted candidate cross-entropy and valid metrics."""
import math

import torch


def weighted_loss(logits, labels, weights=None):
    """Mean over the batch of `weight_i * CE_i`. Nimble's reference has no weights; `weights=None` reproduces it exactly."""
    ce = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    if not torch.isfinite(ce).all():
        raise FloatingPointError("Non-finite candidate loss")
    loss = ce.mean() if weights is None else (ce * weights.to(ce.dtype)).mean()
    return loss, ce.mean().detach()


def binary_metrics(probabilities, labels, eps=1e-15):
    """Log loss and Brier of P(true) against 0/1 labels (same definitions as the Phase 3 report), with n."""
    n = len(labels)
    if n == 0:
        return {"n": 0, "log_loss": None, "brier": None, "mean_p": None}
    ll = sum(-(y * math.log(min(max(p, eps), 1 - eps)) + (1 - y) * math.log(1 - min(max(p, eps), 1 - eps))) for p, y in zip(probabilities, labels))
    br = sum((p - y) ** 2 for p, y in zip(probabilities, labels))
    return {"n": n, "log_loss": ll / n, "brier": br / n, "mean_p": sum(probabilities) / n}


class EarlyStopping:
    """Stops when valid log loss has not improved for `patience` consecutive validations. patience=0 disables it."""

    def __init__(self, patience):
        self.patience, self.best, self.best_step, self.bad = patience, math.inf, None, 0

    def update(self, value, step):
        """Returns (improved, should_stop)."""
        if value < self.best:
            self.best, self.best_step, self.bad = value, step, 0
            return True, False
        self.bad += 1
        return False, bool(self.patience) and self.bad >= self.patience
