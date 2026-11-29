"""Per-dimension observation whitening, fitted by streaming and then frozen.

Statistics freeze after the first pass. Refitting during online correction would
rescale inputs underneath a policy that was already trained on the old scale.
"""

import torch


class ObservationNormalizer:
    def __init__(self, dim: int, eps: float = 1e-6, device="cpu"):
        self.dim, self.eps = dim, eps
        self.count = 0
        self.mean = torch.zeros(dim, device=device)
        self._m2 = torch.zeros(dim, device=device)  # sum of squared deviations
        self.frozen = False

    @property
    def std(self) -> torch.Tensor:
        var = self._m2 / max(self.count, 1)
        return var.sqrt() + self.eps

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> "ObservationNormalizer":
        """Merge a batch (N, dim) into the running statistics (Chan et al. parallel update)."""
        if self.frozen:
            raise RuntimeError("normalizer is frozen; statistics are fixed after stage 1")
        x = x.reshape(-1, self.dim).to(self.mean)
        n = x.shape[0]
        if n == 0:
            return self
        batch_mean = x.mean(0)
        batch_m2 = ((x - batch_mean) ** 2).sum(0)
        total = self.count + n
        delta = batch_mean - self.mean
        self.mean = self.mean + delta * n / total
        self._m2 = self._m2 + batch_m2 + delta**2 * self.count * n / total
        self.count = total
        return self

    def freeze(self) -> "ObservationNormalizer":
        self.frozen = True
        return self

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(x.device)) / self.std.to(x.device)

    def to(self, device) -> "ObservationNormalizer":
        self.mean, self._m2 = self.mean.to(device), self._m2.to(device)
        return self

    def state_dict(self) -> dict:
        return {"count": self.count, "mean": self.mean.cpu(), "m2": self._m2.cpu(), "eps": self.eps}

    @classmethod
    def from_state_dict(cls, state: dict, device="cpu") -> "ObservationNormalizer":
        norm = cls(state["mean"].numel(), eps=state["eps"], device=device)
        norm.count, norm.mean, norm._m2 = state["count"], state["mean"].to(device), state["m2"].to(device)
        return norm.freeze()
