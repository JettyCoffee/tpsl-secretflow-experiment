import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Method:
    name: str
    epsilon: float | None = None
    sigma: float | None = None

    def __post_init__(self):
        if self.name in {"laplace", "discrete"}:
            if self.epsilon is None or not math.isfinite(self.epsilon) or self.epsilon <= 0:
                raise ValueError("TPSL requires finite epsilon > 0")
        elif self.name == "gaussian":
            if self.sigma is None or not math.isfinite(self.sigma) or self.sigma <= 0:
                raise ValueError("The Gaussian comparator requires finite sigma > 0")
        elif self.name != "plain":
            raise ValueError(f"Unknown method: {self.name}")


def protected_target(labels, method, rng):
    """Return the coefficient of the label-1 gradient after GradPerturb."""
    if method.name == "laplace":
        noise = rng.laplace(0.0, 1.0 / method.epsilon, size=labels.shape)
        return labels + labels.new_tensor(noise) * (1 - 2 * labels)
    if method.name == "discrete":
        odds = math.exp(-method.epsilon)
        flips = rng.random(labels.shape) < odds / (1 + odds)
        return torch.where(torch.as_tensor(flips, device=labels.device), 1 - labels, labels)
    if method.name == "gaussian":
        return labels + labels.new_tensor(rng.normal(0, method.sigma, size=labels.shape))
    return labels


def embedding_noise(jacobian, sigma, rng):
    """Scale isotropic noise by the per-row separation of the two candidate gradients."""
    separation = torch.linalg.vector_norm(jacobian, dim=1, keepdim=True)
    normal = jacobian.new_tensor(rng.standard_normal(jacobian.shape))
    return normal * (sigma * separation / len(jacobian))


def expected_sda_auc(method):
    if method.name == "plain":
        return 1.0
    if method.name == "laplace":
        epsilon = method.epsilon
        return 1 - (2 + epsilon) * math.exp(-epsilon) / 4
    if method.name == "discrete":
        return 1 / (1 + math.exp(-method.epsilon))
    return 0.5 * (1 + math.erf(1 / (2 * method.sigma)))
