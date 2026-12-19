import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from secretflow_fl.ml.nn.core.torch import BaseModule

from mechanism import embedding_noise, protected_target


class ClippedSGD(torch.optim.SGD):
    def __init__(self, params, lr, max_grad_norm):
        super().__init__(params, lr=lr)
        self.max_grad_norm = max_grad_norm

    def step(self, closure=None):
        parameters = (param for group in self.param_groups for param in group["params"])
        nn.utils.clip_grad_norm_(parameters, self.max_grad_norm, error_if_nonfinite=True)
        return super().step(closure)


class FeatureModel(BaseModule):
    def __init__(self, input_width, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_width, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
        )

    def output_num(self):
        return 1

    def forward(self, features):
        return self.layers(features)


class LabelModel(BaseModule):
    def __init__(self, width, method, noise_seed):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, 1),
        )
        self.method = method
        self.rng = np.random.default_rng(noise_seed)
        self.candidates = None

    def forward(self, embedding):
        return self.layers(embedding)

    def training_step(self, batch, batch_idx, **kwargs):
        embedding, labels = batch
        logits = self(embedding)
        labels = labels.reshape_as(logits)
        probability = logits.detach().sigmoid()
        jacobian = torch.autograd.grad(logits.sum(), embedding, retain_graph=True)[0]
        gradient_zero = probability * jacobian / labels.numel()
        gradient_one = (probability - 1) * jacobian / labels.numel()
        self.candidates = (gradient_zero.detach(), gradient_one.detach())

        target = protected_target(labels, self.method, self.rng)
        loss = (F.softplus(logits) - logits * target).mean()
        if self.method.name == "gaussian":
            correction = (target - labels) * jacobian / labels.numel()
            correction += embedding_noise(jacobian, self.method.sigma, self.rng)
            loss = loss + ((embedding - embedding.detach()) * correction).sum()
        return loss
