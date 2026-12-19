import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from secretflow_fl.ml.nn.callbacks.callback import Callback
from secretflow_fl.ml.nn.sl.attacks.norm_torch import NormAttack


class FeaturePartyNormAttack(NormAttack):
    """Adapt the official hook to a single base network's bare gradient tensor."""

    def on_agglayer_backward_end(self, gradients=None):
        super().on_agglayer_backward_end({self.attack_party: [gradients[self.attack_party]]})


def read_candidates(worker):
    return tuple(gradient.cpu().numpy() for gradient in worker.model_fuse.candidates)


def spectral_scores(gradient):
    centered = gradient - gradient.mean(axis=0)
    _, vectors = np.linalg.eigh(centered.T @ centered)
    return np.abs(centered @ vectors[:, -1])


def distance_scores(gradient, candidates):
    gradient_zero, gradient_one = (value.astype(np.float64) for value in candidates)
    direction = gradient_one - gradient_zero
    separation = np.sum(direction ** 2, axis=1)
    projection = np.sum((gradient - gradient_zero) * direction, axis=1)
    score = np.full(len(gradient), 0.5)
    np.divide(projection, separation, out=score, where=separation > 0)
    return score.round(5), int(np.count_nonzero(separation == 0))


def score_batch(worker, gradient, candidates):
    gradient = gradient.detach().cpu().numpy().astype(np.float64)
    distance, ties = distance_scores(gradient, candidates)
    return spectral_scores(gradient), distance, ties


class PaperAttacks(Callback):
    def __init__(self, feature_party):
        super().__init__()
        self.feature_party = feature_party
        self.batches = []

    def on_agglayer_backward_end(self, gradients=None):
        candidates = self._workers[self.device_y].apply(read_candidates).to(self.feature_party)
        batch = self._workers[self.feature_party].apply(
            score_batch, gradients[self.feature_party], candidates,
        )
        self.batches.append(batch.to(self.device_y))


def attack_metrics(labels, norms, batches, batch_size, reverse_norm):
    labels = labels.ravel()
    expected_sizes = [min(batch_size, len(labels) - start)
                      for start in range(0, len(labels), batch_size)]
    if (len(norms) != len(expected_sizes) or len(batches) != len(expected_sizes)
            or [np.asarray(value).size for value in norms] != expected_sizes
            or [len(value[0]) for value in batches] != expected_sizes
            or [len(value[1]) for value in batches] != expected_sizes):
        raise ValueError("Attack batches do not match the label rows")
    norm = np.concatenate([size * np.asarray(value).ravel()
                           for size, value in zip(expected_sizes, norms)])
    spectral = np.concatenate([size * value[0] for size, value in zip(expected_sizes, batches)])
    distance = np.concatenate([value[1] for value in batches])
    return {
        "norm_auc": float(roc_auc_score(1 - labels if reverse_norm else labels, norm)),
        "spectral_auc": float(roc_auc_score(labels, spectral)),
        "sda_auc": float(roc_auc_score(labels, distance)),
        "sda_zero_separation": sum(value[2] for value in batches),
        "attack_rows": len(labels),
        "attack_batches": len(batches),
    }


def utility_metrics(labels, predictions):
    labels = labels.ravel()
    logits = np.concatenate([value.detach().cpu().numpy().ravel() for value in predictions])
    if labels.shape != logits.shape or not np.isfinite(logits).all():
        raise ValueError("Test predictions do not match the label rows or contain nonfinite values")
    probability = expit(logits.astype(np.float64))
    return {
        "test_auc": float(roc_auc_score(labels, logits)),
        "test_ap": float(average_precision_score(labels, logits)),
        "test_bce": float(log_loss(labels, probability)),
    }
