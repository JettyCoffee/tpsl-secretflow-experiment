import math
import unittest

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from datasets import EXPECTED_ROWS, load_dataset, preprocess, split_rows
from evaluation import attack_metrics, distance_scores, spectral_scores
from mechanism import Method, expected_sda_auc, protected_target
from models import LabelModel


class FixedRandom:
    def laplace(self, location, scale, size):
        return np.full(size, 0.3)

    def normal(self, location, scale, size):
        return np.full(size, 0.2)

    def standard_normal(self, size):
        return np.ones(size)


class TPSLTests(unittest.TestCase):
    def test_coupled_embedding_and_parameter_gradients_match_algorithm_2(self):
        torch.manual_seed(41)
        model = LabelModel(8, Method("laplace", epsilon=1), 41)
        model.rng = FixedRandom()
        embedding = torch.randn(3, 8, requires_grad=True)
        labels = torch.tensor([[0.0], [1.0], [0.0]])
        parameters = (embedding, *model.parameters())
        logits = model(embedding)
        exact = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        opposite = F.binary_cross_entropy_with_logits(logits, 1 - labels, reduction="none")
        true_gradients = torch.autograd.grad(exact.mean(), parameters, retain_graph=True)
        opposite_gradients = torch.autograd.grad(opposite.mean(), parameters)
        actual = torch.autograd.grad(model.training_step((embedding, labels), 0), parameters)
        for measured, true, other in zip(actual, true_gradients, opposite_gradients):
            torch.testing.assert_close(measured, true + 0.3 * (other - true))

    def test_plain_matches_binary_cross_entropy_on_single_sample(self):
        model = LabelModel(4, Method("plain"), 2)
        embedding = torch.randn(1, 4, requires_grad=True)
        labels = torch.ones(1, 1)
        expected = F.binary_cross_entropy_with_logits(model(embedding), labels)
        torch.testing.assert_close(model.training_step((embedding, labels[0]), 0), expected)

    def test_gaussian_cut_and_parameter_gradients_use_their_own_noise(self):
        model = LabelModel(4, Method("gaussian", sigma=1), 2)
        model.rng = FixedRandom()
        embedding = torch.randn(3, 4, requires_grad=True)
        labels = torch.tensor([[0.0], [1.0], [0.0]])
        logits = model(embedding)
        jacobian = torch.autograd.grad(logits.sum(), embedding, retain_graph=True)[0]
        ordinary = F.binary_cross_entropy_with_logits(logits, labels)
        ordinary_cut = torch.autograd.grad(ordinary, embedding, retain_graph=True)[0]
        noisy_loss = (F.softplus(logits) - logits * (labels + 0.2)).mean()
        parameters = tuple(model.parameters())
        expected_params = torch.autograd.grad(noisy_loss, parameters)
        measured_cut, *measured_params = torch.autograd.grad(
            model.training_step((embedding, labels), 0), (embedding, *parameters),
        )
        torch.testing.assert_close(measured_cut, ordinary_cut + jacobian.norm(dim=1, keepdim=True) / 3)
        for measured, expected in zip(measured_params, expected_params):
            torch.testing.assert_close(measured, expected)

    def test_coefficient_sampling_and_sda_auc(self):
        labels = torch.arange(100_000, dtype=torch.float32).remainder(2).reshape(-1, 1)
        for method in (Method("laplace", epsilon=1), Method("discrete", epsilon=1)):
            with self.subTest(method=method.name):
                mixed = protected_target(labels, method, np.random.default_rng(2026))
                target_auc = expected_sda_auc(method)
                self.assertAlmostEqual(roc_auc_score(labels.numpy(), mixed.numpy()), target_auc, delta=0.008)
                if method.name == "discrete":
                    flips = (mixed != labels).float().mean().item()
                    self.assertAlmostEqual(flips, 1 / (1 + math.e), delta=0.008)
                else:
                    self.assertAlmostEqual((mixed - labels).mean().item(), 0, delta=0.02)

    def test_sda_projects_to_the_label_axis_and_counts_degenerate_rows(self):
        candidate_zero = np.array([[2., 0.], [0., 0.], [0., 0.]])
        candidate_one = np.array([[0., 0.], [2., 0.], [0., 0.]])
        gradient = np.array([[1.5, 9.], [1.5, 9.], [0., 0.]])
        scores, ties = distance_scores(gradient, (candidate_zero, candidate_one))
        np.testing.assert_array_equal(scores, [0.25, 0.75, 0.5])
        self.assertEqual(ties, 1)
        np.testing.assert_allclose(spectral_scores(np.array([[0., 0.], [2., 0.], [4., 0.]])), [2, 0, 2])

    def test_roc_scores_check_batch_alignment(self):
        labels = np.array([0, 1, 1, 0])
        norms = [np.array([0., 0.5]), np.array([0.5, 0.])]
        batches = [(scores, scores * 2, 0) for scores in norms]
        self.assertEqual(attack_metrics(labels, norms, batches, 2, False)["norm_auc"], 1)
        with self.assertRaises(ValueError):
            attack_metrics(labels, norms[:1], batches, 2, False)

    def test_data_sizes_and_split_are_repeatable_and_disjoint(self):
        for name, rows in EXPECTED_ROWS.items():
            with self.subTest(dataset=name):
                train, test = split_rows(rows, 2026)
                self.assertEqual(len(np.unique(np.r_[train, test])), rows)
                np.testing.assert_array_equal(train, split_rows(rows, 2026)[0])
                train_x, test_x, train_y, test_y, info = load_dataset(name, 2026)
                train_x, test_x, width = preprocess(train_x, test_x)
                self.assertEqual(len(train_x), len(train_y))
                self.assertEqual(len(test_x), len(test_y))
                self.assertEqual(info["rows"], rows)
                self.assertEqual(train_x.dtype, np.float32)
                self.assertEqual(width, test_x.shape[1])


if __name__ == "__main__":
    unittest.main()
