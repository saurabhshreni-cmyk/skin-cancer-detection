"""Checks that validation PR-AUC, not validation loss, picks the best epoch.

Run from the project folder with:  python -m unittest discover -s tests -v
"""
import os
import sys
import unittest
from typing import List, Tuple
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import train_classification as training
from utils import compute_classification_metrics


def fake_epochs(epochs: List[Tuple[float, float]]) -> list:
    """Turn (val loss, val PR-AUC) pairs into what run_epoch returns: train, then val."""
    results = []
    for loss, pr_auc in epochs:
        metrics = dict(accuracy=0, precision=0, recall=0, f1=0, roc_auc=0, loss=loss, pr_auc=pr_auc)
        results += [(metrics, [], []), (metrics, [], [])]
    return results


class BestEpochTests(unittest.TestCase):
    def fit(self, epochs: List[Tuple[float, float]], patience: int = 3):
        """Run the real training loop with made-up scores. Returns best metrics, history, saves."""
        with patch.object(training, "run_epoch", side_effect=fake_epochs(epochs)), patch.object(
            training, "save_state_dict"
        ) as save, patch.multiple(config, EPOCHS=len(epochs), PATIENCE=patience):
            best, _, _, history = training.fit(None, None, None, None, None, "x.pth", "test", None)
        return best, history, save.call_count

    def test_highest_pr_auc_wins_even_when_its_loss_is_worse(self):
        best, _, saves = self.fit([(0.1, 0.20), (0.9, 0.50), (0.5, 0.30)])
        self.assertEqual(best["pr_auc"], 0.50)
        self.assertEqual(saves, 2)  # epochs 1 and 2, but not epoch 3

    def test_training_stops_when_pr_auc_stalls_even_if_loss_keeps_falling(self):
        epochs = [(0.9, 0.5), (0.8, 0.4), (0.7, 0.4), (0.6, 0.4), (0.5, 0.9)]
        best, history, _ = self.fit(epochs, patience=1)
        self.assertEqual(len(history["val_pr_auc"]), 3)
        self.assertEqual(best["pr_auc"], 0.5)

    def test_pr_auc_metric_matches_a_hand_worked_example(self):
        # Ranked: malignant, benign, malignant -> average of precision 1/1 and 2/3
        metrics = compute_classification_metrics([1, 0, 1], [0.9, 0.8, 0.7])
        self.assertAlmostEqual(metrics["pr_auc"], (1 + 2 / 3) / 2)


if __name__ == "__main__":
    unittest.main()
