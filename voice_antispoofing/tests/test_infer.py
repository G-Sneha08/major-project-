import unittest
from unittest.mock import patch
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import infer


class FakeSVM:
    def __init__(self, classes):
        self.classes_ = np.asarray(classes)


class FakeModel:
    def __init__(self, classes, score):
        self.named_steps = {"svm": FakeSVM(classes)}
        self.score = score

    def decision_function(self, _features):
        return np.asarray([self.score])


class VoiceInferenceTests(unittest.TestCase):
    def test_positive_spoof_score_at_threshold_rejects(self):
        model = FakeModel(["genuine", "spoof"], infer.THRESHOLD)
        with patch.object(infer, "_load_model", return_value=(model, ["genuine", "spoof"])), patch.object(
            infer.librosa.feature,
            "mfcc",
            return_value=np.ones((13, 2), dtype=np.float32),
        ):
            result = infer._result(np.ones(16000, dtype=np.float32))

        self.assertFalse(result["is_genuine"])
        self.assertEqual(result["prediction"], "spoof")
        self.assertEqual(result["threshold"], 0.077554)

    def test_spoof_score_direction_is_normalized_to_spoof_positive(self):
        model = FakeModel(["spoof", "genuine"], -0.2)
        with patch.object(infer, "_load_model", return_value=(model, ["spoof", "genuine"])), patch.object(
            infer.librosa.feature,
            "mfcc",
            return_value=np.ones((13, 2), dtype=np.float32),
        ):
            result = infer._result(np.ones(16000, dtype=np.float32))

        self.assertFalse(result["is_genuine"])
        self.assertEqual(result["prediction"], "spoof")
        self.assertAlmostEqual(result["score"], 0.2)


if __name__ == "__main__":
    unittest.main()
