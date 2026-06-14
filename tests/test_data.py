"""Regression checks for model input conversion."""

from __future__ import annotations

import unittest

import pandas as pd

from landslide_pinn.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, model_inputs


class ModelInputsTest(unittest.TestCase):
    def test_categorical_input_uses_tensorflow_string_dtype(self) -> None:
        import tensorflow as tf

        frame = pd.DataFrame(
            {
                **{name: [1.0, 2.0] for name in NUMERIC_FEATURES},
                CATEGORICAL_FEATURES[0]: ["pC", "Ti"],
            }
        )

        inputs = model_inputs(frame)

        self.assertEqual(inputs["GLG"].dtype, tf.string)
        self.assertEqual(inputs["GLG"].shape, (2, 1))
        self.assertEqual(inputs["GLG"][0, 0].numpy().decode(), "pC")


if __name__ == "__main__":
    unittest.main()
