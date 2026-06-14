from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

try:
    import tensorflow as tf

    from landslide_pinn.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, model_inputs
    from landslide_pinn.model import (
        ModelConfig,
        build_improved_model,
        build_mlp_model,
        build_model,
        intermediate_model,
    )
except Exception as exc:  # pragma: no cover - depends on local TensorFlow runtime
    tf = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(tf is None, f"TensorFlow unavailable: {IMPORT_ERROR}")
class ModelVariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rows = 8
        payload: dict[str, object] = {}
        for index, name in enumerate(NUMERIC_FEATURES):
            payload[name] = np.linspace(1 + index, 2 + index, rows, dtype=np.float32)
        for index, name in enumerate(CATEGORICAL_FEATURES):
            payload[name] = [f"class_{(row + index) % 2}" for row in range(rows)]
        cls.frame = pd.DataFrame(payload)

    def test_all_variants_produce_probabilities(self) -> None:
        config = ModelConfig(depth=2, width=8, dropout=0.1)
        for builder in (build_model, build_mlp_model, build_improved_model):
            with self.subTest(builder=builder.__name__):
                model = builder(self.frame, config)
                probability = np.asarray(
                    model(model_inputs(self.frame), training=False)
                ).reshape(-1)
                self.assertEqual(probability.shape, (len(self.frame),))
                self.assertTrue(np.isfinite(probability).all())
                self.assertTrue(((probability >= 0) & (probability <= 1)).all())
                tf.keras.backend.clear_session()

    def test_improved_parameters_obey_bounds(self) -> None:
        config = ModelConfig(
            depth=2,
            width=8,
            cohesion_max_kpa_per_m=20.0,
            friction_min_degrees=20.0,
            friction_max_degrees=50.0,
        )
        model = build_improved_model(self.frame, config)
        outputs = intermediate_model(model)(
            model_inputs(self.frame), training=False
        )
        cohesion = np.asarray(outputs[0]).reshape(-1)
        friction_degrees = np.rad2deg(np.asarray(outputs[1]).reshape(-1))
        self.assertTrue(((cohesion >= 0) & (cohesion <= 20)).all())
        self.assertTrue(
            ((friction_degrees >= 20) & (friction_degrees <= 50)).all()
        )


if __name__ == "__main__":
    unittest.main()
