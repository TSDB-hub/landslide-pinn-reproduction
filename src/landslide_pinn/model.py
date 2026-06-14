"""TensorFlow implementation of the public repository model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


@dataclass(frozen=True)
class ModelConfig:
    depth: int = 12
    width: int = 64
    dropout: float = 0.0
    learning_rate: float = 1e-4
    decay_steps: int = 10_000
    decay_rate: float = 0.9
    safety_factor_min: float = 1.2
    safety_factor_max: float = 15.0
    pga_scale: float = 10.0
    density: float = 2300.0
    gravity: float = 9.81
    displacement_threshold_cm: float = 5.0
    cohesion_max_kpa_per_m: float = 20.0
    friction_min_degrees: float = 20.0
    friction_max_degrees: float = 50.0


@keras.utils.register_keras_serializable(package="landslide_pinn")
class SelectColumn(layers.Layer):
    def __init__(self, index: int, **kwargs):
        super().__init__(**kwargs)
        self.index = int(index)

    def call(self, inputs):
        return inputs[..., self.index : self.index + 1]

    def get_config(self):
        return {**super().get_config(), "index": self.index}


@keras.utils.register_keras_serializable(package="landslide_pinn")
class DisplacementLayer(layers.Layer):
    """Repository equations for FS, critical acceleration and displacement."""

    def __init__(
        self,
        safety_factor_min: float = 1.2,
        safety_factor_max: float = 15.0,
        pga_scale: float = 10.0,
        density: float = 2300.0,
        gravity: float = 9.81,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.safety_factor_min = float(safety_factor_min)
        self.safety_factor_max = float(safety_factor_max)
        self.pga_scale = float(pga_scale)
        self.density = float(density)
        self.gravity = float(gravity)

    def call(self, inputs):
        cohesion_t, friction_angle, slope_degrees, pga = inputs
        slope = slope_degrees * (np.pi / 180.0)
        pga_scaled = pga * self.pga_scale
        cohesion_pa = cohesion_t * 1000.0

        safety_factor = (
            cohesion_pa
            / (self.density * self.gravity * tf.math.sin(slope))
            + tf.math.tan(friction_angle) / tf.math.tan(slope)
        )
        safety_factor = tf.clip_by_value(
            safety_factor, self.safety_factor_min, self.safety_factor_max
        )
        critical_acceleration = (
            (safety_factor - 1.0) * self.gravity * tf.math.sin(slope)
        )
        acceleration_ratio = tf.clip_by_value(
            critical_acceleration / pga_scaled, 0.001, 0.999
        )

        power_component = tf.math.pow(
            1.0 - acceleration_ratio, 2.53
        ) * tf.math.pow(acceleration_ratio, -1.438)
        log_displacement = 0.251 + tf.math.log(power_component) + 0.5
        displacement = tf.math.exp(log_displacement)
        return displacement, safety_factor, critical_acceleration

    def get_config(self):
        return {
            **super().get_config(),
            "safety_factor_min": self.safety_factor_min,
            "safety_factor_max": self.safety_factor_max,
            "pga_scale": self.pga_scale,
            "density": self.density,
            "gravity": self.gravity,
        }


def build_model(train_frame: pd.DataFrame, config: ModelConfig) -> keras.Model:
    all_inputs, encoded_by_name = _build_feature_encoder(train_frame)
    features = layers.Concatenate(name="encoded_features")(
        [encoded_by_name[name] for name in NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    )
    x = _build_backbone(features, config)
    return _build_repository_pinn_head(all_inputs, x, config)


def build_mlp_model(
    train_frame: pd.DataFrame,
    config: ModelConfig,
) -> keras.Model:
    """Pure data-driven baseline with the same encoder and backbone."""
    all_inputs, encoded_by_name = _build_feature_encoder(train_frame)
    features = layers.Concatenate(name="encoded_features")(
        [encoded_by_name[name] for name in NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    )
    x = _build_backbone(features, config)
    susceptibility = layers.Dense(
        1, activation="sigmoid", name="susceptibility"
    )(x)
    return keras.Model(all_inputs, susceptibility, name="landslide_mlp")


def build_improved_model(
    train_frame: pd.DataFrame,
    config: ModelConfig,
) -> keras.Model:
    """PINN with trigger-decoupled latent parameters and physical bounds."""
    all_inputs, encoded_by_name = _build_feature_encoder(train_frame)
    latent_feature_names = [
        name for name in NUMERIC_FEATURES if name not in {"Slp_m", "PGA_Usgs"}
    ] + CATEGORICAL_FEATURES
    latent_features = layers.Concatenate(name="latent_encoded_features")(
        [encoded_by_name[name] for name in latent_feature_names]
    )
    x = _build_backbone(latent_features, config)

    latent = layers.Dense(2, name="geotechnical_logits")(x)
    cohesion_fraction = layers.Activation("sigmoid", name="cohesion_fraction")(
        SelectColumn(0, name="cohesion_logit")(latent)
    )
    cohesion = layers.Rescaling(
        scale=config.cohesion_max_kpa_per_m,
        name="cohesion",
    )(cohesion_fraction)

    friction_fraction = layers.Activation(
        "sigmoid", name="internal_friction_fraction"
    )(SelectColumn(1, name="internal_friction_logit")(latent))
    friction_min = np.deg2rad(config.friction_min_degrees)
    friction_range = np.deg2rad(
        config.friction_max_degrees - config.friction_min_degrees
    )
    friction_angle = layers.Rescaling(
        scale=friction_range,
        offset=friction_min,
        name="internal_friction",
    )(friction_fraction)

    return _build_physics_head(
        all_inputs,
        cohesion,
        friction_angle,
        config,
        model_name="landslide_improved_pinn",
    )


def _build_feature_encoder(
    train_frame: pd.DataFrame,
) -> tuple[list[keras.KerasTensor], dict[str, keras.KerasTensor]]:
    all_inputs: list[keras.KerasTensor] = []
    encoded_by_name: dict[str, keras.KerasTensor] = {}

    for name in NUMERIC_FEATURES:
        feature_input = keras.Input(shape=(1,), name=name, dtype="float32")
        values = train_frame[name].to_numpy(dtype=np.float32)
        mean = np.array([values.mean()], dtype=np.float32)
        variance = np.array([max(values.var(), 1e-12)], dtype=np.float32)
        normalizer = layers.Normalization(
            axis=-1,
            mean=mean,
            variance=variance,
            name=f"{name}_normalization",
        )
        all_inputs.append(feature_input)
        encoded_by_name[name] = normalizer(feature_input)

    for name in CATEGORICAL_FEATURES:
        feature_input = keras.Input(shape=(1,), name=name, dtype="string")
        vocabulary = sorted(train_frame[name].astype(str).unique().tolist())
        lookup = layers.StringLookup(
            vocabulary=vocabulary,
            mask_token=None,
            num_oov_indices=1,
            output_mode="one_hot",
            name=f"{name}_lookup",
        )
        all_inputs.append(feature_input)
        encoded_by_name[name] = lookup(feature_input)

    return all_inputs, encoded_by_name


def _build_backbone(
    features: keras.KerasTensor,
    config: ModelConfig,
) -> keras.KerasTensor:
    x = layers.Dense(
        config.width,
        kernel_initializer="random_normal",
        bias_initializer="random_normal",
        name="Sus_0",
    )(features)
    for index in range(1, config.depth + 1):
        x = layers.Dense(
            config.width,
            kernel_initializer="random_normal",
            bias_initializer="random_normal",
            name=f"Sus_{index}",
        )(x)
        x = layers.BatchNormalization(name=f"batch_norm_{index}")(x)
        x = layers.Activation("relu", name=f"relu_{index}")(x)
        if config.dropout > 0:
            x = layers.Dropout(config.dropout, name=f"dropout_{index}")(x)
    return x


def _build_repository_pinn_head(
    all_inputs: list[keras.KerasTensor],
    x: keras.KerasTensor,
    config: ModelConfig,
) -> keras.Model:
    latent = layers.Dense(
        2, activation="relu", name="geotechnical_parameters"
    )(x)
    cohesion = SelectColumn(0, name="cohesion")(latent)
    friction_raw = SelectColumn(1, name="internal_friction_raw")(latent)
    friction_angle = layers.Activation(
        "sigmoid", name="internal_friction"
    )(friction_raw)
    return _build_physics_head(
        all_inputs,
        cohesion,
        friction_angle,
        config,
        model_name="landslide_pinn",
    )


def _build_physics_head(
    all_inputs: list[keras.KerasTensor],
    cohesion: keras.KerasTensor,
    friction_angle: keras.KerasTensor,
    config: ModelConfig,
    model_name: str,
) -> keras.Model:
    physics = DisplacementLayer(
        safety_factor_min=config.safety_factor_min,
        safety_factor_max=config.safety_factor_max,
        pga_scale=config.pga_scale,
        density=config.density,
        gravity=config.gravity,
        name="physics",
    )
    displacement, _, _ = physics(
        [
            cohesion,
            friction_angle,
            _input_by_name(all_inputs, "Slp_m"),
            _input_by_name(all_inputs, "PGA_Usgs"),
        ]
    )
    displacement = layers.Activation("linear", name="displacement")(displacement)

    logits = layers.Rescaling(
        scale=1.0,
        offset=-config.displacement_threshold_cm,
        name="landslide_logit",
    )(displacement)
    susceptibility = layers.Activation(
        "sigmoid", name="susceptibility"
    )(logits)

    model = keras.Model(all_inputs, susceptibility, name=model_name)
    return model


def compile_model(model: keras.Model, config: ModelConfig) -> None:
    schedule = keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=config.learning_rate,
        decay_steps=config.decay_steps,
        decay_rate=config.decay_rate,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=schedule),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[
            keras.metrics.AUC(name="auc"),
            keras.metrics.BinaryAccuracy(name="binary_accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )


def intermediate_model(model: keras.Model) -> keras.Model:
    physics_outputs = model.get_layer("physics").output
    outputs = [
        model.get_layer("cohesion").output,
        model.get_layer("internal_friction").output,
        model.get_layer("displacement").output,
        physics_outputs[1],
        physics_outputs[2],
        model.get_layer("susceptibility").output,
    ]
    return keras.Model(
        inputs=model.inputs,
        outputs=outputs,
        name="landslide_pinn_intermediate",
    )


def _input_by_name(
    inputs: list[keras.KerasTensor], name: str
) -> keras.KerasTensor:
    for tensor in inputs:
        if tensor.name.split(":")[0] == name:
            return tensor
    raise KeyError(name)
