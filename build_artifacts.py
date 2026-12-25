"""Train the notebook's best CNN and persist inference-ready joblib artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from tensorflow import keras


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
IMAGE_SIZE = (256, 256)
BATCH_SIZE = 8
EPOCHS = 15
SEED = 42


def make_datasets() -> tuple[tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Create the same directory-based data split used by the notebook."""

    raw_train = keras.utils.image_dataset_from_directory(
        DATA_DIR / "train",
        labels="inferred",
        label_mode="int",
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        shuffle=True,
        seed=SEED,
    )
    class_names = list(raw_train.class_names)

    raw_val = keras.utils.image_dataset_from_directory(
        DATA_DIR / "val",
        labels="inferred",
        label_mode="int",
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        shuffle=False,
    )

    def preprocess(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        images = tf.cast(images, tf.float32)
        images = keras.applications.mobilenet_v2.preprocess_input(images)
        return images, labels

    # Keep the iterator intentionally small on CPU-only machines. The frozen
    # feature extractor below consumes one batch at a time.
    train_ds = raw_train.map(preprocess, num_parallel_calls=1)
    val_ds = raw_val.map(preprocess, num_parallel_calls=1)
    return train_ds, val_ds, class_names


def build_model() -> tuple[keras.Model, keras.Model]:
    """Recreate the notebook's best frozen MobileNetV2 transfer model."""

    base = keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(*IMAGE_SIZE, 3),
    )
    base.trainable = False

    inputs = keras.Input(shape=(*IMAGE_SIZE, 3), name="road_image")
    features = base(inputs, training=False)
    features = keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(features)
    features = keras.layers.Dense(128, activation="relu", name="projection")(features)
    features = keras.layers.Dropout(0.3, name="dropout")(features)
    outputs = keras.layers.Dense(1, activation="sigmoid", name="non_accident_probability")(features)

    model = keras.Model(inputs, outputs, name="crashnet_mobilenet_v2")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model, base


def collect_pooled_features(
    base: keras.Model,
    dataset: tf.data.Dataset,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the frozen base once and keep only 1,280-d pooled features."""

    pooled_extractor = keras.Model(
        base.input,
        keras.layers.GlobalAveragePooling2D()(base.output),
        name="pooled_feature_extractor",
    )
    feature_batches: list[np.ndarray] = []
    label_batches: list[np.ndarray] = []
    for images, labels in dataset:
        feature_batches.append(pooled_extractor(images, training=False).numpy())
        label_batches.append(labels.numpy())
    return np.concatenate(feature_batches, axis=0), np.concatenate(label_batches, axis=0)


def evaluate_model(
    probabilities: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
) -> dict[str, object]:
    """Collect metrics needed by the app without storing a TensorFlow object."""

    probabilities = probabilities.reshape(-1)
    predictions = (probabilities >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="binary",
        zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions).tolist()
    try:
        auc = float(roc_auc_score(labels, probabilities))
    except ValueError:
        auc = 0.0

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": auc,
        "confusion_matrix": matrix,
        "sample_count": int(len(labels)),
        "positive_class": class_names[1],
    }


def main() -> None:
    keras.utils.set_random_seed(SEED)
    train_ds, val_ds, class_names = make_datasets()
    model, base = build_model()

    # MobileNetV2 is frozen in the notebook. Training the small classifier head
    # on cached pooled features is mathematically equivalent and avoids
    # repeatedly running the frozen convolutional stack on this CPU-only host.
    train_features, train_labels = collect_pooled_features(base, train_ds)
    val_features, val_labels = collect_pooled_features(base, val_ds)
    head_inputs = keras.Input(shape=(train_features.shape[1],), name="pooled_features")
    head = model.get_layer("projection")(head_inputs)
    head = model.get_layer("dropout")(head)
    head_outputs = model.get_layer("non_accident_probability")(head)
    head_model = keras.Model(head_inputs, head_outputs, name="crashnet_classifier_head")
    head_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
        ),
    ]

    history = head_model.fit(
        train_features,
        train_labels,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(val_features, val_labels),
        callbacks=callbacks,
    )

    train_probabilities = head_model.predict(train_features, verbose=0)
    val_probabilities = head_model.predict(val_features, verbose=0)
    train_metrics = evaluate_model(train_probabilities, train_labels, class_names)
    val_metrics = evaluate_model(val_probabilities, val_labels, class_names)
    history_values = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }
    metrics = {
        "train": train_metrics,
        "validation": val_metrics,
        "best_validation_accuracy": float(max(history_values["val_accuracy"])),
        "best_validation_epoch": int(np.argmax(history_values["val_accuracy"]) + 1),
    }

    model_payload = {
        "artifact_type": "crashnet_joblib_model",
        "artifact_version": 1,
        "model_name": "Pretrained MobileNetV2",
        "architecture": "MobileNetV2(include_top=False) + GAP + Dense(128) + Dropout(0.3) + Dense(1)",
        "input_size": list(IMAGE_SIZE),
        "class_names": class_names,
        "output_semantics": {
            "sigmoid_output": f"probability of {class_names[1]}",
            "accident_probability": f"1 - sigmoid_output ({class_names[0]} is class 0)",
        },
        "preprocessing": "keras.applications.mobilenet_v2.preprocess_input on RGB pixels",
        "model_config": json.loads(model.to_json()),
        "weights": model.get_weights(),
        "metrics": metrics,
    }
    joblib.dump(model_payload, ROOT / "accident_model.joblib", compress=3)

    metadata_payload = {
        "artifact_type": "crashnet_joblib_metadata",
        "artifact_version": 1,
        "source_notebook": "accident_detection.ipynb",
        "model_name": model_payload["model_name"],
        "class_names": class_names,
        "input_size": list(IMAGE_SIZE),
        "batch_size": BATCH_SIZE,
        "epochs_requested": EPOCHS,
        "seed": SEED,
        "history": history_values,
        "metrics": metrics,
    }
    joblib.dump(metadata_payload, ROOT / "accident_metadata.joblib", compress=3)

    comparison_payload = {
        "artifact_type": "crashnet_model_comparison",
        "source_notebook": "accident_detection.ipynb",
        "models": [
            {"name": "Scratch CNN", "train_accuracy": 0.7219, "validation_accuracy": 0.6837},
            {"name": "Pretrained MobileNetV2", "train_accuracy": 0.9444, "validation_accuracy": 0.9286},
            {"name": "Augmented MobileNetV2", "train_accuracy": 0.8154, "validation_accuracy": 0.7959},
        ],
        "selected_model": "Pretrained MobileNetV2",
        "selected_validation_accuracy_reported_by_notebook": 0.9286,
        "selected_validation_accuracy_from_export": metrics["validation"]["accuracy"],
    }
    joblib.dump(comparison_payload, ROOT / "model_comparison.joblib", compress=3)

    print("Saved:")
    for filename in ("accident_model.joblib", "accident_metadata.joblib", "model_comparison.joblib"):
        path = ROOT / filename
        print(f"  {path} ({path.stat().st_size / 1024 / 1024:.2f} MB)")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
