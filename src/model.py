from pathlib import Path
import numpy as np
import tensorflow as tf


class DigitModel:
    """Loads a trained Keras digit classifier and exposes a simple predict API."""

    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}\n"
                "Place digit_model.keras in the project's models/ folder "
                "or in the project root."
            )

        self.model = tf.keras.models.load_model(self.model_path, compile=False)
        input_shape = self.model.input_shape
        if isinstance(input_shape, list):
            if len(input_shape) != 1:
                raise ValueError("This app supports models with exactly one input.")
            input_shape = input_shape[0]

        self.input_shape = tuple(input_shape)
        if len(self.input_shape) not in (3, 4):
            raise ValueError(
                f"Unsupported model input shape: {self.input_shape}. "
                "Expected (None, height, width) or (None, height, width, channels)."
            )

        # Ignore the batch dimension and use the model's actual image dimensions.
        if len(self.input_shape) == 4:
            _, height, width, channels = self.input_shape
            if channels not in (1, 3):
                raise ValueError(f"Unsupported channel count: {channels}")
            self.height, self.width, self.channels = (
                int(height),
                int(width),
                int(channels),
            )
        else:
            _, height, width = self.input_shape
            self.height, self.width, self.channels = int(height), int(width), 1

        if self.height <= 0 or self.width <= 0:
            raise ValueError(
                f"Model requires fixed image dimensions; got {self.input_shape}"
            )

    def predict(self, image: np.ndarray) -> tuple[int, float, np.ndarray]:
        """Predict from a float image already resized and normalized to [0, 1]."""
        image = np.asarray(image, dtype=np.float32)
        if image.shape != (self.height, self.width):
            raise ValueError(
                f"Preprocessed image must be {(self.height, self.width)}, got {image.shape}"
            )

        if len(self.input_shape) == 4:
            if self.channels == 1:
                batch = image[np.newaxis, ..., np.newaxis]
            else:
                batch = np.repeat(image[..., np.newaxis], 3, axis=-1)[np.newaxis, ...]
        else:
            batch = image[np.newaxis, ...]

        output = self.model.predict(batch, verbose=0)
        if isinstance(output, (list, tuple)):
            output = output[0]
        scores = np.asarray(output, dtype=np.float64).reshape(-1)

        if scores.size != 10:
            raise ValueError(
                f"Expected 10 output values for digits 0-9, but model returned {scores.size}. "
                "This application expects a 10-class digit classifier."
            )

        # Support either softmax probabilities or raw logits.
        if np.any(scores < 0) or not np.isclose(scores.sum(), 1.0, atol=1e-3):
            shifted = scores - np.max(scores)
            exp_scores = np.exp(shifted)
            scores = exp_scores / exp_scores.sum()

        digit = int(np.argmax(scores))
        confidence = float(scores[digit])
        return digit, confidence, scores
