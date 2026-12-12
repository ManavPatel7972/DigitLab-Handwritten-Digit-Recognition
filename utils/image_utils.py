import cv2
import numpy as np


def prepare_digit_image(canvas_image: np.ndarray, target_size=(28, 28)) -> np.ndarray:
    """
    Convert a white-on-black drawing into an MNIST-like normalized image.

    Steps:
    - grayscale and threshold;
    - crop to the digit's bounding box;
    - fit the digit inside a 20x20 area while preserving aspect ratio;
    - center it in a square image;
    - resize to the model's expected dimensions.
    """
    if canvas_image is None or canvas_image.size == 0:
        raise ValueError("Drawing image is empty.")

    if canvas_image.ndim == 3:
        gray = cv2.cvtColor(canvas_image, cv2.COLOR_RGB2GRAY)
    else:
        gray = canvas_image.copy()

    # The GUI draws white strokes on a black background, matching MNIST polarity.
    _, binary = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    points = cv2.findNonZero(binary)
    if points is None:
        return np.zeros((target_size[1], target_size[0]), dtype=np.float32)

    x, y, width, height = cv2.boundingRect(points)
    digit = binary[y : y + height, x : x + width]

    # Keep a margin around the digit, as in the MNIST preprocessing convention.
    inner_size = 20
    scale = inner_size / max(width, height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = cv2.resize(digit, (new_width, new_height), interpolation=cv2.INTER_AREA)

    square = np.zeros((28, 28), dtype=np.uint8)
    x_offset = (28 - new_width) // 2
    y_offset = (28 - new_height) // 2
    square[y_offset : y_offset + new_height, x_offset : x_offset + new_width] = resized

    # Center the digit by its intensity-weighted center of mass.
    moments = cv2.moments(square)
    if moments["m00"] > 0:
        center_x = moments["m10"] / moments["m00"]
        center_y = moments["m01"] / moments["m00"]
        shift_x = int(round(13.5 - center_x))
        shift_y = int(round(13.5 - center_y))
        transform = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        square = cv2.warpAffine(
            square,
            transform,
            (28, 28),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    target_width, target_height = int(target_size[0]), int(target_size[1])
    if (target_width, target_height) != (28, 28):
        square = cv2.resize(
            square, (target_width, target_height), interpolation=cv2.INTER_AREA
        )

    return square.astype(np.float32) / 255.0
