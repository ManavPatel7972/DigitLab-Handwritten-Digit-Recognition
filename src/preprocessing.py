from utils.image_utils import prepare_digit_image


def preprocess_drawing(image, target_width=28, target_height=28):
    """Prepare a GUI drawing for the loaded model."""
    return prepare_digit_image(image, target_size=(target_width, target_height))
