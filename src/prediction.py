from src.preprocessing import preprocess_drawing


class DigitPredictor:
    def __init__(self, digit_model):
        self.digit_model = digit_model

    def predict(self, drawing):
        height, width = self.digit_model.height, self.digit_model.width
        processed = preprocess_drawing(drawing, target_width=width, target_height=height)
        if processed.max() <= 0:
            raise ValueError("Please draw a digit before predicting.")
        digit, confidence, scores = self.digit_model.predict(processed)
        return {
            "digit": digit,
            "confidence": confidence,
            "probabilities": scores,
            "processed_image": processed,
        }
