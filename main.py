from pathlib import Path
import tkinter as tk
from tkinter import messagebox

from src.model import DigitModel
from src.prediction import DigitPredictor
from src.gui import DigitRecognitionApp

PROJECT_DIR = Path(__file__).resolve().parent


def find_model():
    candidates = [
        PROJECT_DIR / "models" / "digit_model.keras",
        PROJECT_DIR / "digit_model.keras",
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def main():
    root = tk.Tk()
    root.withdraw()

    try:
        model_path = find_model()
        digit_model = DigitModel(model_path)
        predictor = DigitPredictor(digit_model)
    except Exception as exc:
        messagebox.showerror(
            "Unable to load digit model",
            f"{exc}\n\nCheck that digit_model.keras is in the models/ folder "
            "or project root, and that its output has 10 classes.",
        )
        root.destroy()
        return

    # Shows the application window.
    root.deiconify()

    # Creates the digit recognition application and passes the predictor to it
    DigitRecognitionApp(root, predictor)

    # Keeps the application running and listens for user events
    root.mainloop()


if __name__ == "__main__":
    main()
