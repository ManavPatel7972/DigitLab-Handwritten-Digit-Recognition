# DigitLab — Handwritten Digit Recognition

A desktop application that uses **trained `digit_model.keras`** model.
Draw a digit (0–9) with your mouse or touchpad and the application displays the
predicted digit, confidence, and top three predictions.

## 1. Project structure

```text
Handwritten-Digit-Recognition/
├── models/
│   └── digit_model.keras
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── preprocessing.py
│   ├── prediction.py
│   └── gui.py
├── utils/
│   ├── __init__.py
│   └── image_utils.py
├── main.py
├── requirements.txt
└── README.md
```

You can also keep `digit_model.keras` in the project root. `main.py` checks both
locations automatically. Keep your existing notebook and dataset if you want;
the desktop app does not need them at runtime.

## 2. Requirements

- Windows 10/11
- Python 3.10 or 3.11 recommended
- A trained Keras model named `digit_model.keras`
- The model must accept a single grayscale image (normally 28×28) and return
  10 output scores for classes 0 through 9.

## 3. Setup (Windows PowerShell)

Open PowerShell in the project directory:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Add your trained model

Recommended location:

```text
models/digit_model.keras
```

Create the `models` folder if it does not exist. Alternatively, place the model
beside `main.py`.

## 5. Run

```powershell
python main.py
```

A desktop window opens. Draw a digit on the dark canvas. Prediction runs
automatically shortly after you stop drawing. You can also click **Predict digit**.
Use **Undo** to undo the last stroke or **Clear** to start again. Press **C**
anytime while the app window is active to clear the entire drawing, or press
**Q** to close the app.

## 6. Important model compatibility note

The app reads the model's input dimensions at runtime and supports grayscale
models with input shapes `(None, 28, 28, 1)` or `(None, 28, 28)` (and other fixed
grayscale spatial dimensions). It expects exactly 10 output values, ordered as
digits 0–9.

The preprocessing converts the drawing to a black-background, white-digit image,
crops the digit, preserves its aspect ratio, fits it into a 20×20 region, centers
it in a 28×28 image, and normalizes pixel values to `[0, 1]`. This is designed
for standard MNIST-style models.

**If your training notebook used a different preprocessing convention** (for
example, white background with black digits, normalization to `[-1, 1]`, or a
different class order), update `utils/image_utils.py` to match the exact training
pipeline. Matching training preprocessing is essential for reliable predictions.

## 7. References

- Python Tkinter: https://docs.python.org/3/library/tkinter.html
- TensorFlow/Keras: https://www.tensorflow.org/guide/keras
- OpenCV: https://docs.opencv.org/
