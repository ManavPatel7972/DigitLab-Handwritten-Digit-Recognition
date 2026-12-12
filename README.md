# DigitLab — Handwritten Digit Recognition

A desktop application that uses **trained `digit_model.keras`** model.
Draw a digit (0–9) with your mouse or touchpad and the application displays the
predicted digit, confidence, and top three predictions.

## 1. Requirements

- Windows 10/11
- Python 3.10 or 3.11 recommended
- A trained Keras model named `digit_model.keras`
- The model must accept a single grayscale image (normally 28×28) and return
  10 out`put scores for classes 0 through 9.

## 2. Setup (Windows PowerShell)

Open PowerShell in the project directory:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Add your trained model

Recommended location:

```text
models/digit_model.keras
```

Create the `models` folder if it does not exist. Alternatively, place the model
beside `main.py`.

## 4. Run

```powershell
python main.py
```

A desktop window opens. Draw a digit on the dark canvas. Prediction runs
automatically shortly after you stop drawing. You can also click **Predict digit**.
Use **Undo** to undo the last stroke or **Clear** to start again. Press **C**
anytime while the app window is active to clear the entire drawing, or press
**Q** to close the app.

## 5. App demo

<video src="./assets/digitlab-demo.mp4" controls width="100%">
  Your browser does not support embedded videos. [Open the demo video](./assets/digitlab-demo.mp4).
</video>

[Open or download the demo video](./assets/digitlab-demo.mp4).

## 6. References

- Python Tkinter: https://docs.python.org/3/library/tkinter.html
- TensorFlow/Keras: https://www.tensorflow.org/guide/keras
- OpenCV: https://docs.opencv.org/

## 7. Contributing

Contributions are welcome.

Developed by **Manav Delvadiya**.
