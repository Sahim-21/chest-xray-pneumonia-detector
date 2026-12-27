<p align="center"><img src="docs/banner.svg" width="480" alt="Pneumonia detector: a small CNN that reads chest X-rays and shows which area drove its answer"></p>

# Pneumonia detector

Upload a chest X-ray and this Streamlit app predicts whether it shows pneumonia. It also draws a Grad-CAM heatmap, so you can see which part of the image drove the prediction.

> [!WARNING]
> This is a learning project, not a medical device. Don't use it to diagnose anyone.

## Run it

The trained model is included. Python 3.11 or 3.12 works.

```powershell
git clone https://github.com/Sahim-21/chest-xray-pneumonia-detector
cd chest-xray-pneumonia-detector
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

Then open http://localhost:8501 and upload a JPEG or PNG. The History tab lists every prediction from your session.

## The model

A small convolutional network with about 813,000 parameters:

```mermaid
flowchart LR
    A[X-ray<br/>64 × 64] --> B[Conv 32<br/>+ pooling]
    B --> C[Conv 32<br/>+ pooling]
    C --> D[Dense 128]
    D --> E[Pneumonia score<br/>0 to 1]
```

A score above 0.5 is reported as pneumonia. It was trained for 10 epochs with Adam on Kaggle's [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset, with random shear, zoom and horizontal flips.

The heatmap comes from the last convolutional layer. It shows where the model looked, not whether it was right.

## Train it again

1. Download the dataset from Kaggle.
2. In `Pneumonia.py`, change the two `C:/Users/...` folder paths to your `train` and `test` folders.
3. Install Matplotlib and SciPy, then run the script. It replaces `pneumonia_model.h5`.

   ```powershell
   .venv\Scripts\python -m pip install matplotlib scipy
   .venv\Scripts\python Pneumonia.py
   ```

To pick sample images inside the app, put the dataset in a `chest_xray` folder next to `app.py`.

## Known limits

- **No published score.** Training tracked accuracy only. Sensitivity and specificity matter more here and haven't been measured.
- **The test set was used during training** to track progress, so there is no fully separate final test.
- **Low resolution.** Shrinking X-rays to 64 × 64 loses fine detail.
- **The confidence figure isn't calibrated.** 90% doesn't mean the model is right 9 times out of 10.
