# ECG Classification Using LSTM
Open ECG_LSTM_XAI.ipynb in a fresh CPU Colab runtime. The saved outputs show the report run. Run all cells to retrain with the Kaggle download or a local ecg.csv. The dataset is available at https://www.kaggle.com/datasets/devavratatripathy/ecg-dataset and is not redistributed here. The local setup used Linux and Python 3.12 with the dependencies in requirements.txt. For local notebook use, install Jupyter separately.

Keep copies of the original exports before retraining. To use the saved model instead of training, replace the fitting cell with these lines after running the setup and data cells.

```python
from types import SimpleNamespace
model = tf.keras.models.load_model("ECG_LSTM.keras")
history = SimpleNamespace(history=pd.read_csv("history.csv").to_dict("list"))
```

The 140 columns numbered 0 to 139 in IG.csv give signed Integrated Gradients for the label 1 score. Join predictions.csv on row. The report covers recording-level classification only. The Kaggle CSV lacks patient identifiers. This is a coursework experiment.
