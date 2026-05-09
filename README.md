# EV Charging SoC Delta Predictor

### Description
A desktop application that predicts whether an EV charging session
will result in a **High** or **Low** State-of-Charge change (SoC Δ),
using a trained Logistic Regression model.

### Option 1: Run the pre-compiled exe
Double-click `dist/EV_SoC_Predictor.exe`

### Option 2: Run from source code
1. Install Python 3.9+
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Run:
   ```
   python app.py
   ```

### Usage
- Fill in the charging session parameters
- Click **Predict**
- The app shows **HIGH SoC Delta** or **LOW SoC Delta** with probabilities

### Model Details
- **Algorithm:** Logistic Regression
- **Accuracy:** 83.96%
- **CV Accuracy:** 79.93%
- **ROC AUC:** 0.9336
