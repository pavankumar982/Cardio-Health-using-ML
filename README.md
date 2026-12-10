# CardioAI — Explainable Heart Disease Classification
Educational ML engineering portfolio project, not a medical device or heart attack predictor.

## Windows quick start
Install Python 3.11 from python.org (with the Python launcher). Extract the ZIP and double-click `run.bat`. Internet is needed to install dependencies. The script creates an isolated environment, retrains the model and opens Streamlit.

## Manual setup (PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train.py
.venv\Scripts\python.exe -m streamlit run app.py
```
Open http://localhost:8501. For the API, in another terminal:
```powershell
.venv\Scripts\python.exe -m uvicorn api:app --port 8000
```
Open http://localhost:8000/docs for interactive API documentation. Run tests with `.venv\Scripts\python.exe -m pytest -q`.

## Architecture
CSV → zero-value handling → stratified split → fitted imputation/scaling/one-hot pipeline → cross-validation model selection → held-out evaluation → serialized pipeline → Streamlit and FastAPI.

## Results
918 rows; 734 training, 184 test. Random forest selected by five-fold training ROC-AUC (0.932). Held-out accuracy 88.59%, precision 87.16%, recall 93.14%, F1 90.05%, ROC-AUC 0.931. Confusion matrix: TN 68, FP 14, FN 7, TP 95. These are dataset-specific estimates, not clinical performance guarantees.

## Design decisions and limitations
Original CSV retained; original pickle not loaded. Zero cholesterol (172) and blood pressure (1) treated as missing; imputation fitted only on training folds. Threshold 0.5 is illustrative, not clinically optimized. Local sensitivity replaces one feature with a dataset reference; global permutation importance uses held-out data. Neither is causal. No external validation, calibration, fairness audit, or clinical approval. Dataset origin and redistribution license were not included; verify before public publishing. Use fictional inputs only; do not expose the API publicly without authentication, privacy and security review. The UI does not persist profiles. The supplied model is generated with scikit-learn 1.8.0; retrain locally rather than loading untrusted serialized models.

## Files
`app.py` UI; `api.py` REST service; `core.py` validation/inference; `train.py` reproducible training; `artifacts/` model and metrics; `tests/` automated checks; `Dockerfile` optional container setup.

## Docker (optional)
`docker build -t cardioai .` then `docker run --rm -p 8501:8501 cardioai`.

## Verification
Training, Python syntax and six automated core/API tests passed in the build environment. Streamlit was unavailable there, so browser UI, Windows batch and Docker execution were not verified.

## Dashboard update
The age input accepts 10–100; scores are withheld outside the original 28–77 model range. The colored gauge represents arbitrary model-score bands, not clinical risk or treatment categories.

## Version 4.1
Fixes Altair alias shadowing, adds explicit chart sizing and model comparison labels, expands methodology and clarifies score bands. Browser verification remains pending.


## 📸 Application Screenshots

### 1. Interactive Dashboard
![Dashboard](screenshots/dashboard.png)

### 2. Heart Disease Classification
![Prediction](screenshots/prediction.png)

### 3. Prediction Results
![Results](screenshots/result.png)

### 4. ML Model Evaluation
![Model Evaluation](screenshots/evaluation.png)

### 5. Data Intelligence
![Data Intelligence](screenshots/data.png)

### 6. Explainable Machine Learning
![Explainability](screenshots/explainability.png)

### 7. System Architecture
![Architecture](screenshots/architecture.png)


<h2>📸 Application Screenshots</h2>

<table>
  <tr>
    <td align="center">
      <b>Interactive Dashboard</b>
      <img src="screenshots/dashboard.png" width="100%">
    </td>
    <td align="center">
      <b>Prediction Results</b>
      <img src="screenshots/result.png" width="100%">
    </td>
  </tr>
  <tr>
    <td align="center">
      <b>ML Model Evaluation</b>
      <img src="screenshots/evaluation.png" width="100%">
    </td>
    <td align="center">
      <b>Explainability</b>
      <img src="screenshots/explainability.png" width="100%">
    </td>
  </tr>
</table>

