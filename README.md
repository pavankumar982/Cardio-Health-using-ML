<div align="center">

# CardioAI | Explainable Machine Learning

**End-to-end heart disease classification • ML engineering portfolio**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)

Built by [Pavan Kumar](https://github.com/pavankumar982) · Computer Science Engineering graduate

</div>

> Educational ML engineering portfolio project, not a medical device or heart attack predictor.

## Project at a glance

An end-to-end classification application demonstrating data preprocessing, model selection, held-out evaluation, explainability, interactive dashboards and REST API inference.

| Held-out accuracy | ROC-AUC | F1 | Recall |
| :---: | :---: | :---: | :---: |
| **88.59%** | **0.931** | **90.05%** | **93.14%** |

918 dataset rows · 184 held-out samples · 6 documented automated tests passed. Metrics are dataset-specific, not clinical performance guarantees.

![Interactive dashboard](screenshots/dashboard.png)

## Engineering highlights

- Leakage-aware preprocessing and stratified train/test splitting.
- Five-fold cross-validation for model selection.
- Reproducible training and serialized inference pipeline.
- Streamlit interface and FastAPI service.
- Feature sensitivity and permutation importance with documented limitations.
- Automated core/API checks and optional Docker configuration.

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


<h2>📸 Application Screenshots</h2>

<table>
  <tr>
    <td align="center">
      <b>Interactive Dashboard</b>
      <img src="screenshots/dashboard.png" width="100%">
    </td>
    <td align="center">
      <b>Prediction Dashboard</b>
      <img src="screenshots/prediction.png" width="100%">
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
      <b>Data Intelligence Dashboard</b>
      <img src="screenshots/data.png" width="100%">
    </td>
    <td align="center">
      <b>Explainability</b>
      <img src="screenshots/explainability.png" width="100%">
    </td>
  </tr>
  <tr>
    <td align="center">
      <b>System Architecture</b>
      <img src="screenshots/architecture.png" width="100%">
    </td>
  </tr>
</table>

