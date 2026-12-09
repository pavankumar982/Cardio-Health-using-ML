from pathlib import Path
import pandas as pd
import numpy as np
import joblib
ROOT=Path(__file__).resolve().parent
NUM=['Age','RestingBP','Cholesterol','FastingBS','MaxHR','Oldpeak']
CAT={'Sex':['M','F'],'ChestPainType':['ATA','NAP','ASY','TA'],'RestingECG':['Normal','ST','LVH'],'ExerciseAngina':['N','Y'],'ST_Slope':['Up','Flat','Down']}
BOUNDS={'Age':(28,77),'RestingBP':(1,200),'Cholesterol':(1,603),'FastingBS':(0,1),'MaxHR':(60,202),'Oldpeak':(-2.6,6.2)}
FEATURES=NUM+list(CAT)
def validate(record):
    if set(record)!=set(FEATURES): raise ValueError('Exactly the 11 expected features are required.')
    for k,(lo,hi) in BOUNDS.items():
        v=record[k]
        if not isinstance(v,(int,float)) or not np.isfinite(v) or not lo<=v<=hi: raise ValueError(f'{k}: expected {lo} to {hi}.')
    if record['FastingBS'] not in (0,1): raise ValueError('FastingBS must be 0 or 1.')
    for k,values in CAT.items():
        if record[k] not in values: raise ValueError(f'Invalid {k}.')
    return pd.DataFrame([record],columns=FEATURES)
def load_model(): return joblib.load(ROOT/'artifacts/model.joblib')
def predict(record,model):
    x=validate(record); score=float(model.predict_proba(x)[0,1]); return {'class':int(score>=.5),'model_score':score}
