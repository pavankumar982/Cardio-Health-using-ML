from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,ConfigDict
from functools import lru_cache
from core import load_model,predict
app=FastAPI(title='CardioAI research API',version='2.0')
class Profile(BaseModel):
    model_config=ConfigDict(extra='forbid')
    Age:int; RestingBP:float; Cholesterol:float; FastingBS:int; MaxHR:float; Oldpeak:float
    Sex:str; ChestPainType:str; RestingECG:str; ExerciseAngina:str; ST_Slope:str
@lru_cache
def model(): return load_model()
@app.get('/health')
def health(): return {'status':'ok'}
@app.post('/predict')
def classify(profile:Profile):
    try: return {**predict(profile.model_dump(),model()),'disclaimer':'Educational only; not a clinical risk estimate.'}
    except ValueError as e: raise HTTPException(status_code=422,detail=str(e)) from e
