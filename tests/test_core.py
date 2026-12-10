import pytest
from core import load_model,predict,validate
sample=dict(Age=54,RestingBP=130,Cholesterol=240,FastingBS=0,MaxHR=150,Oldpeak=.6,Sex='M',ChestPainType='ATA',RestingECG='Normal',ExerciseAngina='N',ST_Slope='Up')
def test_prediction():
    r=predict(sample,load_model()); assert 0<=r['model_score']<=1; assert r['class'] in (0,1)
@pytest.mark.parametrize('patch',[{'Age':100},{'Cholesterol':0},{'Sex':'X'},{'FastingBS':.5}])
def test_invalid(patch):
    with pytest.raises(ValueError): validate({**sample,**patch})
def test_api():
    from fastapi.testclient import TestClient
    from api import app
    c=TestClient(app); assert c.post('/predict',json=sample).status_code==200; assert c.post('/predict',json={**sample,'Age':100}).status_code==422
