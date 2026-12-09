import json
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,brier_score_loss,roc_curve
from sklearn.inspection import permutation_importance
from core import *
def main():
    d=pd.read_csv(ROOT/'data/heart.csv').drop_duplicates(); d[['RestingBP','Cholesterol']]=d[['RestingBP','Cholesterol']].replace(0,np.nan)
    X=d[FEATURES]; y=d.HeartDisease
    a,b,c,e=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    results=[]; models={}
    for name,est in [('Logistic regression',LogisticRegression(max_iter=2000)),('Random forest',RandomForestClassifier(n_estimators=250,min_samples_leaf=3,random_state=42,n_jobs=1)),('Gradient boosting',GradientBoostingClassifier(random_state=42))]:
        prep=ColumnTransformer([('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM),('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),list(CAT))])
        pipe=Pipeline([('preprocess',prep),('model',est)])
        scores=cross_val_score(pipe,a,c,cv=StratifiedKFold(5,shuffle=True,random_state=42),scoring='roc_auc'); results.append({'model':name,'cv_auc':float(scores.mean()),'cv_std':float(scores.std())}); models[name]=pipe
    best=max(results,key=lambda x:x['cv_auc'])['model']; model=models[best].fit(a,c); p=model.predict_proba(b)[:,1]; pred=p>=.5
    fpr,tpr,_=roc_curve(e,p); imp=permutation_importance(model,b,e,scoring='roc_auc',n_repeats=8,random_state=42)
    metrics={'selected_model':best,'rows':len(d),'train_rows':len(a),'test_rows':len(b),'comparison':results,'accuracy':accuracy_score(e,pred),'precision':precision_score(e,pred),'recall':recall_score(e,pred),'f1':f1_score(e,pred),'roc_auc':roc_auc_score(e,p),'brier':brier_score_loss(e,p),'confusion_matrix':confusion_matrix(e,pred).tolist(),'roc':{'fpr':fpr.tolist(),'tpr':tpr.tolist()},'importance':dict(zip(FEATURES,imp.importances_mean.tolist())),'zero_cholesterol':int(d.Cholesterol.isna().sum()),'zero_bp':int(d.RestingBP.isna().sum())}
    (ROOT/'artifacts').mkdir(exist_ok=True); joblib.dump(model,ROOT/'artifacts/model.joblib'); (ROOT/'artifacts/metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps({k:v for k,v in metrics.items() if k not in ['roc','importance']},indent=2))
if __name__=='__main__': main()
