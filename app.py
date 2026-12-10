import json
import streamlit as st
import altair as alt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score
from sklearn.calibration import calibration_curve
from core import *
st.set_page_config(page_title='Cardio Health | Heart health explorer',page_icon='❤️',layout='wide')
@st.cache_resource
def model(): return load_model()
@st.cache_data
def data(): return pd.read_csv(ROOT/'data/heart.csv'),json.loads((ROOT/'artifacts/metrics.json').read_text())
d,m=data()
st.markdown("""<style>
.stApp {background:linear-gradient(135deg,#e0f2fe,#f5f3ff 55%,#ecfdf5);}
.block-container {max-width:1450px;padding-top:3rem;}
.hero {background:linear-gradient(115deg,#4338ca,#087e83);color:white;padding:30px;border-radius:16px;margin-bottom:20px;width:100%;box-sizing:border-box;}
.hero h1 {color:white;margin:0;padding:0;font-size:2.5rem;}.hero p {margin:8px 0 0;color:#e0f2fe;}
[data-testid=stForm] {background:#ffffff;border:1px solid #dbe4f5;border-radius:18px;padding:22px;}
[data-testid=stSidebar] {background:linear-gradient(165deg,#101c39,#243b70);}
[data-testid=stSidebar] * {color:#f1f5ff !important;}
[data-testid=stSidebar] [role=radiogroup] label {width:100%;box-sizing:border-box;padding:14px 12px;border-radius:10px;margin:3px 0;background:#ffffff0b;font-weight:700;}
[data-testid=stSidebar] [role=radiogroup] label:hover {background:#ffffff25;}
[data-testid=stSidebar] [role=radiogroup] label:has(input:checked) {background:#5148c8;}
[data-testid=stMetric] {background:white;border:1px solid #dbe4f5;border-radius:16px;padding:18px;box-shadow:0 4px 14px #1725540a;}
[data-testid=stMetricValue] {color:#4338ca;font-weight:750;}
[data-testid=stTabs] button {font-weight:700;}

.stButton button,.stFormSubmitButton button {border-radius:12px;}
</style><div class="hero"><h1>❤️ Cardio Health</h1><p>Heart health explorer. Understand the inputs and explore how ML classifies heart disease patterns.</p></div>""",unsafe_allow_html=True)
st.caption('Learning tool only. This is not a medical test. If you have symptoms, seek medical advice rather than relying on this tool.')
st.sidebar.markdown('## ❤️ CARDIO HEALTH')
st.sidebar.caption('ML ENGINEERING • RESEARCH STUDIO')
pages={'Overview':'◈  Overview','Heart health explorer':'♡  Heart health explorer','Model evaluation':'▥  ML Model Evaluation','Dataset explorer':'▦  Data Intelligence','Explainability':'✦  Explainability Studio','About':'⚙  Engineering & methodology'}
page=st.sidebar.radio('WORKSPACE',list(pages),format_func=pages.get)
st.sidebar.divider(); st.sidebar.caption('Random Forest • Research prototype')
@st.cache_data
def heldout():
    clean=d.drop_duplicates().copy(); clean[['RestingBP','Cholesterol']]=clean[['RestingBP','Cholesterol']].replace(0,np.nan)
    _,x,_,y=train_test_split(clean[FEATURES],clean.HeartDisease,test_size=.2,random_state=42,stratify=clean.HeartDisease)
    return pd.DataFrame({'actual':y.to_numpy(),'score':model().predict_proba(x)[:,1]})
def bars(frame,x,y,color='#635bdb'):
    return alt.Chart(frame).mark_bar(color=color,cornerRadiusEnd=5, size=24).encode(x=x,y=y,tooltip=list(frame.columns)).properties(height=max(180, len(frame)*36)).configure_view(stroke=None).interactive()

def comparison_chart():
    frame=pd.DataFrame(m['comparison']).rename(columns={'model':'Algorithm','cv_auc':'Mean ROC AUC','cv_std':'Fold variability'})
    base=alt.Chart(frame).encode(y=alt.Y('Algorithm:N',sort='-x',title=None),x=alt.X('Mean ROC AUC:Q',scale=alt.Scale(domain=[0,1.12]),axis=alt.Axis(format='%'),title='Mean cross-validation ROC-AUC'))
    return (base.mark_bar(size=28,cornerRadiusEnd=5).encode(color=alt.Color('Algorithm:N',scale=alt.Scale(range=['#0d9488','#7c3aed','#f59e0b']),legend=None),tooltip=['Algorithm',alt.Tooltip('Mean ROC AUC:Q',format='.2%'),alt.Tooltip('Fold variability:Q',format='.2%')])+base.mark_text(align='left',dx=5,color='#172554').encode(text=alt.Text('Mean ROC AUC:Q',format='.1%'))).properties(height=180).configure_view(stroke=None)

FIELDS={
'Age':('Age (years)','Your age in completed years.','45 years'),
'Sex':('Recorded sex','Sex recorded in the clinical dataset.','Female'),
'RestingBP':('Resting blood pressure (mmHg)','The upper blood pressure number measured while resting.','For 120/80, enter 120.'),
'Cholesterol':('Total cholesterol (mg/dL)','The total cholesterol measured in a blood test.','200 mg/dL'),
'FastingBS':('Fasting blood sugar','Whether blood sugar measured after fasting is above 120 mg/dL.','110 mg/dL → No; 130 mg/dL → Yes.'),
'ChestPainType':('Chest pain type','Clinical description of chest discomfort: typical angina follows a characteristic pattern; atypical angina meets fewer criteria; non-anginal pain does not fit that pattern; asymptomatic means no symptoms recorded.','A clinician records atypical angina.'),
'MaxHR':('Maximum heart rate (bpm)','Highest heart rate recorded during an exercise test, not resting pulse or an age-based estimate.','150 beats per minute during a test.'),
'Oldpeak':('ST depression','Change in the ST segment of an ECG during exercise compared with rest, as recorded in the test report.','A reported value of 0.6.'),
'RestingECG':('Resting ECG result','An electrical recording of the heart at rest. Results include normal, ST-T wave changes, or signs of thickening of the left heart chamber (LVH).','A report marked Normal.'),
'ExerciseAngina':('Chest pain during exercise','Whether angina was recorded during an exercise test.','No angina during the test → No.'),
'ST_Slope':('Exercise ECG ST slope','Direction of the ST segment during the exercise ECG: rising, flat or falling. Use the reported result.','A report showing an upsloping ST segment.')}
OPTIONS={'Sex':{'M':'Male','F':'Female'},'ChestPainType':{'ATA':'Atypical angina','NAP':'Non-anginal chest pain','ASY':'No symptoms recorded','TA':'Typical angina'},'RestingECG':{'Normal':'Normal','ST':'ST-T wave changes','LVH':'Left ventricular hypertrophy'},'ExerciseAngina':{'N':'No','Y':'Yes'},'ST_Slope':{'Up':'Rising','Flat':'Flat','Down':'Falling'},'FastingBS':{0:'No (120 mg/dL or below)',1:'Yes (above 120 mg/dL)'}}
if page=='Overview':
    st.title('Research command center')
    cols=st.columns(4)
    for c,l,v in zip(cols,['Dataset records','Input features','Test accuracy','Models compared'],[len(d),len(FEATURES),f"{m['accuracy']:.1%}",len(m['comparison'])]): c.metric(l,v)
    a,b=st.columns(2)
    with a:
        st.subheader('Dataset composition'); counts=d.HeartDisease.map({0:'Negative label',1:'Positive label'}).value_counts().rename_axis('Label').reset_index(name='Records'); st.altair_chart(alt.Chart(counts).mark_arc(innerRadius=65).encode(theta='Records:Q',color=alt.Color('Label:N',scale=alt.Scale(range=['#14b8a6','#6366f1'])),tooltip=['Label','Records']),use_container_width=True)
    with b:
        st.subheader('Model leaderboard'); st.altair_chart(comparison_chart(),use_container_width=True)
    st.info('Use the sidebar menu to explore predictions, inspect model errors, investigate data and understand feature influence.')
elif page=='Heart health explorer':
    st.subheader('📝 Enter health measurements')
    st.write('Use measurements from a health report. Do not guess ECG or exercise-test results. No personal information is stored by this app.')
    defaults={'Age':54,'RestingBP':130,'Cholesterol':240,'MaxHR':150,'Oldpeak':0.6}
    with st.form('profile'):
        record={}
        for title,keys in [('👤 Basic information',['Age','Sex']),('🩺 Blood pressure and blood tests',['RestingBP','Cholesterol','FastingBS']),('❤️ Heart and exercise tests',['ChestPainType','MaxHR','Oldpeak','RestingECG','ExerciseAngina','ST_Slope'])]:
            st.markdown('#### '+title); cols=st.columns(2)
            for i,k in enumerate(keys):
                label,desc,example=FIELDS[k]
                with cols[i%2]:
                    if k in OPTIONS:
                        opts=OPTIONS[k]; record[k]=st.selectbox(label,list(opts),format_func=lambda v,o=opts:o[v],help=desc+' Example: '+example)
                    else:
                        lo,hi=(10,100) if k=='Age' else BOUNDS[k]
                        record[k]=st.number_input(label,min_value=lo,max_value=hi,value=defaults[k],help=desc+' Example: '+example)
        submit=st.form_submit_button('Explore my entered measurements',type='primary',use_container_width=True)
    if submit:
        st.session_state['profile_result']=record
    if 'profile_result' in st.session_state:
        record=st.session_state['profile_result']
        st.subheader('📊 Result as your input: ')
        if not BOUNDS['Age'][0]<=record['Age']<=BOUNDS['Age'][1]:
            st.warning(f"No data available for this age. Please select the age between {BOUNDS['Age'][0]}–{BOUNDS['Age'][1]}; it has not been validated for younger or older people.")
        else:
            try:
                result=predict(record,model()); score=result['model_score']; pct=score*100
                label,color=('Low risk of heart disease patterns detected','#16a34a') if score<1/3 else ('Some heart disease patterns detected','#ea580c') if score<2/3 else ('High risk of heart disease patterns detected!!!','#dc2626')
                st.markdown(f'<div style="background:#fff;border:2px solid {color};border-radius:18px;padding:22px"><div style="color:{color};font-size:22px;font-weight:700">{label}</div><div style="font-size:44px;font-weight:800;color:#172554">{pct:.1f}%</div><div style="color:#475569">Heart disease pattern score</div><div style="position:relative;margin:25px 0 12px;height:20px;border-radius:12px;background:linear-gradient(to right,#16a34a 0% 33.33%,#f59e0b 33.33% 66.67%,#dc2626 66.67% 100%)"><div style="position:absolute;left:{pct:.2f}%;top:-7px;height:34px;width:4px;background:#172554;border:1px solid white"></div></div><div style="display:flex;justify-content:space-between;color:#334155"><span>Lower</span><span>Middle</span><span>Higher</span></div></div>',unsafe_allow_html=True)
                st.info('This number shows how closely the entered measurements match heart disease patterns learned by the ML model. It is not your chance of having a heart attack. A low score does not mean you are safe, and a high score does not prove you have heart disease or need medicine.')
                st.caption('Colors divide the model score into three equal display ranges. They are not medical risk categories.')
                with st.expander('What changes the model score?'):
                    changes=[]
                    for k in FEATURES:
                        alternative=record.copy(); alternative[k]=str(d[k].mode()[0]) if k in CAT else float(d.loc[d[k]!=0,k].median()) if k in ['RestingBP','Cholesterol'] else float(d[k].median()); delta=predict(alternative,model())['model_score']-score; changes.append({'Measurement':FIELDS[k][0],'Score change (percentage points)':delta*100})
                    st.altair_chart(alt.Chart(pd.DataFrame(changes)).mark_bar().encode(x='Score change (percentage points):Q',y=alt.Y('Measurement:N',sort='-x'),color=alt.condition(alt.datum['Score change (percentage points)']>0,alt.value('#f97316'),alt.value('#0d9488')),tooltip=['Measurement','Score change (percentage points)']).interactive(),use_container_width=True); st.caption('Each measurement is replaced with a typical dataset value, one at a time. These changes are not treatment advice.')
                st.download_button('Download model result',json.dumps({'description':label,'pattern_score_percent':round(pct,2),'note':'Educational model score, not personal medical risk.'},indent=2),'result.json','application/json')
            except ValueError as exc: st.error(str(exc))
    with st.expander('📖 Understand every health measurement',expanded=True):
        for label,desc,example in FIELDS.values():
            st.markdown(f'**{label}** — {desc}  \n*Example:* {example}')
elif page=='Model evaluation':
    st.title('ML Model Evaluation'); st.caption('Explore held-out performance, error trade-offs and score calibration.')
    cols=st.columns(4)
    for c,k in zip(cols,['accuracy','precision','recall','roc_auc']): c.metric(k.replace('_',' ').title(),f"{m[k]:.1%}")
    overview,threshold,calibration=st.tabs(['Model comparison','Decision cutoff explorer','Score reliability'])
    with overview:
        st.altair_chart(comparison_chart(),use_container_width=True)
        st.dataframe(pd.DataFrame(m['comparison']).rename(columns={'model':'Machine learning algorithm','cv_auc':'Mean ROC-AUC (5 folds)','cv_std':'ROC-AUC standard deviation'}),hide_index=True)
        st.altair_chart(alt.Chart(pd.DataFrame(m['roc'])).mark_line(color='#635bdb',point=True).encode(x='fpr:Q',y='tpr:Q',tooltip=['fpr','tpr']).interactive(),use_container_width=True)
    with threshold:
        st.caption('The cutoff is the score above which the model predicts the positive dataset label. Move the slider to see how errors change. This does not change the deployed model or establish a medical cutoff.')
        t=st.slider('Classification threshold',0.05,0.95,0.50,0.05); h=heldout(); pred=h.score>=t; y=h.actual
        cols=st.columns(4)
        for c,l,v in zip(cols,['Accuracy','Precision','Recall','F1'],[accuracy_score(y,pred),precision_score(y,pred,zero_division=0),recall_score(y,pred,zero_division=0),f1_score(y,pred,zero_division=0)]): c.metric(l,f'{v:.1%}')
        cm=confusion_matrix(y,pred,labels=[0,1]); cells=pd.DataFrame([{'Actual':str(i),'Predicted':str(j),'Count':int(cm[i,j])} for i in range(2) for j in range(2)])
        heat=alt.Chart(cells).encode(x='Predicted:N',y='Actual:N',tooltip=['Actual','Predicted','Count']); st.altair_chart((heat.mark_rect().encode(color=alt.Color('Count:Q',scale=alt.Scale(scheme='blues')))+heat.mark_text(size=24).encode(text='Count:Q')).properties(height=260),use_container_width=True)
    with calibration:
        st.write('Score reliability (calibration) compares average predicted scores with the actual fraction of positive labels in groups of test records. A perfect match follows the diagonal.'); h=heldout(); frac,mean=calibration_curve(h.actual,h.score,n_bins=8); points=pd.DataFrame({'Mean score':mean,'Observed positive fraction':frac}); st.metric('Brier score',f"{m['brier']:.3f}"); st.altair_chart(alt.Chart(points).mark_line(point=True,color='#0d9488').encode(x='Mean score:Q',y='Observed positive fraction:Q',tooltip=list(points.columns)).interactive(),use_container_width=True); st.caption('Small held-out sample; this is a diagnostic plot, not clinical calibration.')
elif page=='Dataset explorer':
    st.title('Data Intelligence'); lo,hi=st.slider('Age filter',int(d.Age.min()),int(d.Age.max()),(int(d.Age.min()),int(d.Age.max()))); sexes=st.multiselect('Recorded sex',list(d.Sex.unique()),default=list(d.Sex.unique())); subset=d[d.Age.between(lo,hi)&d.Sex.isin(sexes)]
    a,b,c=st.columns(3); a.metric('Filtered records',len(subset)); b.metric('Positive labels',int(subset.HeartDisease.sum())); c.metric('Zero cholesterol',int((subset.Cholesterol==0).sum()))
    x=st.selectbox('Horizontal feature',NUM,index=0); y=st.selectbox('Vertical feature',NUM,index=4); st.altair_chart(alt.Chart(subset).mark_circle(size=55,opacity=.65).encode(x=alt.X(x+':Q'),y=alt.Y(y+':Q'),color=alt.Color('HeartDisease:N'),tooltip=['Age','Sex','HeartDisease',x,y]).interactive(),use_container_width=True)
    st.dataframe(subset.describe()); st.dataframe(subset); st.download_button('Export filtered dataset',subset.to_csv(index=False),'filtered.csv','text/csv'); st.caption('Dataset redistribution rights are unverified. Zero blood pressure and cholesterol are treated as missing in training.')
elif page=='Explainability':
    st.title('Explainability Studio'); st.write('Explore which inputs the model relies on. Feature importance is not medical causation.')
    n=st.slider('Number of features',3,len(FEATURES),len(FEATURES)); imp=pd.Series(m['importance']).nlargest(n).rename_axis('Feature').reset_index(name='Importance'); st.write(f'Showing {len(imp)} of {len(m["importance"])} ranked features'); st.altair_chart(alt.Chart(imp).mark_bar(size=22,cornerRadiusEnd=4).encode(x=alt.X('Importance:Q',title='Decrease in ROC-AUC'),y=alt.Y('Feature:N',sort='-x',title=None),color=alt.Color('Importance:Q',scale=alt.Scale(scheme='tealblues'),legend=None),tooltip=['Feature','Importance']).properties(height=max(150,36*n)),use_container_width=True); st.dataframe(imp,hide_index=True)
    st.caption('Permutation importance: held-out ROC-AUC decrease when one feature is shuffled.')
    st.subheader('Inspect a measurement')
    k=st.selectbox(' ',list(FIELDS),format_func=lambda k:FIELDS[k][0]); label,desc,example=FIELDS[k]; st.info(desc); st.write('Example: '+example)
else:
    st.title('Engineering & methodology'); st.markdown('### System architecture'); st.graphviz_chart('digraph { rankdir=TB; graph [bgcolor="transparent", nodesep=0.35, ranksep=0.45]; node [shape=box, style="rounded,filled", fontname="Arial", color="#6366f1", fillcolor="#e0e7ff", margin=0.18]; edge [color="#64748b"]; Dataset [label="01  Dataset and validation"]; Split [label="02  Stratified train / test split"]; Train [label="03  Training-only cross-validation\\nPreprocessing + candidate models"]; Select [label="04  Select and fit best pipeline"]; Eval [label="05  Held-out evaluation",fillcolor="#fef3c7"]; Saved [label="06  Saved fitted pipeline",fillcolor="#ccfbf1"]; UI [label="07  Streamlit dashboard",fillcolor="#ccfbf1"]; API [label="Optional independent FastAPI service"]; Dataset -> Split -> Train -> Select; Select -> Eval; Split -> Eval [label=" test data"]; Select -> Saved; Saved -> UI; Saved -> API; }')
    st.markdown('### Methodology\n1. **Data preparation:** Remove duplicates and treat zero blood pressure and cholesterol as missing.\n2. **Data splitting:** Reserve 20% for testing; stratify by target label.\n3. **Preprocessing:** Median imputation and scaling for numerical inputs; one-hot encoding for categorical inputs.\n4. **Model selection:** Compare Random Forest, Logistic Regression and Gradient Boosting using five-fold training-only ROC-AUC.\n5. **Evaluation:** Measure accuracy, precision, recall, F1, ROC-AUC and Brier score on held-out data.\n6. **Inference:** Save the fitted preprocessing and classifier together with Joblib. Streamlit calls the pipeline directly; FastAPI is optional.\n7. **Explainability:** Permutation importance and one-at-a-time input sensitivity are descriptive, not causal.\n\n### Limitations\nSmall retrospective dataset, unknown provenance, no external or prospective validation, no clinical calibration or subgroup validation. Model scores must not guide care. Dataset redistribution rights are unverified.')
    st.download_button('Download evaluation metrics',json.dumps(m,indent=2),'metrics.json','application/json')
