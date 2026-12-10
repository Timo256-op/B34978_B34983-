import streamlit as st
import pandas as pd
from prediction import load_model,predict,ROOT
st.set_page_config(page_title='Healthcare Access Analytics',layout='wide')
st.title('Healthcare Access Analytics')
st.caption('DSC8203 | B34978_B34983 | Appointment non-attendance prototype')
st.warning('Research prototype trained on Brazilian historical records. Not validated for Uganda. Never use to deny care.')
@st.cache_resource
def model(): return load_model()
try: b=model()
except Exception as e: st.error(f'Model could not load: {e}'); st.stop()
a,c,d=st.tabs(['Risk prediction','Model evaluation','Patient feedback'])
with a:
    with st.form('patient'):
        left,right=st.columns(2)
        with left:
            age=st.number_input('Age (years)',0,115,35)
            sex=st.radio('Recorded sex',['Female','Male'],horizontal=True)
            lead=st.number_input('Days between booking and appointment',0,180,7)
            weekday=st.selectbox('Appointment weekday',['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'])
            hour=st.number_input('Booking hour (24-hour clock)',0,23,9)
        with right:
            flags={k:int(st.checkbox(label)) for k,label in [('scholarship','Social assistance / scholarship'),('hypertension','Hypertension'),('diabetes','Diabetes'),('alcoholism','Recorded alcoholism indicator')]}
            disability=st.selectbox('Recorded disability code (source scale)',list(range(5)))
        submit=st.form_submit_button('Estimate non-attendance risk')
    if submit:
        vals=dict(flags,age=age,sex=int(sex=='Female'),lead_days=lead,weekday=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'].index(weekday),booking_hour=hour,disability=disability)
        try:
            p=predict(vals,b); st.metric('Estimated probability of missing appointment',f'{p:.1%}')
            st.progress(p); st.subheader('Suggested action'); st.write('Offer supportive reminder or scheduling assistance.' if p>=.30 else 'Continue routine supportive follow-up.')
            st.caption('Illustrative 30% threshold; not locally validated. Scholarship and disability codes require local mapping.')
        except Exception as e: st.error(str(e))
with c:
    metrics=pd.read_csv(ROOT/'model_metrics.csv',index_col=0)
    st.dataframe(metrics.round(3)); st.bar_chart(metrics[['AUC','AP']]); st.caption('Common patient-disjoint future holdout. Recommended model: '+b['kind'])
with d:
    st.info('No verified patient-review dataset was supplied. No NLP results are available.')
