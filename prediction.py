from pathlib import Path
import joblib
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
FIELDS={'sex':(0,1),'age':(0,115),'scholarship':(0,1),'hypertension':(0,1),'diabetes':(0,1),'alcoholism':(0,1),'disability':(0,4),'lead_days':(0,180),'weekday':(0,6),'booking_hour':(0,23)}
def load_model():
    return joblib.load(ROOT/'B34978_B34983_recommended_model.pkl')
def predict(values,bundle=None):
    b=load_model() if bundle is None else bundle
    for k,(lo,hi) in FIELDS.items():
        v=values[k]
        if not np.isfinite(v) or not lo<=v<=hi or int(v)!=v: raise ValueError(f'Invalid {k}')
    x=pd.DataFrame([{k:values[k] for k in b['features']}])
    if b['kind']=='Statistical':
        x['age']=x.age/10; x['lead_days']=np.log1p(x.lead_days); x['age_lead']=x.age*x.lead_days; x.insert(0,'const',1)
        return float(b['model'].predict(x).iloc[0])
    return float(b['model'].predict_proba(x)[0,1])
