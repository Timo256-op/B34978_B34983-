import pandas as pd
import hashlib
from pathlib import Path
import sys
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../KaggleV2-May-2016.csv')
d=pd.read_csv(src)
d['PatientId']=d.PatientId.map(lambda x: hashlib.sha256(('study-group:'+str(x)).encode()).hexdigest()[:24])
d=d.drop(columns=['AppointmentID','Neighbourhood'])
d.to_csv('B34978_B34983_raw.csv',index=False)
# Text acquisition requires network and source licensing review.
if '--text' in sys.argv:
    from datasets import load_dataset
    t=load_dataset('janduplessis886/gp_surgery_reviews_fake_and_real',split='train').to_pandas()
    t=t.loc[t.label.eq(0)&t.generation_category.isna(),['free_text']].dropna().drop_duplicates()
    t=t.rename(columns={'free_text':'text'})
    t['text']=t.text.str.replace(r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|\+?\d[\d ()-]{7,}\d','[REDACTED]',regex=True)
    t=t[t.text.str.split().str.len().ge(5)].drop_duplicates().sample(n=min(3000,len(t)),random_state=42)
    assert len(t)>=300
    t.insert(0,'doc_id',range(1,len(t)+1));t.to_csv('B34978_B34983_text.csv',index=False)
