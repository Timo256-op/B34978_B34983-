import unittest
import pandas as pd
import numpy as np
from prediction import predict,load_model,FIELDS,ROOT
class PredictionTests(unittest.TestCase):
    def test_real_rows(self):
        b=load_model(); rows=pd.read_csv(ROOT/'B34978_B34983_clean.csv').sample(100,random_state=42)
        for _,r in rows.iterrows():
            p=predict(r.to_dict(),b); self.assertTrue(0<=p<=1)
            self.assertAlmostEqual(p,float(b['model'].predict_proba(pd.DataFrame([r[b['features']].to_dict()]))[0,1]))
    def test_invalid(self):
        v={k:lo for k,(lo,hi) in FIELDS.items()}; v['age']=-1
        with self.assertRaises(ValueError): predict(v)
if __name__=='__main__': unittest.main()
