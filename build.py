import nbformat as n
from nbclient import NotebookClient
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
def notebook(name, cells, execute=True):
 b=n.v4.new_notebook(cells=[n.v4.new_markdown_cell(s) if t=='m' else n.v4.new_code_cell(s) for t,s in cells],metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
 if execute: NotebookClient(b,timeout=600,kernel_name='python3').execute()
 n.write(b,name+'.ipynb')
notebook('Part_B', [('m','# Part B — Statistical and machine learning modelling\nPrediction at booking: exclude SMS status because its timing is unknown. Predict missed appointments, not OPD waiting time.'),('c', '''import pandas as pd, numpy as np, statsmodels.api as sm, joblib
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, precision_score, recall_score, f1_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif, SelectFromModel
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
d=pd.read_csv('B34978_B34983_clean.csv'); features=['sex','age','scholarship','hypertension','diabetes','alcoholism','disability','lead_days','weekday','booking_hour']
cut=d.date.sort_values().iloc[int(.8*len(d))]; test=d[d.date>=cut]; train=d[(d.date<cut)&(~d.group.isin(test.group))].copy(); X=train[features]; y=train.no_show; T=test[features]; z=test.no_show
print(cut,len(train),len(test),y.mean(),z.mean(),len(set(train.group)&set(test.group)))
# Forward validation with patient overlap purged
folds=[]
for a,b in zip([.4,.55,.7],[.55,.7,.85]):
 dates=train.date.sort_values(); lo=dates.iloc[int(a*len(train))]; hi=dates.iloc[int(b*len(train))]; v=np.flatnonzero((train.date>=lo)&(train.date<hi)); tr=np.flatnonzero((train.date<lo)&(~train.group.isin(train.iloc[v].group))); folds.append((tr,v))
print([(len(a),len(b)) for a,b in folds])
def design(x,interaction=True):
 q=x.copy(); q['lead_days']=np.log1p(q.lead_days); q['age']=q.age/10
 if interaction:q['age_lead']=q.age*q.lead_days
 return sm.add_constant(q,has_constant='add')
base=sm.GLM(y,design(X,False),family=sm.families.Binomial()).fit(cov_type='cluster',cov_kwds={'groups':train.group})
stat=sm.GLM(y,design(X),family=sm.families.Binomial()).fit(cov_type='cluster',cov_kwds={'groups':train.group})
print('AIC without/with interaction',base.aic,stat.aic)
print(pd.concat([np.exp(stat.params).rename('OR'),np.exp(stat.conf_int()),stat.pvalues.rename('p')],axis=1))
joblib.dump(stat,'B34978_B34983_Stat_model.pkl')
'''),('m','## Q1–Q3: specification, diagnostics and leakage\nLogistic regression matches the binary outcome. The age × log lead-time interaction tests whether scheduling associations vary by age; compare AIC before and after. Odds ratios are multiplicative per unit (age per decade, lead time per log unit); interaction means main effects are conditional. Cluster-robust intervals account for repeated patients. The later holdout is patient-disjoint; forward folds purge overlapping patients. This targets future unseen patients, not repeat visits. No identifiers, outcome or SMS status enter predictors.'),('c','''D=design(X); print(pd.Series([variance_inflation_factor(D.values,i) for i in range(1,D.shape[1])],index=D.columns[1:]))
q=D.copy(); q['age_sq']=q.age**2; q['lead_sq']=q.lead_days**2
nonlinear=sm.GLM(y,q,family=sm.families.Binomial()).fit(); print('Quadratic AIC',nonlinear.aic)
p=stat.predict(design(T)); print('Deviance',stat.deviance,'Pearson ratio',stat.pearson_chi2/stat.df_resid)
print('Largest Cook distances',np.sort(stat.get_influence().cooks_distance[0])[-5:]); plt.hist(stat.resid_deviance,bins=40); plt.show()
a,b=calibration_curve(z,p,n_bins=10); plt.plot(b,a,'o-');plt.plot([0,1],[0,1]);plt.show()
'''),('m','## Q4–Q5: sensitivity, uncertainty and evaluation\nCompare alternative functional forms and removal of interaction. Confidence intervals above quantify coefficient uncertainty; individual binary outcomes do not have useful continuous prediction intervals. Calibration checks whether estimated risks match observed frequencies. Large samples can make small effects significant; omitted transport, staffing and socioeconomic factors limit inference.'),('c','''def metrics(p):
 h=np.asarray(p)>=.3
 return dict(AUC=roc_auc_score(z,p),AP=average_precision_score(z,p),Brier=brier_score_loss(z,p),Recall=recall_score(z,h),Precision=precision_score(z,h,zero_division=0),F1=f1_score(z,h),Balanced=balanced_accuracy_score(z,h))
print(pd.DataFrame({'interaction':metrics(p),'no interaction':metrics(base.predict(design(T,False))),'quadratic':metrics(nonlinear.predict(q.assign()) if False else nonlinear.predict(design(T).assign(age_sq=design(T).age**2,lead_sq=design(T).lead_days**2)))}).T)
results={'Baseline':metrics(np.repeat(y.mean(),len(z))),'Statistical':metrics(p)}
'''),('m','## Q6–Q7: ML and tuning\nDecision tree is interpretable but unstable; random forest averages trees; histogram gradient boosting captures nonlinear patterns efficiently. Mutual information is a filter; tree importance is embedded selection. Selection and tuning are fitted only within development folds. Average precision is the search objective because missed appointments are the minority.'),('c','''models={'Tree':DecisionTreeClassifier(max_depth=6,random_state=42),'Forest':RandomForestClassifier(n_estimators=60,max_depth=10,n_jobs=2,random_state=42),'Boost':HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,random_state=42)}
from sklearn.model_selection import cross_val_score
scores={}
for k,m in models.items():
 scores[k]=cross_val_score(m,X,y,cv=folds,scoring='average_precision').mean(); m.fit(X,y); results[k]=metrics(m.predict_proba(T)[:,1])
print(scores)
for label,selector in [('filter',SelectKBest(mutual_info_classif,k=6)),('embedded',SelectFromModel(RandomForestClassifier(n_estimators=30,max_depth=8,n_jobs=2,random_state=42),threshold='median'))]:
 pipe=Pipeline([('select',selector),('model',clone(models['Boost']))]); print(label,cross_val_score(pipe,X,y,cv=folds,scoring='average_precision').mean())
search=RandomizedSearchCV(models['Boost'],{'max_leaf_nodes':[7,15,31],'learning_rate':[.04,.1,.2],'l2_regularization':[0,1,5]},n_iter=5,cv=folds,scoring='average_precision',random_state=42,n_jobs=1);search.fit(X,y); best=search.best_estimator_; print(search.best_params_,search.best_score_);joblib.dump(best,'B34978_B34983_ML_model.pkl');results['Tuned boost']=metrics(best.predict_proba(T)[:,1])
'''),('m','## Q8–Q10: ablation, comparison and deployment\nAblation retrains after removing each feature and measures validation AP loss; unlike sensitivity analysis it removes information rather than changing assumptions. Threshold 0.30 is illustrative, not clinically validated. Monitor calibration, AP, recall, subgroup errors and changes in lead time; collect local data before deployment. Retrain after sustained deterioration and independent review. Never deny care based on predicted risk.'),('c','''ab={}; full=cross_val_score(best,X,y,cv=folds,scoring='average_precision').mean()
for f in features:
 ab[f]=full-cross_val_score(clone(best),X.drop(columns=f),y,cv=folds,scoring='average_precision').mean()
print(pd.Series(ab).sort_values(ascending=False)); table=pd.DataFrame(results).T;print(table);table.to_csv('model_metrics.csv')
# Select using development validation, not holdout
stat_cv=[]
for a,b in folds:
 s=sm.GLM(y.iloc[a],design(X.iloc[a]),family=sm.families.Binomial()).fit();stat_cv.append(average_precision_score(y.iloc[b],s.predict(design(X.iloc[b]))))
choices={**scores,'Tuned boost':search.best_score_,'Statistical':np.mean(stat_cv)}; winner=max(choices,key=choices.get); print('Recommended',winner,choices)
joblib.dump({'kind':winner,'model':stat if winner=='Statistical' else best if winner=='Tuned boost' else models[winner],'features':features},'B34978_B34983_recommended_model.pkl');open('winner.txt','w').write(winner)
''')])
notebook('Part_C',[('m','# Part C — NLP and decision support (pending genuine review data)\nQ1–Q3: use genuine, licensed reviews only; indirect integration because populations differ. TF-IDF reduces weight of ubiquitous terms; retain negations and use unigrams/bigrams. K-means is exploratory, not sentiment classification.'),('c', '''from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
if not Path('B34978_B34983_text.csv').exists():
 print('BLOCKED: verified patient reviews not supplied.')
else:
 d=pd.read_csv('B34978_B34983_text.csv').dropna(subset=['text']).drop_duplicates('text'); assert len(d)>=300
 v=TfidfVectorizer(stop_words=sorted(set(ENGLISH_STOP_WORDS)-{'not','no','never'}),ngram_range=(1,2),min_df=2,max_features=10000); X=v.fit_transform(d.text); scores={}
 for k in range(2,9):
  m=KMeans(n_clusters=k,random_state=42,n_init=10); labels=m.fit_predict(X);scores[k]=silhouette_score(X,labels,sample_size=min(1000,len(d)),random_state=42)
 m=KMeans(n_clusters=max(scores,key=scores.get),random_state=42,n_init=10);d['cluster']=m.fit_predict(X);print(scores);print(d.cluster.value_counts());terms=v.get_feature_names_out()
 for i,c in enumerate(m.cluster_centers_):print(i,terms[c.argsort()[-12:][::-1]])
 d.cluster.value_counts().plot.bar();d.to_csv('review_clusters.csv',index=False)
'''),('m','Q4–Q5: app.py provides risk estimates and follow-up recommendations. Validate locally, monitor subgroup errors and calibration. Q6–Q7: report and slides accompany the package. NLP themes and integration remain unverified until real reviews are supplied.')])
