"""A separate tabular reference model, positive class = malignant."""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, balanced_accuracy_score
from sklearn.inspection import permutation_importance

data=load_breast_cancer()
x,xt,y,yt=train_test_split(data.data,1-data.target,test_size=.2,random_state=71,stratify=data.target)
search=GridSearchCV(make_pipeline(StandardScaler(),LogisticRegression(max_iter=5000)),
    {"logisticregression__C":[.01,.1,1,10]},cv=StratifiedKFold(5,shuffle=True,random_state=71),scoring="roc_auc")
search.fit(x,y)
print("Train and holdout",x.shape,xt.shape,search.best_params_)
p=search.predict_proba(xt)[:,1]
print("ROC AUC %.4f | balanced accuracy %.4f"%(roc_auc_score(yt,p),balanced_accuracy_score(yt,p>=.5)))
print("Rows true, columns predicted. Benign first, malignant second.")
print(confusion_matrix(yt,p>=.5))
imp=permutation_importance(search.best_estimator_,xt,yt,n_repeats=30,random_state=71,scoring="roc_auc")
for i in np.argsort(-imp.importances_mean)[:5]:
    print(data.feature_names[i],"mean AUC drop %.4f"%imp.importances_mean[i])
