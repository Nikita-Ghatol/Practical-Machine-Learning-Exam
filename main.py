"""Machine Failure Prediction - exam-ready, leakage-aware ML workflow.

Run: python main.py [optional/path/to/dataset.csv]
If no path is supplied, loads the bundled ai4i2020.csv dataset.
"""
from __future__ import annotations
import sys, zipfile, urllib.request, warnings, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (precision_score, recall_score, f1_score, accuracy_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve)
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, AdaBoostClassifier,
    GradientBoostingClassifier, RandomForestClassifier, StackingClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
import joblib
warnings.filterwarnings('ignore')

OUT = Path('outputs'); OUT.mkdir(exist_ok=True)
DATA_URL = 'https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip'
RANDOM_STATE = 42
# Illustrative business assumptions. Replace with the plant's actual cost estimates.
FALSE_NEGATIVE_COST = 5000.0  # missed failure: repair + downtime impact
FALSE_POSITIVE_COST = 500.0   # unnecessary inspection / maintenance visit


def load_data(path_arg=None):
    # By default, use the CSV shipped beside this script; no internet required.
    csv_path = Path(path_arg) if path_arg else Path(__file__).resolve().parent / 'ai4i2020.csv'
    if not csv_path.exists():
        raise FileNotFoundError(f'Dataset not found: {csv_path}. Keep ai4i2020.csv beside main.py or pass a CSV path.')
    return pd.read_csv(csv_path, encoding='utf-8-sig')


def find_target(df):
    candidates = ['Machine failure', 'machine_failure', 'machine failure', 'Failure', 'failure', 'fail', 'target']
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lookup: return lookup[name.lower()]
    raise ValueError('Could not identify target column. Expected e.g. "Machine failure" or "failure". '
                     f'Available columns: {list(df.columns)}')


def prepare_data(df):
    df = df.copy()
    target = find_target(df)
    y = pd.to_numeric(df[target], errors='coerce')
    valid = y.notna()
    df, y = df.loc[valid].copy(), y.loc[valid].astype(int)
    # Remove identifiers and post-outcome failure-mode flags to prevent leakage.
    drop = [c for c in df.columns if c != target and (
        c.strip().lower() in {'udi', 'product id', 'id'} or
        c.strip().lower() in {'twf','hdf','pwf','osf','rnf','failure type','failure_type'})]
    X = df.drop(columns=[target] + drop, errors='ignore')
    # Remove columns that are entirely empty or constant.
    X = X.dropna(axis=1, how='all')
    X = X.loc[:, X.nunique(dropna=False) > 1]
    if y.nunique() != 2: raise ValueError(f'Target must be binary; found labels {sorted(y.unique())}')
    return X, y, target, drop


def make_preprocessor(X):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    num_pipe = Pipeline([('imputer', SimpleImputer(strategy='median'))])
    cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                         ('onehot', OneHotEncoder(handle_unknown='ignore'))])
    return ColumnTransformer([('num', num_pipe, numeric), ('cat', cat_pipe, categorical)],
                             remainder='drop'), numeric, categorical


def choose_threshold(y_true, probabilities):
    thresholds = np.unique(np.r_[np.linspace(0.01, 0.99, 99), 0.5])
    rows = []
    for t in thresholds:
        pred = (probabilities >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0,1]).ravel()
        cost = fn * FALSE_NEGATIVE_COST + fp * FALSE_POSITIVE_COST
        rows.append((float(t), float(cost), int(tp), int(fp), int(fn), int(tn)))
    best = min(rows, key=lambda r: r[1])
    return best[0], pd.DataFrame(rows, columns=['threshold','expected_cost','TP','FP','FN','TN'])


def safe_auc(metric_fn, y, p):
    try: return float(metric_fn(y, p))
    except Exception: return float('nan')


def main():
    df = load_data(sys.argv[1] if len(sys.argv) > 1 else None)
    X, y, target, removed = prepare_data(df)
    print(f'Loaded {len(df):,} rows | target={target!r} | failure rate={y.mean():.2%}')
    print(f'Features used ({X.shape[1]}): {list(X.columns)}')
    print(f'Excluded identifier/leakage columns: {removed}')
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE)
    pre, numeric, categorical = make_preprocessor(X)

    # All models use identical preprocessing and training/test partitions.
    base_models = {
        'Dummy baseline': DummyClassifier(strategy='prior'),
        'Extra Trees': ExtraTreesClassifier(n_estimators=140, class_weight='balanced', min_samples_leaf=2,
                                             random_state=RANDOM_STATE, n_jobs=1),
        'AdaBoost': AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2, class_weight='balanced'),
                                       n_estimators=100, learning_rate=0.05, random_state=RANDOM_STATE),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.05,
                                                         max_depth=2, random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(n_estimators=140, class_weight='balanced_subsample',
                                                 min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=1),
    }
    fitted, validation_probs, rows = {}, {}, []
    for name, estimator in base_models.items():
        pipe = Pipeline([('prep', clone(pre)), ('model', estimator)])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        if hasattr(pipe, 'predict_proba'):
            p = pipe.predict_proba(X_val)[:,1]
        else: p = pipe.decision_function(X_val)
        # DummyClassifier and classifiers return probabilities here.
        validation_probs[name] = p
        rows.append({'Model':name, 'Validation ROC-AUC':safe_auc(roc_auc_score,y_val,p),
                     'Validation PR-AUC':safe_auc(average_precision_score,y_val,p),
                     'Validation Recall@0.5':recall_score(y_val,(p>=.5).astype(int),zero_division=0),
                     'Validation Precision@0.5':precision_score(y_val,(p>=.5).astype(int),zero_division=0)})

    # Stacking uses diverse tree learners; final estimator learns their combination.
    stack_estimators = [
        ('extra', ExtraTreesClassifier(n_estimators=100, class_weight='balanced', min_samples_leaf=2,
                                       random_state=RANDOM_STATE, n_jobs=1)),
        ('ada', AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2), n_estimators=70,
                                   learning_rate=.05, random_state=RANDOM_STATE)),
        ('gb', GradientBoostingClassifier(n_estimators=150, learning_rate=.05, max_depth=2,
                                          random_state=RANDOM_STATE)),
    ]
    stack = Pipeline([('prep', clone(pre)), ('model', StackingClassifier(
        estimators=stack_estimators, final_estimator=LogisticRegression(class_weight='balanced', max_iter=2000),
        stack_method='predict_proba', cv=3, n_jobs=1))])
    stack.fit(X_train, y_train)
    fitted['Stacking Ensemble'] = stack
    validation_probs['Stacking Ensemble'] = stack.predict_proba(X_val)[:,1]
    rows.append({'Model':'Stacking Ensemble',
                 'Validation ROC-AUC':safe_auc(roc_auc_score,y_val,validation_probs['Stacking Ensemble']),
                 'Validation PR-AUC':safe_auc(average_precision_score,y_val,validation_probs['Stacking Ensemble']),
                 'Validation Recall@0.5':recall_score(y_val,(validation_probs['Stacking Ensemble']>=.5).astype(int),zero_division=0),
                 'Validation Precision@0.5':precision_score(y_val,(validation_probs['Stacking Ensemble']>=.5).astype(int),zero_division=0)})
    comparison = pd.DataFrame(rows).sort_values('Validation PR-AUC', ascending=False)
    comparison.to_csv(OUT/'model_comparison.csv', index=False)

    # Small, reproducible tuning run for the strongest validation PR-AUC family.
    best_name = comparison.iloc[0]['Model']
    if best_name in {'Extra Trees','Random Forest'}:
        estimator = ExtraTreesClassifier(class_weight='balanced', random_state=RANDOM_STATE, n_jobs=1) if best_name=='Extra Trees' else RandomForestClassifier(class_weight='balanced_subsample', random_state=RANDOM_STATE, n_jobs=1)
        params = {'model__n_estimators':[80,120,160], 'model__max_features':['sqrt',0.8],
                  'model__min_samples_leaf':[1,2], 'model__max_depth':[None,12]}
        search = RandomizedSearchCV(Pipeline([('prep',clone(pre)),('model',estimator)]), params,
                                    n_iter=4, scoring='average_precision', cv=2, random_state=RANDOM_STATE,
                                    n_jobs=1, refit=True)
        search.fit(X_train,y_train)
        fitted['Tuned ' + best_name] = search.best_estimator_
        validation_probs['Tuned ' + best_name] = search.predict_proba(X_val)[:,1]
        best_name = 'Tuned ' + best_name
        (OUT/'tuning.txt').write_text(f'Best model family: {best_name}\nBest CV PR-AUC: {search.best_score_:.5f}\nBest parameters: {search.best_params_}\n')
    else:
        (OUT/'tuning.txt').write_text('Randomized tuning skipped: stacking or another model family ranked first.\n')

    # Pick threshold using validation set only; final test set remains untouched until now.
    threshold, cost_curve = choose_threshold(y_val, validation_probs[best_name])
    cost_curve.to_csv(OUT/'threshold_cost_curve.csv', index=False)
    model = fitted[best_name]
    test_prob = model.predict_proba(X_test)[:,1]
    test_pred = (test_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test,test_pred,labels=[0,1]).ravel()
    metrics = {
        'selected_model':best_name, 'selected_threshold':threshold,
        'test_accuracy':float(accuracy_score(y_test,test_pred)),
        'test_precision':float(precision_score(y_test,test_pred,zero_division=0)),
        'test_recall':float(recall_score(y_test,test_pred,zero_division=0)),
        'test_f1':float(f1_score(y_test,test_pred,zero_division=0)),
        'test_roc_auc':safe_auc(roc_auc_score,y_test,test_prob),
        'test_pr_auc':safe_auc(average_precision_score,y_test,test_prob),
        'test_TN':int(tn),'test_FP':int(fp),'test_FN':int(fn),'test_TP':int(tp),
        'test_expected_cost':float(fn*FALSE_NEGATIVE_COST+fp*FALSE_POSITIVE_COST),
        'false_negative_cost_assumption':FALSE_NEGATIVE_COST,
        'false_positive_cost_assumption':FALSE_POSITIVE_COST,
        'failure_rate':float(y.mean()), 'n_rows':int(len(df)), 'n_features':int(X.shape[1])
    }
    (OUT/'final_metrics.json').write_text(json.dumps(metrics,indent=2))
    (OUT/'classification_report.txt').write_text(classification_report(y_test,test_pred,zero_division=0))
    joblib.dump({'pipeline':model,'threshold':threshold,'feature_columns':list(X.columns),
                 'target_column':target}, OUT/'machine_failure_model.joblib')

    # Visual outputs.
    plt.figure(figsize=(8,5)); plt.bar(comparison['Model'],comparison['Validation PR-AUC']); plt.xticks(rotation=25,ha='right')
    plt.ylabel('PR-AUC'); plt.title('Model comparison (validation)'); plt.tight_layout(); plt.savefig(OUT/'model_comparison.png',dpi=150); plt.close()
    plt.figure(figsize=(6,5)); plt.plot(cost_curve['threshold'],cost_curve['expected_cost']); plt.axvline(threshold,linestyle='--',label=f'Selected threshold={threshold:.2f}')
    plt.xlabel('Probability threshold'); plt.ylabel('Expected validation cost'); plt.title('Cost-sensitive threshold selection'); plt.legend(); plt.tight_layout(); plt.savefig(OUT/'threshold_cost.png',dpi=150); plt.close()
    plt.figure(figsize=(5,4)); plt.imshow([[tn,fp],[fn,tp]], cmap='Blues'); plt.xticks([0,1],['Predicted no failure','Predicted failure']); plt.yticks([0,1],['Actual no failure','Actual failure'])
    for (i,j),v in np.ndenumerate(np.array([[tn,fp],[fn,tp]])): plt.text(j,i,str(v),ha='center',va='center')
    plt.title('Test confusion matrix'); plt.tight_layout(); plt.savefig(OUT/'confusion_matrix.png',dpi=150); plt.close()
    try:
        plt.figure(figsize=(6,5));
        for name,p in [('Selected model',test_prob)]:
            fpr,tpr,_=roc_curve(y_test,p); plt.plot(fpr,tpr,label=f'{name} (AUC={metrics["test_roc_auc"]:.3f})')
        plt.plot([0,1],[0,1],linestyle='--'); plt.xlabel('False positive rate'); plt.ylabel('True positive rate'); plt.title('Test ROC curve'); plt.legend(); plt.tight_layout(); plt.savefig(OUT/'roc_curve.png',dpi=150); plt.close()
    except Exception: pass

    print('\nMODEL COMPARISON\n',comparison.to_string(index=False))
    print('\nSELECTED MODEL:',best_name,' | threshold:',round(threshold,3))
    print('TEST METRICS:',json.dumps(metrics,indent=2))
    print('\nBusiness note: threshold minimizes the stated illustrative cost function on validation data. Confirm actual repair, inspection and downtime costs with the plant before deployment.')
    print(f'Outputs saved in: {OUT.resolve()}')

if __name__ == '__main__': main()
