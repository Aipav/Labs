from __future__ import annotations
from grader_contracts.ensembles import EnsembleInput, EnsembleResult
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

def run_ensemble_experiment(data: EnsembleInput) -> EnsembleResult:
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=5,
        random_state=data.random_seed,
        n_jobs=-1
    )

    model.fit(data.train_features, data.train_target)

    predictions = model.predict(data.test_features)
    probabilities = model.predict_proba(data.test_features)[:, 1]

    return EnsembleResult(
        model_name="Random Forest",
        probabilities=probabilities,
        predictions=predictions,
        roc_auc=roc_auc_score(data.test_target, probabilities),
        accuracy=accuracy_score(data.test_target, predictions),
        precision=precision_score(data.test_target, predictions, zero_division=0),
        recall=recall_score(data.test_target, predictions, zero_division=0),
        f1=f1_score(data.test_target, predictions, zero_division=0)
    )
