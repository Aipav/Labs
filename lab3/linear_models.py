from grader_contracts.linear_models import (
    BaselineComparisonResult,
    ClassificationMetrics,
    ClassificationInput,
    ClassificationResult,
    RegressionInput,
    RegressionResult,
)

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (roc_auc_score,accuracy_score,precision_score,recall_score,f1_score)


def train_linear_regression(data: RegressionInput) -> RegressionResult:
    X_train=np.asarray(data.train_features,dtype=float)
    y_train=np.asarray(data.train_target,dtype=float)
    weights=np.zeros(X_train.shape[1])
    bias=0.0

    loss_history=[]
    for epoch in range(data.epochs):
        predictions=X_train@weights+bias
        errors=predictions-y_train

        dw=(2/len(y_train))*(X_train.T@errors)
        db=(2/len(y_train))*np.sum(errors)

        weights-=data.learning_rate*dw
        bias-=data.learning_rate*db

        predictions=X_train@weights+bias
        mse=np.mean((predictions-y_train)**2)
        loss_history.append(mse)

    X_test=np.asarray(data.test_features,dtype=float)
    test_predictions=X_test@weights+bias

    return RegressionResult(weights=weights,
                            bias=float(bias),
                            loss_history=loss_history,
                            predictions=test_predictions)



def train_logistic_classifier(data: ClassificationInput) -> ClassificationResult:
    X_train = np.asarray(data.train_features, dtype=float)
    y_train = np.asarray(data.train_target, dtype=float)
    weights = np.zeros(X_train.shape[1])
    bias = 0.0

    loss_history=[]
    for epoch in range(data.epochs):
        z = X_train @ weights + bias
        probabilities = 1 / (1 + np.exp(-z))

        probabilities=np.clip(probabilities,1e-15,1-1e-15)
        loss=-np.mean(y_train * np.log(probabilities)+(1-y_train) * np.log(1-probabilities))
        loss_history.append(loss)

        errors=probabilities-y_train
        dw = (1 / len(y_train)) * (X_train.T @ errors)
        db = (1 / len(y_train)) * np.sum(errors)

        weights -= data.learning_rate * dw
        bias -= data.learning_rate * db

    X_test = np.asarray(data.test_features, dtype=float)
    z = X_test @ weights + bias

    test_probabilities = 1 / (1 + np.exp(-z))
    test_predictions = (test_probabilities >= 0.5).astype(int)

    return ClassificationResult(weights=weights,bias=float(bias),
                                loss_history=loss_history,
                                probabilities=test_probabilities,
                                predictions=test_predictions)



def compare_classical_models(data: ClassificationInput) -> BaselineComparisonResult:

    X_train = np.asarray(data.train_features, dtype=float)
    y_train = np.asarray(data.train_target, dtype=int)

    X_test = np.asarray(data.test_features, dtype=float)
    y_test = np.asarray(data.test_target, dtype=int)

    logistic = LogisticRegression(max_iter=1000)
    tree = DecisionTreeClassifier(random_state=42)
    knn = KNeighborsClassifier(n_neighbors=5)

    logistic.fit(X_train, y_train)
    tree.fit(X_train, y_train)
    knn.fit(X_train, y_train)

    logistic_probabilities = logistic.predict_proba(X_test)[:, 1]
    tree_probabilities = tree.predict_proba(X_test)[:, 1]
    knn_probabilities = knn.predict_proba(X_test)[:, 1]

    logistic_predictions = logistic.predict(X_test)
    tree_predictions = tree.predict(X_test)
    knn_predictions = knn.predict(X_test)


    def calculate_metrics(probabilities, predictions):
        return ClassificationMetrics(
            roc_auc=roc_auc_score(y_test, probabilities),
            accuracy=accuracy_score(y_test, predictions),
            precision=precision_score(y_test, predictions, zero_division=0),
            recall=recall_score(y_test, predictions, zero_division=0),
            f1=f1_score(y_test, predictions, zero_division=0)
        )

    logistic_metrics = calculate_metrics(logistic_probabilities, logistic_predictions)
    tree_metrics = calculate_metrics(tree_probabilities, tree_predictions)
    knn_metrics = calculate_metrics(knn_probabilities, knn_predictions)


    return BaselineComparisonResult(logistic_regression=logistic_metrics,
                                    decision_tree=tree_metrics,
                                    knn=knn_metrics)

