import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

# Columns excluded from the input features at t=10:
# identifiers and t=50 labels/targets (excluded to avoid data leakage).
NON_FEATURE_COLS = [
    'sim_id', 'topology',
    'target_echo_chamber',
    'num_communities_t50', 'modularity_q_t50', 'opinion_polarization_t50',
]

CV_FOLDS = 5  # Number of cross-validation folds (Part 3, validation section)


# Regression metrics as defined in Part 3 (get_R2/get_RelMSE/get_MAE)
def get_R2(y_pred, y_ref):
    y_pred, y_ref = np.asarray(y_pred), np.asarray(y_ref)
    return 1 - np.sum((y_ref - y_pred) ** 2) / np.sum((y_ref - np.mean(y_ref)) ** 2)


def get_RelMSE(y_pred, y_ref):
    y_pred, y_ref = np.asarray(y_pred), np.asarray(y_ref)
    return np.sum((y_ref - y_pred) ** 2) / np.sum((y_ref - np.mean(y_ref)) ** 2)


def get_MAE(y_pred, y_ref):
    y_pred, y_ref = np.asarray(y_pred), np.asarray(y_ref)
    return np.mean(np.abs(y_ref - y_pred))


def train():
    df = pd.read_csv("../data/dataset.csv").fillna(0)

    X = df.drop(columns=NON_FEATURE_COLS, errors='ignore')
    y_clf = df['target_echo_chamber']            # Classification: echo chamber yes/no
    y_reg = df['opinion_polarization_t50']       # Regression: final polarization (continuous)

    # One split shared by classifier and surrogate (same rows).
    X_train, X_test, yc_train, yc_test = train_test_split(
        X, y_clf, test_size=0.2, random_state=42, stratify=y_clf)
    yr_train, yr_test = y_reg.loc[X_train.index], y_reg.loc[X_test.index]

    out_dir = Path("../models")
    out_dir.mkdir(exist_ok=True)

    # === 1) Random Forest — hyperparameters chosen by GridSearchCV (cross-validation) ===
    print("=== Random Forest (classification) — GridSearchCV ===")
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid={
            'n_estimators': [100, 200],
            'max_depth': [5, 10, None],
            'min_samples_split': [2, 5],
        },
        cv=CV_FOLDS, scoring='f1', n_jobs=1)  # n_jobs=1: parallel CV (loky) is unreliable on this Windows build
    rf_grid.fit(X_train, yc_train)
    rf = rf_grid.best_estimator_
    print("Best hyperparameters:", rf_grid.best_params_, f"(F1 CV = {rf_grid.best_score_:.4f})")
    print(classification_report(yc_test, rf.predict(X_test)))
    joblib.dump(rf, out_dir / "rf_model.pkl")

    # === 2) SVR — hyperparameters (C, gamma, epsilon) selected by GridSearchCV (Part 3) ===
    # StandardScaler belongs in the pipeline: scaling is required for the SVM.
    print("\n=== SVR (regression on final polarization) — GridSearchCV ===")
    svr_pipe = Pipeline([('scaler', StandardScaler()), ('svr', SVR(kernel='rbf'))])
    svr_grid = GridSearchCV(
        svr_pipe,
        param_grid={
            'svr__C': [1, 10, 100],
            'svr__gamma': ['scale', 0.1, 1.0],
            'svr__epsilon': [0.01, 0.05, 0.1],
        },
        cv=CV_FOLDS, scoring='r2', n_jobs=1)  # n_jobs=1: see above (unreliable multiprocessing)
    svr_grid.fit(X_train, yr_train)
    svr = svr_grid.best_estimator_
    print("Best hyperparameters:", svr_grid.best_params_, f"(R2 CV = {svr_grid.best_score_:.4f})")
    p_svr = svr.predict(X_test)
    print(f"R2 = {get_R2(p_svr, yr_test):.4f}   "
          f"RelMSE = {get_RelMSE(p_svr, yr_test):.4f}   "
          f"MAE = {get_MAE(p_svr, yr_test):.4f}")
    joblib.dump(svr, out_dir / "svr_model.pkl")

    # === 3) GPR — hyperparameters chosen by maximum marginal likelihood rather than GridSearchCV ===
    # For Gaussian processes the course uses maximum likelihood as an alternative to CV.
    # Kernel scale and noise are optimized internally by maximizing the log-likelihood.
    print("\n=== GPR (regression on final polarization) — maximum likelihood ===")
    kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1e-3)
    gpr = Pipeline([
        ('scaler', StandardScaler()),
        ('gpr', GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                         n_restarts_optimizer=3, random_state=42)),
    ])
    gpr.fit(X_train, yr_train)
    p_gpr = gpr.predict(X_test)
    print(f"R2 = {get_R2(p_gpr, yr_test):.4f}   "
          f"RelMSE = {get_RelMSE(p_gpr, yr_test):.4f}   "
          f"MAE = {get_MAE(p_gpr, yr_test):.4f}")
    joblib.dump(gpr, out_dir / "gpr_model.pkl")

    print("\nModels saved in models/ (rf_model.pkl, svr_model.pkl, gpr_model.pkl)")


if __name__ == "__main__":
    train()
