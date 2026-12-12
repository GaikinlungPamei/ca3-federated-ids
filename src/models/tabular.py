"""Centralized tree baselines on the same processed splits. Class imbalance handled by balanced class weights;
LightGBM stops early on VALIDATION loss (never test)."""
from __future__ import annotations

import numpy as np


def train_tabular(name: str, Xtr, ytr, Xva, yva, seed: int = 0, n_jobs: int = 4):
    """Return a fitted model with .predict(X). name: rf | lgbm."""
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        m = RandomForestClassifier(n_estimators=200, min_samples_leaf=1, class_weight="balanced_subsample",
                                   n_jobs=n_jobs, random_state=seed)
        return m.fit(Xtr, ytr)
    if name == "lgbm":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, class_weight="balanced", random_state=seed, n_jobs=n_jobs,
                               verbose=-1)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(50, verbose=False)])
        return m
    raise ValueError(name)
