import lightgbm as lgb
from sklearn.metrics import r2_score

def custom_r2_metric(preds, train_data):

    y_true = train_data.get_label()

    score = max(0, 100 * r2_score(y_true, preds))

    return "r2_score", score, True

def train_lgbm_fold(X_train, y_train, X_val, y_val, params, num_boost_round, early_stopping_rounds):
    """Trains a single LightGBM fold and returns the model and predictions."""
    trn_data = lgb.Dataset(X_train, label=y_train)
    vld_data = lgb.Dataset(X_val, label=y_val)
    
    model = lgb.train(
        params,
        trn_data,
        num_boost_round=num_boost_round,
        valid_sets=[trn_data, vld_data],
        feval=custom_r2_metric,
        callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)]
    )
    
    val_preds = model.predict(X_val, num_iteration=model.best_iteration)
    return model, val_preds