def target_encode_with_smoothing(train_df, val_df, col, target, weight):
    """
    Applies Bayesian Smoothed Target Encoding.
    Prevents overfitting on categories that have very few samples.
    """
    global_mean = train_df[target].mean()
    agg = train_df.groupby(col)[target].agg(['count', 'mean'])
    
    smooth_mean = (agg['count'] * agg['mean'] + weight * global_mean) / (agg['count'] + weight)
    
    train_encoded = train_df[col].map(smooth_mean).fillna(global_mean)
    val_encoded = val_df[col].map(smooth_mean).fillna(global_mean)
    
    return train_encoded, val_encoded