import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import os

# Import modules from our project structure
from configs import CONFIG
from features.time_features import add_time_features
from features.geohash_features import generate_geohash_features
from features.weather_features import clean_weather_and_infra
from features.target_encoding import target_encode_with_smoothing
from models.lgbm import train_lgbm_fold

def preprocess_pipeline(df):
    """Runs all static feature engineering."""
    df = add_time_features(df)
    df = generate_geohash_features(df)
    df = clean_weather_and_infra(df, CONFIG['categorical_cols'], CONFIG['numeric_cols'])
    return df

def main():
    print("1. Loading Data...")
    train_data = pd.read_csv('data/train.csv')
    
    print("2. Applying Static Feature Engineering...")
    train_data = preprocess_pipeline(train_data)
    
    # Define columns that the model CANNOT read natively
    columns_to_exclude = [CONFIG['target_col'], 'index', 'Index', 'timestamp'] + CONFIG['categorical_cols']
    base_features = [c for c in train_data.columns if c not in columns_to_exclude and 'geohash' not in c]
    
    print(f"3. Starting {CONFIG['n_splits']}-Fold Cross Validation...")
    kf = KFold(n_splits=CONFIG['n_splits'], shuffle=True, random_state=42)
    oof_predictions = np.zeros(len(train_data))
    
    # =======================================================
    # THE MISSING LINE: We must create the empty list here!
    # =======================================================
    models = [] 
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(train_data)):
        print(f"\n--- Fold {fold+1} ---")
        
        train_fold = train_data.iloc[train_idx].copy()
        val_fold = train_data.iloc[val_idx].copy()
        current_features = base_features.copy()
        
        # Apply Target Encoding Dynamically
        for col in CONFIG['geohash_levels_to_encode'] + CONFIG['categorical_cols']:
            encoded_col = f"{col}_encoded"
            train_fold[encoded_col], val_fold[encoded_col] = target_encode_with_smoothing(
                train_fold, val_fold, col, CONFIG['target_col'], CONFIG['smoothing_weight']
            )
            current_features.append(encoded_col)
            
        X_train, y_train = train_fold[current_features], train_fold[CONFIG['target_col']]
        X_val, y_val = val_fold[current_features], val_fold[CONFIG['target_col']]
        
        model, val_preds = train_lgbm_fold(
            X_train, y_train, X_val, y_val, 
            CONFIG['lgb_params'], CONFIG['num_boost_round'], CONFIG['early_stopping_rounds']
        )
        
        oof_predictions[val_idx] = val_preds
        
        # Save the trained model for this fold
        models.append(model)
        
    print("\n====================================")
    final_score = max(0, 100 * r2_score(train_data[CONFIG['target_col']], oof_predictions))
    print(f"FINAL OOF CUSTOM R2 SCORE: {final_score:.4f}")
    print("====================================")

    # ==========================================
    # GENERATE TEST PREDICTIONS AND CSV
    # ==========================================
    print("\n4. Loading and Preparing Test Data...")
    test_data = pd.read_csv('data/test.csv')
    
    # 4a. Apply static features
    test_data = preprocess_pipeline(test_data)
    
    # 4b. Target encode the test set using the FULL train dataset
    final_features = base_features.copy()
    for col in CONFIG['geohash_levels_to_encode'] + CONFIG['categorical_cols']:
        encoded_col = f"{col}_encoded"
        _, test_data[encoded_col] = target_encode_with_smoothing(
            train_data, test_data, col, CONFIG['target_col'], CONFIG['smoothing_weight']
        )
        final_features.append(encoded_col)
        
    print("5. Generating Ensembled Predictions...")
    test_predictions = np.zeros(len(test_data))
    
    # Average the predictions from all 5 models
    for model in models:
        test_predictions += model.predict(test_data[final_features]) / len(models)
        
    # 6. Create the final CSV
    # Check if the column is named 'index' or 'Index' in the test file
    index_col_name = 'Index' if 'Index' in test_data.columns else 'index'
    
    submission = pd.DataFrame({
        'Index': test_data[index_col_name],
        'demand': test_predictions
    })
    
    submission.to_csv('submission.csv', index=False)
    print("\n✅ Success! Predictions saved to 'submission.csv'")

if __name__ == "__main__":
    main()