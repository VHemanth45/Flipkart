# ==========================================
# EXPERIMENT CONFIGURATION
# ==========================================
CONFIG = {
    'target_col': 'demand',
    'n_splits': 5,                
    'smoothing_weight': 20,       
    'num_boost_round': 2000,      
    'early_stopping_rounds': 100, 
    
    # Feature definitions
    'categorical_cols': ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather'],
    'numeric_cols': ['NumberofLanes', 'Temperature'],
    'geohash_levels_to_encode': ['geohash_lvl_1', 'geohash_lvl_2', 'geohash_lvl_3'],
    
    # Model Hyperparameters
    'lgb_params': {
        'objective': 'regression',
        'learning_rate': 0.05,    
        'max_depth': 8,           
        'num_leaves': 64,         
        'colsample_bytree': 0.8,  
        'subsample': 0.8,         
        'verbose': -1,
        'metric': 'None'          
    }
}