def clean_weather_and_infra(df, categorical_cols, numeric_cols):
    """Handles missing values and standardizes text formats."""
    df = df.copy()
    
    for col in categorical_cols:
        if col in df.columns:
            # Lowercase string to unify categories (e.g. 'Sunny' and 'sunny')
            df[col] = df[col].astype(str).fillna('unknown').str.lower()
            
    for col in numeric_cols:
        if col in df.columns:
            # Fill missing numeric data with median to prevent model crashes
            df[col] = df[col].fillna(df[col].median())
            
    return df