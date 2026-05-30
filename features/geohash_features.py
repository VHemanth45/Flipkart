def generate_geohash_features(df):
    """Creates hierarchical geographical regions for the fallback mechanism."""
    df = df.copy()
    df['geohash'] = df['geohash'].astype(str)
    
    # Level 1: Highly specific area. Level 3: Broad city region.
    df['geohash_lvl_1'] = df['geohash']                    
    df['geohash_lvl_2'] = df['geohash'].str.slice(0, 5)    
    df['geohash_lvl_3'] = df['geohash'].str.slice(0, 4)    
    
    return df.drop(columns=['geohash'])