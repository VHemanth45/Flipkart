def add_time_features(df):

    tmp = df["timestamp"].str.split(":", expand=True)

    df["hour"] = tmp[0].astype(int)
    df["minute"] = tmp[1].astype(int)

    df["slot"] = df["hour"] * 4 + df["minute"] // 15

    return df