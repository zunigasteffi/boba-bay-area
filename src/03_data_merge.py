"""
Step 3: Merge Yelp + Census data and add competition features.

HOW TO USE:
1. Make sure you already ran 01 and 02
2. Run: python src/03_data_merge.py
3. Output: data/processed/boba_merged.csv

This is the final dataset used for EDA and modeling.
"""

import pandas as pd
import numpy as np
from math import radians, cos, sin, asin, sqrt
import os


def haversine(lon1, lat1, lon2, lat2):
    """Calculate distance in miles between two lat/lon points."""
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    c = 2 * asin(sqrt(a))
    miles = 3956 * c  # radio de la tierra en millas
    return miles


def add_competition_features(df):
    """Add competition features for each shop."""
    print("Calculating competition features (this takes a few minutes)...")

    lats = df["latitude"].values
    lons = df["longitude"].values
    n = len(df)

    competitors_half_mile = []
    competitors_1_mile = []
    nearest_competitor_dist = []

    for i in range(n):
        distances = []
        for j in range(n):
            if i != j:
                d = haversine(lons[i], lats[i], lons[j], lats[j])
                distances.append(d)

        distances = np.array(distances)
        competitors_half_mile.append(int(np.sum(distances <= 0.5)))
        competitors_1_mile.append(int(np.sum(distances <= 1.0)))
        nearest_competitor_dist.append(float(np.min(distances)) if len(distances) > 0 else None)

        if (i + 1) % 500 == 0:
            print(f"  Processed {i + 1}/{n} shops...")

    df["competitors_half_mile"] = competitors_half_mile
    df["competitors_1_mile"] = competitors_1_mile
    df["nearest_competitor_miles"] = np.round(nearest_competitor_dist, 3)

    return df


def add_zip_level_features(df):
    """Add zip-code-level aggregated features."""
    # numero de boba shops por zip code
    shops_per_zip = df.groupby("zip_code").size().reset_index(name="shops_in_zip")
    df = df.merge(shops_per_zip, on="zip_code", how="left")

    # rating promedio por zip
    avg_rating_zip = df.groupby("zip_code")["rating"].mean().reset_index(name="avg_rating_in_zip")
    df = df.merge(avg_rating_zip, on="zip_code", how="left")

    # tiendas por cada 10k habitantes
    df["shops_per_10k"] = (df["shops_in_zip"] / df["total_population"] * 10000).round(2)

    return df


def main():
    print("=" * 60)
    print("BOBA BAY AREA - Data Merge")
    print("=" * 60)

    # cargar ambos datasets
    yelp_df = pd.read_csv(os.path.join("data", "raw", "yelp_boba_raw.csv"))
    census_df = pd.read_csv(os.path.join("data", "raw", "census_by_zip.csv"))

    print(f"Yelp data: {len(yelp_df)} tiendas")
    print(f"Census data: {len(census_df)} codigos postales")

    # asegurar que zip_code sea string en ambos
    yelp_df["zip_code"] = yelp_df["zip_code"].astype(str).str.strip()
    census_df["zip_code"] = census_df["zip_code"].astype(str).str.strip()

    # merge
    merged = yelp_df.merge(census_df, on="zip_code", how="left")
    print(f"After merge: {len(merged)} shops ({merged['total_population'].notna().sum()} with census data)")

    # agregar features de competencia
    merged = add_competition_features(merged)

    # agregar features a nivel de zip
    merged = add_zip_level_features(merged)

    # agregar precio como numerico
    merged["price_level"] = merged["price"].apply(
        lambda x: len(x) if isinstance(x, str) else None
    )

    # guardar
    output_path = os.path.join("data", "processed", "boba_merged.csv")
    merged.to_csv(output_path, index=False)

    print(f"\nSaved to {output_path}")
    print(f"Final dataset: {len(merged)} rows x {len(merged.columns)} columns")
    print(f"\nColumns: {list(merged.columns)}")
    print(f"\nCompetition stats:")
    print(f"  Avg competitors within 0.5 mi: {merged['competitors_half_mile'].mean():.1f}")
    print(f"  Avg competitors within 1 mi: {merged['competitors_1_mile'].mean():.1f}")
    print(f"  Avg nearest competitor: {merged['nearest_competitor_miles'].mean():.3f} mi")


if __name__ == "__main__":
    main()
