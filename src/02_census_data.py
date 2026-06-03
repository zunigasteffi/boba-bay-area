"""
Step 2: Pull demographic data from US Census Bureau API by zip code.

HOW TO USE:
1. Get Census API key at: https://api.census.gov/data/key_signup.html
2. Replace CENSUS_API_KEY with your key
3. Make sure you already ran 01_yelp_scraper.py
4. Run: python src/02_census_data.py
5. Output: data/raw/census_by_zip.csv

Uses the American Community Survey (ACS) 5-Year Estimates.
"""

import requests
import pandas as pd
import os

CENSUS_API_KEY = "CENSUS_API_KEY"

# endpoint del ACS 5-Year Estimates (el mas reciente disponible)
BASE_URL = "https://api.census.gov/data/2022/acs/acs5"

# variables que queremos obtener
# lista completa: https://api.census.gov/data/2022/acs/acs5/variables.html
VARIABLES = {
    "B01003_001E": "total_population",
    "B19013_001E": "median_household_income",
    "B01002_001E": "median_age",
    "B02001_001E": "race_total",
    "B02001_002E": "race_white",
    "B02001_005E": "race_asian",
    "B03003_003E": "hispanic_latino",
    "B15003_022E": "bachelors_degree",
    "B15003_023E": "masters_degree",
    "B15003_025E": "doctorate_degree",
    "B15003_001E": "education_total",
    "B08301_001E": "commuters_total",
    "B08301_010E": "commuters_public_transit",
    "B01001_001E": "age_sex_total",
    "B01001_007E": "male_18_19",
    "B01001_008E": "male_20",
    "B01001_009E": "male_21",
    "B01001_010E": "male_22_24",
    "B01001_011E": "male_25_29",
    "B01001_031E": "female_18_19",
    "B01001_032E": "female_20",
    "B01001_033E": "female_21",
    "B01001_034E": "female_22_24",
    "B01001_035E": "female_25_29",
}


def fetch_census_data(zip_codes):
    """Fetch census variables for California zip codes."""

    var_string = ",".join(VARIABLES.keys())

    # consultamos todos los ZCTAs de California y filtramos a los nuestros
    params = {
        "get": f"NAME,{var_string}",
        "for": "zip code tabulation area:*",
        "in": "state:06",  # 06 = California
        "key": CENSUS_API_KEY,
    }

    print("Fetching Census data for California zip codes...")
    response = requests.get(BASE_URL, params=params)
    response.raise_for_status()

    data = response.json()

    # la primera fila son los headers
    headers = data[0]
    rows = data[1:]

    df = pd.DataFrame(rows, columns=headers)

    # renombrar columna de ZCTA para hacer merge despues
    df = df.rename(columns={"zip code tabulation area": "zip_code"})

    # renombrar codigos de variables a nombres legibles
    df = df.rename(columns=VARIABLES)

    # quedarnos solo con los zip codes que aparecen en nuestros datos de Yelp
    df = df[df["zip_code"].isin(zip_codes)]

    return df


def engineer_features(df):
    """Create useful derived features from raw census data."""

    # convertir a numerico (la API del Census devuelve strings)
    numeric_cols = list(VARIABLES.values())
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # porcentajes
    df["pct_asian"] = (df["race_asian"] / df["race_total"] * 100).round(2)
    df["pct_hispanic"] = (df["hispanic_latino"] / df["race_total"] * 100).round(2)
    df["pct_college_educated"] = (
        (df["bachelors_degree"] + df["masters_degree"] + df["doctorate_degree"])
        / df["education_total"]
        * 100
    ).round(2)
    df["pct_public_transit"] = (
        df["commuters_public_transit"] / df["commuters_total"] * 100
    ).round(2)

    # poblacion de adultos jovenes (18-29) como porcentaje
    young_adult_cols = [
        "male_18_19", "male_20", "male_21", "male_22_24", "male_25_29",
        "female_18_19", "female_20", "female_21", "female_22_24", "female_25_29",
    ]
    df["young_adult_pop"] = df[young_adult_cols].sum(axis=1)
    df["pct_young_adult"] = (df["young_adult_pop"] / df["age_sex_total"] * 100).round(2)

    # columnas finales
    final_cols = [
        "zip_code",
        "NAME",
        "total_population",
        "median_household_income",
        "median_age",
        "pct_asian",
        "pct_hispanic",
        "pct_college_educated",
        "pct_public_transit",
        "pct_young_adult",
        "young_adult_pop",
    ]

    return df[final_cols].copy()


def main():
    print("=" * 60)
    print("BOBA BAY AREA - Census Data Collection")
    print("=" * 60)

    # cargar datos de Yelp para obtener los zip codes que necesitamos
    yelp_path = os.path.join("data", "raw", "yelp_boba_raw.csv")
    if not os.path.exists(yelp_path):
        print(f"ERROR: {yelp_path} not found. Run 01_yelp_scraper.py first!")
        return

    yelp_df = pd.read_csv(yelp_path)
    zip_codes = yelp_df["zip_code"].dropna().astype(str).unique().tolist()
    print(f"Found {len(zip_codes)} unique zip codes in Yelp data")

    # obtener datos del censo
    census_df = fetch_census_data(zip_codes)
    print(f"Got Census data for {len(census_df)} zip codes")

    # crear features
    census_clean = engineer_features(census_df)

    # guardar
    output_path = os.path.join("data", "raw", "census_by_zip.csv")
    census_clean.to_csv(output_path, index=False)

    print(f"\nSaved to {output_path}")
    print(f"\nSample:\n{census_clean.head()}")
    print(f"\nMedian income range: ${census_clean['median_household_income'].min():,.0f} - ${census_clean['median_household_income'].max():,.0f}")
    print(f"Pct Asian range: {census_clean['pct_asian'].min():.1f}% - {census_clean['pct_asian'].max():.1f}%")
    print(f"Pct Young Adult range: {census_clean['pct_young_adult'].min():.1f}% - {census_clean['pct_young_adult'].max():.1f}%")


if __name__ == "__main__":
    main()
