"""
Step 1: Scrape boba/tea shops from Yelp Fusion API across the Bay Area.

HOW TO:
1. Replace API_KEY with your actual Yelp API key
2. Run: python src/01_yelp_scraper.py
3. Output: data/raw/yelp_boba_raw.csv

The Yelp API returns 50 results per call and max 240 per location query,
so we search multiple Bay Area cities to get full coverage.
"""

import requests
import pandas as pd
import time
import os

API_KEY = "API_KEY"

HEADERS = {"Authorization": f"Bearer {API_KEY}"}
BASE_URL = "https://api.yelp.com/v3/businesses/search"

# ciudades del Bay Area donde buscamos
# usamos multiples ubicaciones para evitar el limite de 240 resultados por query
LOCATIONS = [
    "Berkeley, CA",
    "Oakland, CA",
    "San Francisco, CA",
    "San Jose, CA",
    "Fremont, CA",
    "Hayward, CA",
    "Sunnyvale, CA",
    "Santa Clara, CA",
    "Palo Alto, CA",
    "Mountain View, CA",
    "Daly City, CA",
    "Richmond, CA",
    "Concord, CA",
    "Walnut Creek, CA",
    "Milpitas, CA",
    "Cupertino, CA",
    "Redwood City, CA",
    "San Mateo, CA",
    "Alameda, CA",
    "Union City, CA",
    "Newark, CA",
    "Pleasanton, CA",
    "Dublin, CA",
    "Livermore, CA",
    "Emeryville, CA",
]

# terminos de busqueda para capturar diferentes tipos de boba shops
SEARCH_TERMS = ["boba", "bubble tea", "milk tea"]


def fetch_businesses(term, location, offset=0):
    """Fetch one page of results from Yelp API."""
    params = {
        "term": term,
        "location": location,
        "limit": 50,
        "offset": offset,
        "sort_by": "best_match",
    }
    try:
        response = requests.get(BASE_URL, headers=HEADERS, params=params)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException:
        # algunos queries no tienen mas resultados
        return None


def scrape_all_boba_shops():
    """Loop through all locations and search terms to collect boba shops."""
    all_businesses = []
    seen_ids = set()  # evitar duplicados entre busquedas

    for location in LOCATIONS:
        for term in SEARCH_TERMS:
            print(f"Searching '{term}' in {location}...")
            offset = 0

            while offset < 240:  # Yelp limita a 240 resultados por query
                data = fetch_businesses(term, location, offset)

                if data is None or "businesses" not in data:
                    break

                businesses = data["businesses"]
                if len(businesses) == 0:
                    break

                for biz in businesses:
                    if biz["id"] not in seen_ids:
                        seen_ids.add(biz["id"])
                        all_businesses.append({
                            "id": biz["id"],
                            "name": biz["name"],
                            "rating": biz.get("rating"),
                            "review_count": biz.get("review_count"),
                            "price": biz.get("price", ""),
                            "latitude": biz["coordinates"].get("latitude"),
                            "longitude": biz["coordinates"].get("longitude"),
                            "address": ", ".join(biz["location"].get("display_address", [])),
                            "city": biz["location"].get("city", ""),
                            "zip_code": biz["location"].get("zip_code", ""),
                            "phone": biz.get("phone", ""),
                            "categories": ", ".join([c["title"] for c in biz.get("categories", [])]),
                            "is_closed": biz.get("is_closed", False),
                        })

                offset += 50
                time.sleep(0.2)  # pausa para no exceder el rate limit

            time.sleep(0.3)

    return all_businesses


def main():
    print("=" * 60)
    print("BOBA BAY AREA - Yelp Data Collection")
    print("=" * 60)

    businesses = scrape_all_boba_shops()

    df = pd.DataFrame(businesses)

    # limpieza basica
    df = df[df["latitude"].notna() & df["longitude"].notna()]
    df = df[~df["is_closed"]]
    df = df.drop(columns=["is_closed"])

    # guardar
    output_path = os.path.join("data", "raw", "yelp_boba_raw.csv")
    df.to_csv(output_path, index=False)

    print(f"\nDone! Scraped {len(df)} unique boba shops.")
    print(f"Saved to {output_path}")
    print(f"\nSample:\n{df.head()}")
    print(f"\nCities covered: {df['city'].nunique()}")
    print(f"Rating distribution:\n{df['rating'].describe()}")


if __name__ == "__main__":
    main()
