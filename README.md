# Boba Bay Area Analytics

I spend a lot of time at Bay Street in Emeryville and I've constantly wondered why there's no boba shop there. It's an outdoor mall with food, clothing stores, a movie theater, but not really a drink while you walk around. And it's not just Bay Street. There are a ton of spots across the Bay Area where you'd expect boba to exist (near anime shops, bookstores, places where people browse and hang out).

So I wanted to figure out if that feeling was backed by data. I scraped 2,465 boba shops from Yelp, pulled Census demographics for every zip code in the Bay Area, and built a model to predict where the next boba shop should open.

## What I Found

- **Review count is the strongest predictor of a shop's rating**, not location or demographics. Meaning product quality matters way more than where you set up shop.
- The average boba shop has **13.7 competitors within half a mile**. The Bay Area is saturated, but not evenly.
- Demographic features like % Asian population, % young adults, and income only explain about 10% of rating variance. The rest comes down to the shop itself.
- **Palo Alto, San Rafael, and parts of San Jose** came out as the top underserved markets. Areas with high demand signals but surprisingly few shops.

## Interactive Maps

The project generates four interactive maps you can open in your browser:

| Map | What it shows |
|-----|-------------|
| `01_boba_map.html` | All 2,465 shops color-coded by Yelp rating with clickable popups |
| `02_heatmap.html` | Density heatmap showing where boba is concentrated |
| `03_opportunity_map.html` | Underserved zip codes based on a demand-supply gap |
| `04_prediction_map.html` | ML-predicted best locations to open a new shop |

## Tech Stack

**Data Collection:** Yelp Fusion API, US Census Bureau API  
**Analysis:** Python, pandas, NumPy, geopandas  
**Visualization:** matplotlib, seaborn, Folium (interactive maps)  
**Modeling:** scikit-learn (Linear Regression, Ridge, Random Forest, Gradient Boosting)

## Project Structure

```
boba-bay-area/
├── src/
│   ├── 01_yelp_scraper.py       # Scrape boba shops from Yelp API
│   ├── 02_census_data.py        # Pull demographics by zip code
│   ├── 03_data_merge.py         # Merge datasets + competition features
│   ├── 04_eda.py                # EDA, charts, and interactive maps
│   └── 05_modeling.py           # Predictive models + opportunity analysis
├── data/
│   ├── raw/                     # Raw API data (not tracked in git)
│   └── processed/               # Cleaned merged datasets
├── notebooks/
│   ├── charts/                  # Static visualizations (PNG)
│   └── *.html                   # Interactive Folium maps
├── requirements.txt
└── README.md
```

## How to Run

You'll need your own API keys (both are free):
- **Yelp Fusion API:** [fusion.yelp.com](https://fusion.yelp.com)
- **Census Bureau API:** [api.census.gov/data/key_signup.html](https://api.census.gov/data/key_signup.html)

```bash
git clone https://github.com/YOUR_USERNAME/boba-bay-area.git
cd boba-bay-area
pip install -r requirements.txt
```

Then add your API keys in `src/01_yelp_scraper.py` and `src/02_census_data.py`, and run the scripts in order:

```bash
python src/01_yelp_scraper.py
python src/02_census_data.py
python src/03_data_merge.py
python src/04_eda.py
python src/05_modeling.py
```

## Sample Visualizations

### Rating Distribution
![Rating Distribution](notebooks/charts/01_rating_distribution.png)

### What Predicts a Boba Shop's Rating?
![Feature Importance](notebooks/charts/09_feature_importance.png)

### Top Locations to Open a Boba Shop
![Top Opportunities](notebooks/charts/11_top_opportunities.png)

## Data Sources

- [Yelp Fusion API](https://fusion.yelp.com) — business listings, ratings, reviews, coordinates
- [US Census Bureau ACS 5-Year Estimates](https://data.census.gov) — demographics by zip code
