"""
Step 4: Exploratory Data Analysis + Interactive Maps


HOW TO USE:
1. Make sure you already ran 01, 02, and 03
2. Run: python src/04_eda.py
3. Outputs:
   - data/processed/eda_summary.txt
   - notebooks/01_boba_map.html
   - notebooks/02_heatmap.html
   - notebooks/03_opportunity_map.html
   - notebooks/charts/ (static charts as PNG)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import folium
from folium.plugins import HeatMap, MarkerCluster
import os

# ============================================================
# PALETA DE COLORES Y TEMA
# ============================================================

# paleta principal
MATCHA = "#8FBE6D"        # matcha green
TARO = "#B49FCC"          # taro purple
STRAWBERRY = "#F2A7B3"    # strawberry pink
BROWN_SUGAR = "#A67B5B"   # brown sugar / boba pearls
MILK_TEA = "#F5E6CA"      # milk tea cream
LYCHEE = "#F7CAD0"        # lychee pink
BLUEBERRY = "#7FB3D3"     # blueberry
MANGO = "#F4C77E"         # mango yellow
DARK_TEXT = "#4A3728"      # dark brown for text
LIGHT_BG = "#FFF9F5"      # warm off-white background

BOBA_PALETTE = [TARO, MATCHA, STRAWBERRY, BLUEBERRY, MANGO, BROWN_SUGAR, LYCHEE]
BOBA_CMAP = mpl.colors.LinearSegmentedColormap.from_list("boba", [MILK_TEA, STRAWBERRY, TARO])

def set_boba_theme():
    """Apply boba theme globally to matplotlib."""
    plt.rcParams.update({
        "figure.facecolor": LIGHT_BG,
        "axes.facecolor": LIGHT_BG,
        "axes.edgecolor": BROWN_SUGAR,
        "axes.labelcolor": DARK_TEXT,
        "axes.titlepad": 15,
        "text.color": DARK_TEXT,
        "xtick.color": DARK_TEXT,
        "ytick.color": DARK_TEXT,
        "grid.color": "#F0E0D0",
        "grid.alpha": 0.5,
        "font.size": 11,
        "axes.titlesize": 15,
        "axes.labelsize": 12,
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.usetex": False,
    })

set_boba_theme()

CHARTS_DIR = os.path.join("notebooks", "charts")
os.makedirs(CHARTS_DIR, exist_ok=True)


def load_data():
    df = pd.read_csv(os.path.join("data", "processed", "boba_merged.csv"))
    df["median_household_income"] = df["median_household_income"].apply(
        lambda x: x if x > 0 else np.nan
    )
    return df


# ============================================================
# GRAFICOS ESTATICOS
# ============================================================

def chart_rating_distribution(df):
    fig, ax = plt.subplots(figsize=(10, 5))
    counts, bins, patches = ax.hist(
        df["rating"].dropna(), bins=np.arange(0.5, 5.6, 0.5),
        edgecolor="white", linewidth=1.2, alpha=0.85
    )
    # colorear cada barra con gradiente
    norm = plt.Normalize(bins[:-1].min(), bins[:-1].max())
    for patch, val in zip(patches, bins[:-1]):
        patch.set_facecolor(BOBA_CMAP(norm(val)))

    ax.axvline(df["rating"].mean(), color=TARO, linestyle="--", linewidth=2,
               label=f'Mean: {df["rating"].mean():.2f}')
    ax.set_xlabel("Yelp Rating")
    ax.set_ylabel("Number of Shops")
    ax.set_title("How Are Bay Area Boba Shops Rated?")
    ax.legend(fontsize=11, frameon=True, facecolor=LIGHT_BG, edgecolor=BROWN_SUGAR)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "01_rating_distribution.png"), dpi=150, facecolor=LIGHT_BG)
    plt.close()
    print("  Saved: 01_rating_distribution.png")


def chart_top_cities(df):
    top = df["city"].value_counts().head(15).sort_values()
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [BOBA_PALETTE[i % len(BOBA_PALETTE)] for i in range(len(top))]
    ax.barh(top.index, top.values, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_xlabel("Number of Boba Shops")
    ax.set_ylabel("")
    ax.set_title("Top 15 Cities by Boba Count")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "02_top_cities.png"), dpi=150, facecolor=LIGHT_BG)
    plt.close()
    print("  Saved: 02_top_cities.png")


def chart_rating_vs_reviews(df):
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(
        df["rating"], df["review_count"], alpha=0.35, s=25,
        c=df["rating"], cmap=BOBA_CMAP, edgecolors="white", linewidth=0.3
    )
    ax.set_xlabel("Rating")
    ax.set_ylabel("Review Count (log scale)")
    ax.set_title("Rating vs Popularity")
    ax.set_yscale("log")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "03_rating_vs_reviews.png"), dpi=150, facecolor=LIGHT_BG)
    plt.close()
    print("  Saved: 03_rating_vs_reviews.png")


def chart_competition_impact(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    bins = pd.cut(df["competitors_half_mile"], bins=[0, 5, 10, 20, 50, 200], right=True)

    grouped = df.groupby(bins, observed=True)["rating"].mean()
    grouped.plot(kind="bar", ax=axes[0], color=TARO, edgecolor="white", linewidth=1)
    axes[0].set_xlabel("Competitors within 0.5 mi")
    axes[0].set_ylabel("Average Rating")
    axes[0].set_title("More Competition = Lower Rating?")
    axes[0].tick_params(axis="x", rotation=30)

    grouped2 = df.groupby(bins, observed=True)["review_count"].mean()
    grouped2.plot(kind="bar", ax=axes[1], color=STRAWBERRY, edgecolor="white", linewidth=1)
    axes[1].set_xlabel("Competitors within 0.5 mi")
    axes[1].set_ylabel("Average Review Count")
    axes[1].set_title("More Competition = More Hype?")
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "04_competition_impact.png"), dpi=150, facecolor=LIGHT_BG)
    plt.close()
    print("  Saved: 04_competition_impact.png")


def chart_demographics_correlation(df):
    cols = [
        "rating", "review_count", "competitors_half_mile",
        "median_household_income", "median_age", "pct_asian",
        "pct_hispanic", "pct_college_educated", "pct_young_adult",
        "pct_public_transit", "shops_per_10k", "price_level",
    ]
    corr_df = df[cols].dropna()
    corr = corr_df.corr()

    # colormap divergente personalizado
    corr_cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "boba_div", [MATCHA, LIGHT_BG, STRAWBERRY]
    )

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap=corr_cmap,
        center=0, ax=ax, square=True, linewidths=1, linecolor="white",
        annot_kws={"size": 9, "color": DARK_TEXT},
        cbar_kws={"shrink": 0.8}
    )
    ax.set_title("Feature Correlations", fontsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "05_correlation_heatmap.png"), dpi=150, facecolor=LIGHT_BG)
    plt.close()
    print("  Saved: 05_correlation_heatmap.png")


def chart_income_vs_density(df):
    zip_data = df.groupby("zip_code").agg(
        shops=("id", "count"),
        income=("median_household_income", "first"),
        pop=("total_population", "first"),
        pct_asian=("pct_asian", "first"),
    ).dropna()
    zip_data["shops_per_10k"] = zip_data["shops"] / zip_data["pop"] * 10000

    # colormap para % asiatico
    asian_cmap = mpl.colors.LinearSegmentedColormap.from_list("asian", [MILK_TEA, TARO])

    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(
        zip_data["income"], zip_data["shops_per_10k"],
        c=zip_data["pct_asian"], cmap=asian_cmap,
        s=65, alpha=0.75, edgecolors="white", linewidth=0.8
    )
    cbar = plt.colorbar(scatter, label="% Asian Population")
    cbar.outline.set_edgecolor(BROWN_SUGAR)
    ax.set_xlabel("Median Household Income (USD)")
    ax.set_ylabel("Boba Shops per 10k People")
    ax.set_title("Richer Area = More Boba?")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "06_income_vs_density.png"), dpi=150, facecolor=LIGHT_BG)
    plt.close()
    print("  Saved: 06_income_vs_density.png")


def chart_price_analysis(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    price_counts = df["price"].value_counts().sort_index()
    # rename $ labels so matplotlib doesn't interpret them as LaTeX
    label_map = {"$": "Budget", "$$": "Mid", "$$$": "Upscale", "$$$$": "Premium"}
    price_counts.index = [label_map.get(str(x), str(x)) for x in price_counts.index]
    price_colors = [MATCHA, TARO, STRAWBERRY, BROWN_SUGAR][:len(price_counts)]
    axes[0].bar(price_counts.index, price_counts.values, color=price_colors, edgecolor="white", linewidth=1)
    axes[0].set_xlabel("Price Level")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Price Level Breakdown")
    axes[0].tick_params(axis="x", rotation=0)

    price_income = df.dropna(subset=["price_level", "median_household_income"])
    box_palette = {1: MATCHA, 2: TARO, 3: STRAWBERRY, 4: BROWN_SUGAR}
    available_levels = sorted(price_income["price_level"].unique())
    pal = [box_palette.get(int(l), TARO) for l in available_levels]
    sns.boxplot(
        data=price_income, x="price_level", y="median_household_income",
        ax=axes[1], palette=pal, linewidth=1.2,
        flierprops={"marker": "o", "markerfacecolor": LYCHEE, "markersize": 4}
    )
    axes[1].set_xticklabels(["Budget", "Mid", "Upscale", "Premium"][:len(available_levels)])
    axes[1].set_xlabel("Price Level")
    axes[1].set_ylabel("Median Household Income (USD)")
    axes[1].set_title("Pricier Boba in Richer Areas?")

    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "07_price_analysis.png"), dpi=150, facecolor=LIGHT_BG)
    plt.close()
    print("  Saved: 07_price_analysis.png")


# ============================================================
# MAPAS INTERACTIVOS
# ============================================================

def map_all_shops(df):
    bay_area_center = [37.56, -122.05]
    m = folium.Map(location=bay_area_center, zoom_start=10, tiles="CartoDB positron")

    marker_cluster = MarkerCluster().add_to(m)

    def rating_color(rating):
        if rating >= 4.5: return MATCHA
        elif rating >= 4.0: return TARO
        elif rating >= 3.5: return MANGO
        else: return STRAWBERRY

    for _, row in df.iterrows():
        if pd.notna(row["latitude"]) and pd.notna(row["longitude"]):
            popup_text = f"""
            <div style="font-family: 'Segoe UI', sans-serif; font-size: 13px; color: {DARK_TEXT};">
                <b style="font-size: 14px;">{row['name']}</b><br>
                ⭐ {row['rating']} &nbsp;|&nbsp; 💬 {row['review_count']} reviews<br>
                💰 {row['price'] if pd.notna(row['price']) else 'N/A'}<br>
                📍 {row['city']}<br>
                🧋 {row['competitors_half_mile']} competitors nearby
            </div>
            """
            folium.CircleMarker(
                location=[row["latitude"], row["longitude"]],
                radius=4,
                color=rating_color(row["rating"]),
                fill=True,
                fillColor=rating_color(row["rating"]),
                fillOpacity=0.7,
                popup=folium.Popup(popup_text, max_width=260),
            ).add_to(marker_cluster)

    legend_html = f"""
    <div style="position:fixed; bottom:30px; left:30px; z-index:1000;
         background: {LIGHT_BG}; padding:14px 18px; border-radius:12px;
         border:2px solid {BROWN_SUGAR}; font-family:'Segoe UI',sans-serif;
         font-size:13px; color:{DARK_TEXT}; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
        <b style="font-size:14px;">🧋 Boba Ratings</b><br><br>
        <span style="color:{MATCHA};">●</span> 4.5+ (amazing)<br>
        <span style="color:{TARO};">●</span> 4.0 – 4.4 (great)<br>
        <span style="color:{MANGO};">●</span> 3.5 – 3.9 (decent)<br>
        <span style="color:{STRAWBERRY};">●</span> Below 3.5 (meh)
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    output = os.path.join("notebooks", "01_boba_map.html")
    m.save(output)
    print(f"  Saved: {output}")


def map_heatmap(df):
    bay_area_center = [37.56, -122.05]
    m = folium.Map(location=bay_area_center, zoom_start=10, tiles="CartoDB dark_matter")

    heat_data = df[["latitude", "longitude"]].dropna().values.tolist()
    gradient = {0.2: MILK_TEA, 0.4: LYCHEE, 0.6: STRAWBERRY, 0.8: TARO, 1.0: "#7B2D8E"}
    HeatMap(heat_data, radius=12, blur=15, max_zoom=13, gradient=gradient).add_to(m)

    legend_html = f"""
    <div style="position:fixed; bottom:30px; left:30px; z-index:1000;
         background: rgba(30,30,30,0.85); padding:14px 18px; border-radius:12px;
         border:1px solid {TARO}; font-family:'Segoe UI',sans-serif;
         font-size:13px; color:white; box-shadow: 0 2px 8px rgba(0,0,0,0.3);">
        <b style="font-size:14px;">🔥 Boba Density</b><br><br>
        <span style="color:{MILK_TEA};">●</span> Low &nbsp;→&nbsp;
        <span style="color:{STRAWBERRY};">●</span> Medium &nbsp;→&nbsp;
        <span style="color:#7B2D8E;">●</span> High
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    output = os.path.join("notebooks", "02_heatmap.html")
    m.save(output)
    print(f"  Saved: {output}")


def map_opportunity_zones(df):
    bay_area_center = [37.56, -122.05]
    m = folium.Map(location=bay_area_center, zoom_start=10, tiles="CartoDB positron")

    zip_agg = df.groupby("zip_code").agg(
        shops=("id", "count"),
        lat=("latitude", "mean"),
        lon=("longitude", "mean"),
        pop=("total_population", "first"),
        income=("median_household_income", "first"),
        pct_asian=("pct_asian", "first"),
        pct_young_adult=("pct_young_adult", "first"),
        city=("city", "first"),
    ).dropna()

    zip_agg["shops_per_10k"] = zip_agg["shops"] / zip_agg["pop"] * 10000

    zip_agg["demand_score"] = (
        zip_agg["pct_asian"] / zip_agg["pct_asian"].max() * 0.3
        + zip_agg["pct_young_adult"] / zip_agg["pct_young_adult"].max() * 0.3
        + zip_agg["income"].clip(upper=200000) / 200000 * 0.2
        + zip_agg["pop"] / zip_agg["pop"].max() * 0.2
    )

    zip_agg["opportunity_score"] = zip_agg["demand_score"] / (zip_agg["shops_per_10k"] + 0.5)

    top_opportunities = zip_agg.nlargest(20, "opportunity_score")

    for _, row in top_opportunities.iterrows():
        popup_text = f"""
        <div style="font-family:'Segoe UI',sans-serif; font-size:13px; color:{DARK_TEXT};">
            <b style="font-size:14px;">📍 ZIP {row.name}</b> ({row['city']})<br><br>
            🧋 Shops: {row['shops']} ({row['shops_per_10k']:.1f} per 10k)<br>
            👥 Population: {row['pop']:,.0f}<br>
            💰 Income: ${row['income']:,.0f}<br>
            🏮 % Asian: {row['pct_asian']:.1f}%<br>
            🧑‍🎓 % Young Adult: {row['pct_young_adult']:.1f}%<br>
            <br><b style="color:{TARO};">Opportunity Score: {row['opportunity_score']:.2f}</b>
        </div>
        """
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=row["opportunity_score"] * 15,
            color=TARO,
            fill=True,
            fillColor=TARO,
            fillOpacity=0.35,
            popup=folium.Popup(popup_text, max_width=300),
            weight=2,
        ).add_to(m)

    for _, row in df.iterrows():
        if pd.notna(row["latitude"]):
            folium.CircleMarker(
                location=[row["latitude"], row["longitude"]],
                radius=1.5,
                color=STRAWBERRY,
                fill=True,
                fillColor=STRAWBERRY,
                fillOpacity=0.25,
                weight=0,
            ).add_to(m)

    legend_html = f"""
    <div style="position:fixed; bottom:30px; left:30px; z-index:1000;
         background:{LIGHT_BG}; padding:14px 18px; border-radius:12px;
         border:2px solid {BROWN_SUGAR}; font-family:'Segoe UI',sans-serif;
         font-size:13px; color:{DARK_TEXT}; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
        <b style="font-size:14px;">📍 Opportunity Map</b><br><br>
        <span style="color:{TARO};">●</span> Underserved areas (bigger = more opportunity)<br>
        <span style="color:{STRAWBERRY};">●</span> Existing boba shops
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    output = os.path.join("notebooks", "03_opportunity_map.html")
    m.save(output)
    print(f"  Saved: {output}")

    return top_opportunities


# ============================================================
# RESUMEN
# ============================================================

def save_summary(df, opportunities):
    lines = []
    lines.append("=" * 60)
    lines.append("BOBA BAY AREA - EDA Summary")
    lines.append("=" * 60)
    lines.append(f"\nTotal shops: {len(df)}")
    lines.append(f"Cities covered: {df['city'].nunique()}")
    lines.append(f"Zip codes: {df['zip_code'].nunique()}")
    lines.append(f"\n--- Ratings ---")
    lines.append(f"Mean rating: {df['rating'].mean():.2f}")
    lines.append(f"Median rating: {df['rating'].median():.1f}")
    lines.append(f"Shops rated 4.5+: {(df['rating'] >= 4.5).sum()} ({(df['rating'] >= 4.5).mean()*100:.1f}%)")
    lines.append(f"\n--- Competition ---")
    lines.append(f"Avg competitors in 0.5 mi: {df['competitors_half_mile'].mean():.1f}")
    lines.append(f"Avg competitors in 1 mi: {df['competitors_1_mile'].mean():.1f}")
    lines.append(f"Most competitive zip: {df.loc[df['competitors_half_mile'].idxmax(), 'city']} ({df['competitors_half_mile'].max()} in 0.5 mi)")
    lines.append(f"\n--- Top 5 Cities ---")
    for city, count in df["city"].value_counts().head(5).items():
        lines.append(f"  {city}: {count} shops")
    lines.append(f"\n--- Top 10 Opportunity Zones ---")
    for _, row in opportunities.head(10).iterrows():
        lines.append(f"  ZIP {row.name} ({row['city']}): {row['shops']} shops, score={row['opportunity_score']:.2f}")

    summary = "\n".join(lines)

    output = os.path.join("data", "processed", "eda_summary.txt")
    with open(output, "w") as f:
        f.write(summary)
    print(f"\n{summary}")
    print(f"\nSaved summary to {output}")


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 60)
    print("BOBA BAY AREA - Exploratory Data Analysis")
    print("=" * 60)

    df = load_data()
    print(f"Loaded {len(df)} shops with {len(df.columns)} features\n")

    print("Generating charts...")
    chart_rating_distribution(df)
    chart_top_cities(df)
    chart_rating_vs_reviews(df)
    chart_competition_impact(df)
    chart_demographics_correlation(df)
    chart_income_vs_density(df)
    chart_price_analysis(df)

    print("\nGenerating interactive maps...")
    map_all_shops(df)
    map_heatmap(df)
    opportunities = map_opportunity_zones(df)

    save_summary(df, opportunities)

    print("\n" + "=" * 60)
    print("DONE! Open the HTML files in your browser to explore the maps.")
    print("Charts saved in notebooks/charts/")
    print("=" * 60)


if __name__ == "__main__":
    main()
