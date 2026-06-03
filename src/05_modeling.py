"""
Step 5: Predictive Modeling + "Where to Open Next" Analysis

HOW TO USE:
1. Make sure you already ran 01-04
2. Run: python src/05_modeling.py
3. Outputs:
   - notebooks/charts/08_model_comparison.png
   - notebooks/charts/09_feature_importance.png
   - notebooks/charts/10_predicted_vs_actual.png
   - notebooks/charts/11_top_opportunities.png
   - data/processed/model_results.txt
   - notebooks/04_prediction_map.html
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import folium
import os
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# PALETA DE COLORES (igual que 04_eda.py)
# ============================================================
MATCHA = "#8FBE6D"
TARO = "#B49FCC"
STRAWBERRY = "#F2A7B3"
BROWN_SUGAR = "#A67B5B"
MILK_TEA = "#F5E6CA"
LYCHEE = "#F7CAD0"
BLUEBERRY = "#7FB3D3"
MANGO = "#F4C77E"
DARK_TEXT = "#4A3728"
LIGHT_BG = "#FFF9F5"

BOBA_PALETTE = [TARO, MATCHA, STRAWBERRY, BLUEBERRY, MANGO, BROWN_SUGAR, LYCHEE]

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

CHARTS_DIR = os.path.join("notebooks", "charts")
os.makedirs(CHARTS_DIR, exist_ok=True)


# ============================================================
# PREPARACION DE DATOS
# ============================================================

def prepare_features(df):
    """Select and clean features for modeling."""

    # features que usamos para predecir rating
    feature_cols = [
        "review_count",
        "price_level",
        "competitors_half_mile",
        "competitors_1_mile",
        "nearest_competitor_miles",
        "shops_in_zip",
        "shops_per_10k",
        "total_population",
        "median_household_income",
        "median_age",
        "pct_asian",
        "pct_hispanic",
        "pct_college_educated",
        "pct_public_transit",
        "pct_young_adult",
    ]

    target = "rating"

    # eliminar filas con valores faltantes
    model_df = df[feature_cols + [target, "name", "city", "zip_code", "latitude", "longitude"]].dropna()

    print(f"Modeling dataset: {len(model_df)} shops (dropped {len(df) - len(model_df)} with missing data)")
    print(f"Features: {len(feature_cols)}")

    return model_df, feature_cols, target


# ============================================================
# ENTRENAMIENTO Y EVALUACION DE MODELOS
# ============================================================

def train_and_evaluate(model_df, feature_cols, target):
    """Train multiple models and compare performance."""

    X = model_df[feature_cols]
    y = model_df[target]

    # dividir datos
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # escalar features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # definir modelos
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_leaf=5, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            min_samples_leaf=5, random_state=42
        ),
    }

    results = {}
    trained_models = {}

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    for name, model in models.items():
        # usar datos escalados para modelos lineales, crudos para arboles
        if "Linear" in name or "Ridge" in name:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="r2")
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results[name] = {
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2,
            "CV_R2_mean": cv_scores.mean(),
            "CV_R2_std": cv_scores.std(),
            "predictions": y_pred,
        }
        trained_models[name] = model

        print(f"\n{name}:")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE:  {mae:.4f}")
        print(f"  R2:   {r2:.4f}")
        print(f"  CV R2: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    return results, trained_models, X_train, X_test, y_train, y_test, scaler


# ============================================================
# GRAFICOS
# ============================================================

def chart_model_comparison(results):
    """Compare model performance."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    model_names = list(results.keys())
    colors = [TARO, BLUEBERRY, MATCHA, STRAWBERRY]

    # RMSE
    rmse_vals = [results[m]["RMSE"] for m in model_names]
    axes[0].barh(model_names, rmse_vals, color=colors, edgecolor="white")
    axes[0].set_xlabel("RMSE (lower is better)")
    axes[0].set_title("Root Mean Squared Error")

    # MAE
    mae_vals = [results[m]["MAE"] for m in model_names]
    axes[1].barh(model_names, mae_vals, color=colors, edgecolor="white")
    axes[1].set_xlabel("MAE (lower is better)")
    axes[1].set_title("Mean Absolute Error")

    # R2
    r2_vals = [results[m]["R2"] for m in model_names]
    axes[2].barh(model_names, r2_vals, color=colors, edgecolor="white")
    axes[2].set_xlabel("R2 Score (higher is better)")
    axes[2].set_title("R-Squared")

    plt.suptitle("Model Performance Comparison", fontsize=16, color=DARK_TEXT, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "08_model_comparison.png"), dpi=150,
                facecolor=LIGHT_BG, bbox_inches="tight")
    plt.close()
    print("  Saved: 08_model_comparison.png")


def chart_feature_importance(model, feature_cols):
    """Feature importance from the best tree-based model."""
    importance = pd.Series(model.feature_importances_, index=feature_cols)
    importance = importance.sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 7))

    # gradient colors based on importance
    cmap = mpl.colors.LinearSegmentedColormap.from_list("fi", [MILK_TEA, TARO])
    norm = plt.Normalize(importance.min(), importance.max())
    colors = [cmap(norm(v)) for v in importance.values]

    importance.plot(kind="barh", ax=ax, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_xlabel("Importance")
    ax.set_title("What Predicts a Boba Shop's Rating?")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "09_feature_importance.png"), dpi=150, facecolor=LIGHT_BG)
    plt.close()
    print("  Saved: 09_feature_importance.png")


def chart_predicted_vs_actual(y_test, y_pred, model_name):
    """Predicted vs actual scatter plot."""
    fig, ax = plt.subplots(figsize=(8, 8))

    cmap = mpl.colors.LinearSegmentedColormap.from_list("pva", [STRAWBERRY, TARO, MATCHA])

    ax.scatter(y_test, y_pred, alpha=0.4, s=30, c=y_test, cmap=cmap,
               edgecolors="white", linewidth=0.3)

    # perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "--", color=BROWN_SUGAR, linewidth=2,
            label="Perfect prediction")

    ax.set_xlabel("Actual Rating")
    ax.set_ylabel("Predicted Rating")
    ax.set_title(f"Predicted vs Actual ({model_name})")
    ax.legend(frameon=True, facecolor=LIGHT_BG, edgecolor=BROWN_SUGAR)
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "10_predicted_vs_actual.png"), dpi=150, facecolor=LIGHT_BG)
    plt.close()
    print("  Saved: 10_predicted_vs_actual.png")


# ============================================================
# DONDE ABRIR SIGUIENTE
# ============================================================

def find_opportunities(df, model, feature_cols, scaler=None):
    """
    Use the model to score zip codes on predicted success.
    Combines predicted rating with supply/demand gap.
    """
    # agregar por codigo postal
    zip_agg = df.groupby("zip_code").agg(
        shops=("id", "count"),
        avg_rating=("rating", "mean"),
        avg_reviews=("review_count", "mean"),
        lat=("latitude", "mean"),
        lon=("longitude", "mean"),
        city=("city", "first"),
        total_population=("total_population", "first"),
        median_household_income=("median_household_income", "first"),
        median_age=("median_age", "first"),
        pct_asian=("pct_asian", "first"),
        pct_hispanic=("pct_hispanic", "first"),
        pct_college_educated=("pct_college_educated", "first"),
        pct_public_transit=("pct_public_transit", "first"),
        pct_young_adult=("pct_young_adult", "first"),
        avg_competitors_half=("competitors_half_mile", "mean"),
        avg_competitors_1=("competitors_1_mile", "mean"),
        avg_nearest=("nearest_competitor_miles", "mean"),
        shops_in_zip=("shops_in_zip", "first"),
        shops_per_10k=("shops_per_10k", "first"),
    ).dropna()

    # create a "hypothetical new shop" in each zip code
    # assume median price level and median review count for a new shop
    median_price = df["price_level"].median()
    median_reviews = df["review_count"].median()

    predictions = []
    for zip_code, row in zip_agg.iterrows():
        # build feature vector for a hypothetical new shop in this zip
        features = {
            "review_count": median_reviews,
            "price_level": median_price,
            "competitors_half_mile": row["avg_competitors_half"],
            "competitors_1_mile": row["avg_competitors_1"],
            "nearest_competitor_miles": row["avg_nearest"],
            "shops_in_zip": row["shops_in_zip"],
            "shops_per_10k": row["shops_per_10k"],
            "total_population": row["total_population"],
            "median_household_income": row["median_household_income"],
            "median_age": row["median_age"],
            "pct_asian": row["pct_asian"],
            "pct_hispanic": row["pct_hispanic"],
            "pct_college_educated": row["pct_college_educated"],
            "pct_public_transit": row["pct_public_transit"],
            "pct_young_adult": row["pct_young_adult"],
        }

        X_new = pd.DataFrame([features])[feature_cols]
        predicted_rating = model.predict(X_new)[0]

        # opportunity score: high predicted rating + low competition density
        supply_gap = 1 / (row["shops_per_10k"] + 0.5)
        opportunity = predicted_rating * 0.5 + supply_gap * 0.3 + (row["pct_young_adult"] / 100) * 0.2

        predictions.append({
            "zip_code": zip_code,
            "city": row["city"],
            "predicted_rating": round(predicted_rating, 2),
            "current_shops": row["shops"],
            "shops_per_10k": round(row["shops_per_10k"], 2),
            "population": int(row["total_population"]),
            "median_income": int(row["median_household_income"]),
            "pct_asian": round(row["pct_asian"], 1),
            "pct_young_adult": round(row["pct_young_adult"], 1),
            "opportunity_score": round(opportunity, 3),
            "lat": row["lat"],
            "lon": row["lon"],
        })

    opp_df = pd.DataFrame(predictions).sort_values("opportunity_score", ascending=False)
    return opp_df


def chart_top_opportunities(opp_df):
    """Bar chart of top opportunity zones."""
    top = opp_df.head(15).sort_values("opportunity_score")

    fig, ax = plt.subplots(figsize=(10, 7))

    labels = [f"{row['city']} ({row['zip_code']})" for _, row in top.iterrows()]
    scores = top["opportunity_score"].values

    cmap = mpl.colors.LinearSegmentedColormap.from_list("opp", [LYCHEE, TARO])
    norm = plt.Normalize(scores.min(), scores.max())
    colors = [cmap(norm(v)) for v in scores]

    ax.barh(labels, scores, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_xlabel("Opportunity Score")
    ax.set_title("Top 15 Zip Codes to Open a Boba Shop")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "11_top_opportunities.png"), dpi=150, facecolor=LIGHT_BG)
    plt.close()
    print("  Saved: 11_top_opportunities.png")


def map_predictions(opp_df, df):
    """Interactive map with model-predicted opportunity zones."""
    bay_area_center = [37.56, -122.05]
    m = folium.Map(location=bay_area_center, zoom_start=10, tiles="CartoDB positron")

    top20 = opp_df.head(20)

    for _, row in top20.iterrows():
        popup_text = f"""
        <div style="font-family:'Segoe UI',sans-serif; font-size:13px; color:{DARK_TEXT};">
            <b style="font-size:14px;">ZIP {row['zip_code']}</b> ({row['city']})<br><br>
            Predicted Rating: {row['predicted_rating']}<br>
            Current Shops: {row['current_shops']} ({row['shops_per_10k']} per 10k)<br>
            Population: {row['population']:,}<br>
            Median Income: ${row['median_income']:,}<br>
            % Asian: {row['pct_asian']}%<br>
            % Young Adult: {row['pct_young_adult']}%<br>
            <br><b style="color:{TARO};">Opportunity Score: {row['opportunity_score']}</b>
        </div>
        """
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=row["opportunity_score"] * 8,
            color=TARO,
            fill=True,
            fillColor=TARO,
            fillOpacity=0.4,
            popup=folium.Popup(popup_text, max_width=300),
            weight=2,
        ).add_to(m)

    # tiendas existentes como puntos pequenos
    for _, row in df.iterrows():
        if pd.notna(row["latitude"]):
            folium.CircleMarker(
                location=[row["latitude"], row["longitude"]],
                radius=1.5,
                color=STRAWBERRY,
                fill=True,
                fillColor=STRAWBERRY,
                fillOpacity=0.2,
                weight=0,
            ).add_to(m)

    legend_html = f"""
    <div style="position:fixed; bottom:30px; left:30px; z-index:1000;
         background:{LIGHT_BG}; padding:14px 18px; border-radius:12px;
         border:2px solid {BROWN_SUGAR}; font-family:'Segoe UI',sans-serif;
         font-size:13px; color:{DARK_TEXT}; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
        <b style="font-size:14px;">ML-Powered Opportunity Map</b><br><br>
        <span style="color:{TARO};">&#9679;</span> Model-predicted best locations<br>
        <span style="color:{STRAWBERRY};">&#9679;</span> Existing boba shops
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    output = os.path.join("notebooks", "04_prediction_map.html")
    m.save(output)
    print(f"  Saved: {output}")


# ============================================================
# GUARDAR RESULTADOS
# ============================================================

def save_results(results, opp_df, best_model_name):
    lines = []
    lines.append("=" * 60)
    lines.append("BOBA BAY AREA - Modeling Results")
    lines.append("=" * 60)

    for name, res in results.items():
        marker = " ** BEST **" if name == best_model_name else ""
        lines.append(f"\n{name}{marker}:")
        lines.append(f"  RMSE: {res['RMSE']:.4f}")
        lines.append(f"  MAE:  {res['MAE']:.4f}")
        lines.append(f"  R2:   {res['R2']:.4f}")
        lines.append(f"  CV R2: {res['CV_R2_mean']:.4f} (+/- {res['CV_R2_std']:.4f})")

    lines.append(f"\n\n{'=' * 60}")
    lines.append("TOP 15 LOCATIONS TO OPEN A BOBA SHOP")
    lines.append("=" * 60)

    for i, (_, row) in enumerate(opp_df.head(15).iterrows(), 1):
        lines.append(f"\n#{i}: {row['city']} (ZIP {row['zip_code']})")
        lines.append(f"    Predicted Rating: {row['predicted_rating']}")
        lines.append(f"    Current Shops: {row['current_shops']} ({row['shops_per_10k']} per 10k)")
        lines.append(f"    Population: {row['population']:,}")
        lines.append(f"    Median Income: ${row['median_income']:,}")
        lines.append(f"    Opportunity Score: {row['opportunity_score']}")

    summary = "\n".join(lines)
    output = os.path.join("data", "processed", "model_results.txt")
    with open(output, "w") as f:
        f.write(summary)
    print(f"\n{summary}")
    print(f"\nSaved to {output}")


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 60)
    print("BOBA BAY AREA - Predictive Modeling")
    print("=" * 60)

    # load data
    df = pd.read_csv(os.path.join("data", "processed", "boba_merged.csv"))
    df["median_household_income"] = df["median_household_income"].apply(
        lambda x: x if x > 0 else np.nan
    )

    # prepare features
    model_df, feature_cols, target = prepare_features(df)

    # train and evaluate models
    results, trained_models, X_train, X_test, y_train, y_test, scaler = \
        train_and_evaluate(model_df, feature_cols, target)

    # encontrar el mejor modelo por R2
    best_name = max(results, key=lambda k: results[k]["R2"])
    best_model = trained_models[best_name]
    print(f"\nBest model: {best_name}")

    # generate charts
    print("\nGenerating charts...")
    chart_model_comparison(results)
    chart_feature_importance(best_model, feature_cols)
    chart_predicted_vs_actual(y_test, results[best_name]["predictions"], best_name)

    # find opportunity zones using the best model
    print("\nFinding best locations to open a boba shop...")
    opp_df = find_opportunities(df, best_model, feature_cols)
    chart_top_opportunities(opp_df)

    # generate prediction map
    print("\nGenerating ML-powered opportunity map...")
    map_predictions(opp_df, df)

    # save results
    save_results(results, opp_df, best_name)

    print("\n" + "=" * 60)
    print("DONE! Check notebooks/charts/ for new charts")
    print("and notebooks/04_prediction_map.html for the ML opportunity map.")
    print("=" * 60)


if __name__ == "__main__":
    main()
