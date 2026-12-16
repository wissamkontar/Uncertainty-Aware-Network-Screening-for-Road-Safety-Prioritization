"""
Part 2: uncertainty-aware network screening and the distributional audit.

Paper: Uncertainty-Aware Network Screening for Road Safety Prioritization.
Sections 3.3, 3.8 and 4.2, 4.7 to 4.10.

Steps
    1. Validate the safety index: R2, Spearman, hit rate, noise ceiling (Section 4.2)
    2. Split conformal intervals, Mondrian by road type, and the three tiers (Table 7)
    3. Profile the tiers on observed crash outcomes (Tables 8 and 9)
    4. Benchmark against Highway Safety Manual empirical Bayes (Section 4.8)
    5. Concentration index and the audit of the screening rule (Table 10, Figure 7)
    6. Export segment and tract tables for ArcGIS Pro
    Optional: --compare-models reproduces the model comparison of Table 2 (slow)

Input
    outputs/smvi_segments.csv written by composite_index.py (Part 1).
    If it is missing, Part 1 is run first.

Usage
    python uncertainty_screening.py
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import spearmanr
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.model_selection import GridSearchCV, KFold, train_test_split

from composite_index import (CONFIG, SEED, TYPE_NAMES, design_matrix, main as run_part1)

# Settings specific to this part. Everything else is shared with Part 1.
ALPHA = 0.10               # 90 percent prediction intervals
SCREEN_QUANTILE = 0.90     # screening threshold on predicted risk
CAL_FRACTION = 0.25        # share of segments held out for calibration
MIN_CAL_PER_TYPE = 50      # Mondrian: calibration segments needed per road type
NOISE_REPLICATES = 20      # simulated years for the noise ceiling
N_BOOTSTRAP = 1000         # tract resamples for the concentration index

TIERS = ["tier_1", "tier_2", "tier_3"]
TIER_LABEL = {"tier_1": "Tier 1 (high priority)",
              "tier_2": "Tier 2 (uncertain)",
              "tier_3": "Tier 3 (low priority)"}
SVI_TIERS = ["low", "mid", "high"]


# =============================================================================
# 1. Validate the safety index (Section 4.2)
# =============================================================================
def validation_metrics(pred, obs, q=SCREEN_QUANTILE):
    """R2 for completeness, Spearman and top-decile hit rate as the main measures."""
    r2 = 1 - ((obs - pred) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()
    rho = spearmanr(pred, obs).statistic
    worst_obs = obs >= np.quantile(obs, q)
    hit = ((pred >= np.quantile(pred, q)) & worst_obs).sum() / worst_obs.sum()
    return r2, rho, hit


def noise_ceiling(df, cfg=CONFIG, replicates=NOISE_REPLICATES):
    """
    The R2 a perfect model would reach against a single year of crashes.
    Predicted rates are treated as the true rates, a one-year outcome is drawn
    from a Poisson with mean equal to rate times length, and R2 is computed
    between the predicted rates and the simulated outcomes.
    """
    rate = np.maximum(df["Safety_Risk_Pred"].values, 1e-9)
    length = df[cfg["length_mi"]].replace(0, np.nan)
    length = length.fillna(length.median()).values
    rng = np.random.default_rng(SEED)

    r2 = []
    for _ in range(replicates):
        sim = rng.poisson(rate * length) / length
        r2.append(1 - ((sim - rate) ** 2).sum() / ((sim - sim.mean()) ** 2).sum())
    return float(np.mean(r2))


def validate_safety_index(df, cfg=CONFIG):
    obs = df["EPDO_per_mile"]
    r2, rho, hit = validation_metrics(df["Safety_Risk_Pred"].values, obs)
    ceiling = noise_ceiling(df, cfg)

    print("\nSafety index validation (out-of-fold)")
    print(f"  R2 = {r2:.2f}, Spearman rho = {rho:.2f}, "
          f"top-decile hit rate = {hit:.0%} ({hit / 0.10:.1f}x the 10% chance baseline)")
    print(f"  Noise ceiling R2 = {ceiling:.2f}, "
          f"so the model captures {r2 / ceiling:.0%} of the learnable variance")
    return {"r2": r2, "rho": rho, "hit": hit, "ceiling": ceiling}


def compare_models(df, cfg=CONFIG):
    """
    Table 2. Nine specifications on the same seven features, scored out-of-fold
    with the same five folds. Slow, because of the tuned gradient boosting grid.

    The negative binomial GLM, the Poisson random forest and the tuned gradient
    boosting come from the original notebook. The squared-error random forest,
    XGBoost, LightGBM, hurdle model and rank ensemble were not in the notebook,
    so their settings here are defaults and may need to be matched to the run
    that produced the paper's table.
    """
    import statsmodels.api as sm

    X, y = design_matrix(df, cfg), df["EPDO_per_mile"]
    hgb = lambda: HistGradientBoostingRegressor(loss="poisson", random_state=SEED)

    def nb_glm(Xtr, ytr, Xte):                       # EPDO rounded to integer counts
        fit = sm.GLM(np.round(ytr).astype(int),
                     sm.add_constant(Xtr.astype(float), has_constant="add"),
                     family=sm.families.NegativeBinomial(alpha=1.0)).fit()
        return np.clip(fit.predict(sm.add_constant(Xte.astype(float),
                                                   has_constant="add")), 0, None)

    def rf_squared(Xtr, ytr, Xte):
        return RandomForestRegressor(n_estimators=300, random_state=SEED,
                                     n_jobs=-1).fit(Xtr, ytr).predict(Xte)

    def rf_poisson(Xtr, ytr, Xte):
        return RandomForestRegressor(n_estimators=300, criterion="poisson",
                                     random_state=SEED, n_jobs=-1
                                     ).fit(Xtr, np.maximum(ytr, 0)).predict(Xte)

    def hgb_poisson(Xtr, ytr, Xte):
        return hgb().fit(Xtr, ytr).predict(Xte)

    def hgb_tuned(Xtr, ytr, Xte):                    # 3-fold inner grid search
        grid = {"max_iter": [100, 300, 500], "learning_rate": [0.05, 0.1],
                "max_leaf_nodes": [31, 63]}
        search = GridSearchCV(hgb(), grid, cv=3, n_jobs=-1,
                              scoring="neg_mean_poisson_deviance")
        return search.fit(Xtr, ytr).predict(Xte)

    def xgboost_tweedie(Xtr, ytr, Xte):
        from xgboost import XGBRegressor
        return XGBRegressor(objective="reg:tweedie", n_estimators=300, n_jobs=-1,
                            random_state=SEED, verbosity=0).fit(Xtr, ytr).predict(Xte)

    def lightgbm_tweedie(Xtr, ytr, Xte):
        from lightgbm import LGBMRegressor
        return LGBMRegressor(objective="tweedie", n_estimators=300, n_jobs=-1,
                             random_state=SEED, verbose=-1).fit(Xtr, ytr).predict(Xte)

    def hurdle(Xtr, ytr, Xte):                       # P(crash) times severity if a crash
        occurs = HistGradientBoostingClassifier(random_state=SEED).fit(Xtr, ytr > 0)
        positive = ytr > 0
        severity = hgb().fit(Xtr[positive], ytr[positive])
        return occurs.predict_proba(Xte)[:, 1] * severity.predict(Xte)

    models = {"Negative binomial GLM (classical SPF)": nb_glm,
              "Random forest, squared error": rf_squared,
              "Random forest, Poisson criterion": rf_poisson,
              "Gradient boosting, Poisson (production)": hgb_poisson,
              "Gradient boosting, Poisson, tuned": hgb_tuned,
              "XGBoost, Tweedie loss": xgboost_tweedie,
              "LightGBM, Tweedie loss": lightgbm_tweedie,
              "Hurdle (occurrence x severity)": hurdle}

    folds = list(KFold(5, shuffle=True, random_state=SEED).split(X))
    predictions, rows = {}, []
    for name, fit_predict in models.items():
        pred = np.full(len(y), np.nan)
        try:
            for train, test in folds:
                pred[test] = fit_predict(X.iloc[train], y.iloc[train], X.iloc[test])
        except ImportError as err:
            print(f"  skipping {name}: {err}")
            continue
        predictions[name] = pred
        r2, rho, hit = validation_metrics(pred, y)
        rows.append({"Specification": name, "OOF R2": r2, "Spearman": rho, "Hit @ top 10%": hit})

    # Rank ensemble of three diverse models: Poisson gradient boosting, Poisson
    # random forest and the negative binomial GLM. R2 is not defined for ranks.
    trio = ["Gradient boosting, Poisson (production)", "Random forest, Poisson criterion",
            "Negative binomial GLM (classical SPF)"]
    blend = np.mean([pd.Series(predictions[m]).rank() for m in trio], axis=0)
    _, rho, hit = validation_metrics(blend, y)
    rows.append({"Specification": "Rank ensemble of three", "OOF R2": np.nan,
                 "Spearman": rho, "Hit @ top 10%": hit})

    print("\nTable 2. Safety model comparison (5-fold out-of-fold)")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


# =============================================================================
# 2. Conformal intervals and the three tiers (Section 3.3 and 3.8, Table 7)
# =============================================================================
def conformal_halfwidth(residuals, alpha=ALPHA):
    """Finite-sample split-conformal quantile of the absolute residuals."""
    n = len(residuals)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return np.quantile(residuals, level, method="higher")


def mondrian_screening(df, cfg=CONFIG):
    """
    Hold out 25 percent of segments for calibration and collect absolute errors
    of a model trained on the rest. The half-width is computed separately for
    every road type with at least 50 calibration segments, so the coverage
    guarantee holds within each type. Other types share one network-wide width.

    Tier 1: whole interval above the threshold (the 90th percentile of predicted risk)
    Tier 3: whole interval below it
    Tier 2: the interval straddles it
    """
    X, y = design_matrix(df, cfg), df["EPDO_per_mile"]
    X_train, X_cal, y_train, y_cal = train_test_split(
        X, y, test_size=CAL_FRACTION, random_state=SEED)
    model = HistGradientBoostingRegressor(loss="poisson", random_state=SEED)
    model.fit(X_train, y_train)
    resid = (y_cal - model.predict(X_cal)).abs()

    road_type = df.loc[X_cal.index, cfg["rtype"]]
    q_by_type = {t: conformal_halfwidth(resid[road_type == t])
                 for t, n in road_type.value_counts().items() if n >= MIN_CAL_PER_TYPE}
    q_global = conformal_halfwidth(resid)

    df["q_seg"] = df[cfg["rtype"]].map(q_by_type).fillna(q_global)
    df["Safety_Pred_Lo"] = np.clip(df["Safety_Risk_Pred"] - df["q_seg"], 0, None)
    df["Safety_Pred_Hi"] = df["Safety_Risk_Pred"] + df["q_seg"]

    threshold = np.quantile(df["Safety_Risk_Pred"], SCREEN_QUANTILE)
    df["screen_class"] = np.select(
        [df["Safety_Pred_Lo"] >= threshold, df["Safety_Pred_Hi"] < threshold],
        ["tier_1", "tier_3"], default="tier_2")
    df["ScreenClass"] = df["screen_class"].map(TIER_LABEL)

    # Table 7a
    counts = road_type.value_counts().sort_index()
    covered = resid <= road_type.map(q_by_type).fillna(q_global)
    table_a = pd.DataFrame({
        "Calibration n": counts,
        "Own width": [t in q_by_type for t in counts.index],
        "Half-width (EPDO/mi)": [q_by_type.get(t, q_global) for t in counts.index],
        "Coverage": covered.groupby(road_type).mean()})
    table_a.index = [TYPE_NAMES.get(t, f"Type {t}") for t in table_a.index]

    # Table 7b
    table_b = (df.groupby("screen_class")
                 .agg(Segments=("screen_class", "size"),
                      Miles=(cfg["length_mi"], "sum"))
                 .reindex(TIERS))
    table_b["% of miles"] = 100 * table_b["Miles"] / table_b["Miles"].sum()
    table_b.index = [TIER_LABEL[t] for t in TIERS]

    print(f"\nScreening threshold (90th percentile of predicted risk): "
          f"{threshold:.1f} EPDO per mile")
    print("\nTable 7a. Interval half-width and calibration coverage by road type")
    print(table_a.round(3).to_string())
    print(f"(network-wide fallback half-width = {q_global:.1f})")
    print("\nTable 7b. Screening classification")
    print(table_b.round(1).to_string())

    conventional = int((df["Safety_Risk_Pred"] >= threshold).sum())
    print(f"\nConventional top-decile screen would select {conventional:,} segments "
          f"against {int((df.screen_class == 'tier_1').sum())} Tier 1")
    return df, {"threshold": threshold, "q_by_type": q_by_type, "q_global": q_global}


# =============================================================================
# 3. Profile the tiers (Section 4.9, Tables 8 and 9)
# =============================================================================
def profile_tiers(df, cfg=CONFIG):
    d = df.assign(injury_fatal=((df[cfg["fatalities"]] + df[cfg["injuries"]]) > 0),
                  type_name=df[cfg["rtype"]].map(TYPE_NAMES).fillna("Other"))
    g = d.groupby("screen_class")
    table8 = pd.DataFrame({
        "Mean crashes per segment":         g[cfg["crash_count"]].mean(),
        "Segments with injury or fatal (%)": 100 * g["injury_fatal"].mean(),
        "Mean observed EPDO per mile":      g[cfg["epdo"]].sum() / g[cfg["length_mi"]].sum(),
        "Mean predicted EPDO per mile":     g["Safety_Risk_Pred"].mean(),
        "Mean speed limit (mph)":           g[cfg["speed"]].mean(),
        "Mean lane count":                  g[cfg["lanes"]].mean(),
        "Mean AADT":                        g[cfg["aadt"]].mean()}).reindex(TIERS)
    table8.index = [TIER_LABEL[t] for t in TIERS]

    table9 = (pd.crosstab(d["type_name"], d["screen_class"], normalize="columns") * 100)
    table9 = table9.reindex(columns=TIERS)
    table9.columns = [TIER_LABEL[t] for t in TIERS]
    table9.index.name = None

    print("\nTable 8. Profile of the screening classes")
    print(table8.round(2).T.to_string())
    print("\nTable 9. Road type composition of each class (% of class)")
    print(table9.round(1).to_string())


# =============================================================================
# 4. Empirical Bayes benchmark (Section 4.8)
# =============================================================================
def empirical_bayes_benchmark(df, cfg=CONFIG):
    """
    Highway Safety Manual style screen. A negative binomial safety performance
    function is fitted to crash counts with log length as offset, and its
    estimate is blended with each segment's own count. Two EB screens are
    compared with the conformal Tier 1 set: the point estimate in the top decile
    and a 90 percent credible interval entirely above the threshold.
    """
    import statsmodels.api as sm

    counts = df[cfg["crash_count"]].astype(float).values
    length = df[cfg["length_mi"]].replace(0, np.nan)
    length = np.log(length.fillna(length.median()).values)

    X = pd.get_dummies(
        df[[cfg["rtype"]]].assign(ln_aadt=np.log(df[cfg["aadt"]].clip(lower=1))),
        columns=[cfg["rtype"]], drop_first=True)
    X = sm.add_constant(X.astype(float))
    mu = np.asarray(sm.GLM(counts, X, family=sm.families.Poisson(),
                           offset=length).fit().predict(X, offset=length))

    def nll(a):                              # negative binomial dispersion by 1-D MLE
        a = max(a, 1e-8)
        r = 1 / a
        return -(gammaln(counts + r) - gammaln(r) - gammaln(counts + 1)
                 + r * np.log(r / (r + mu)) + counts * np.log(mu / (r + mu))).sum()
    alpha_nb = minimize_scalar(nll, bounds=(1e-4, 100), method="bounded").x

    w = 1 / (1 + alpha_nb * mu)
    eb = w * mu + (1 - w) * counts                          # EB expected crashes
    shape, rate = 1 / alpha_nb + counts, 1 / (alpha_nb * mu) + 1
    lower = stats.gamma.ppf(ALPHA / 2, shape, scale=1 / rate)
    threshold = np.quantile(eb, SCREEN_QUANTILE)

    eb_point = eb >= threshold
    eb_interval = lower >= threshold
    tier1 = (df["screen_class"] == "tier_1").values

    def jaccard(a, b):
        return (a & b).sum() / (a | b).sum()

    print("\nEmpirical Bayes benchmark")
    print(f"  Conformal Tier 1: {tier1.sum()}   EB top decile: {eb_point.sum()}   "
          f"EB interval Tier 1: {eb_interval.sum()}")
    print(f"  Tier 1 also flagged by EB top decile:  {(tier1 & eb_point).sum()} "
          f"({(tier1 & eb_point).sum() / tier1.sum():.0%})")
    print(f"  Tier 1 also flagged by EB interval:    {(tier1 & eb_interval).sum()} "
          f"({(tier1 & eb_interval).sum() / tier1.sum():.0%})")
    print(f"  Jaccard, EB interval vs conformal: {jaccard(eb_interval, tier1):.3f}   "
          f"EB top decile vs conformal: {jaccard(eb_point, tier1):.3f}")


# =============================================================================
# 5. Distributional audit (Section 3.8 and 4.10, Table 10, Figure 7)
# =============================================================================
def concentration_index(svi, burden, weight):
    """Tracts ranked least to most vulnerable. Positive means burden is
    concentrated in more vulnerable tracts, zero means proportional."""
    order = np.argsort(np.asarray(svi), kind="mergesort")
    w = np.asarray(weight)[order]
    w = w / w.sum()
    y = np.asarray(burden)[order]
    mean = np.average(y, weights=w)
    rank = np.cumsum(w) - 0.5 * w
    return 2 * np.average((y - mean) * (rank - np.average(rank, weights=w)),
                          weights=w) / mean


def concentration_curve(svi, burden, weight):
    order = np.argsort(np.asarray(svi), kind="mergesort")
    x, y = np.cumsum(np.asarray(weight)[order]), np.cumsum(np.asarray(burden)[order])
    return np.r_[0, x / x[-1]], np.r_[0, y / y[-1]]


def distributional_audit(df, cfg=CONFIG):
    df["pred_burden"] = df["Safety_Risk_Pred"] * df[cfg["length_mi"]]
    df["obs_burden"] = df[cfg["epdo"]]

    tract = (df.groupby("_tract")
               .agg(svi=("SVI_Score", "first"), miles=(cfg["length_mi"], "sum"),
                    pred_burden=("pred_burden", "sum"), obs_burden=("obs_burden", "sum"))
               .dropna(subset=["svi"]))

    rng = np.random.default_rng(SEED)
    results = {}
    print(f"\nConcentration index across {len(tract)} tracts")
    for col, label in [("obs_burden", "Observed"), ("pred_burden", "Predicted")]:
        ci = concentration_index(tract.svi, tract[col], tract.miles)
        draws = [concentration_index(s.svi, s[col], s.miles)
                 for s in (tract.sample(len(tract), replace=True,
                                        random_state=int(rng.integers(1e9)))
                           for _ in range(N_BOOTSTRAP))]
        lo, hi = np.percentile(draws, [2.5, 97.5])
        results[col] = ci
        print(f"  {label}: {ci:+.3f}  (95% CI {lo:+.3f} to {hi:+.3f})")

    # Table 10: attention (share of screened miles) against burden share by SVI tier
    cut = df["SVI_Score"].quantile([1 / 3, 2 / 3])
    df["svi_tier"] = pd.cut(df["SVI_Score"], [-np.inf, cut.iloc[0], cut.iloc[1], np.inf],
                            labels=SVI_TIERS)
    by_tier = lambda d, col: d.groupby("svi_tier", observed=True)[col].sum()
    miles, burden = cfg["length_mi"], "obs_burden"

    table10 = pd.DataFrame({
        "Network miles share": by_tier(df, miles) / df[miles].sum(),
        "Observed burden share": by_tier(df, burden) / df[burden].sum()})
    rules = {"Top-decile": df["Safety_Risk_Pred"] >= np.quantile(
                 df["Safety_Risk_Pred"], SCREEN_QUANTILE),
             "Conformal Tier 1": df["screen_class"] == "tier_1"}
    for name, mask in rules.items():
        share = by_tier(df[mask], miles) / df.loc[mask, miles].sum()
        table10[f"{name} (n={int(mask.sum())}) share"] = share
        table10[f"{name} attention / burden"] = share / table10["Observed burden share"]

    print("\nTable 10. Audit of the screening decision under two rules")
    print(table10.reindex(SVI_TIERS).T.round(3).to_string())
    return df, tract, results


# =============================================================================
# 6. Figures (Figures 4, 5 and 7) and ArcGIS exports
# =============================================================================
def make_figures(df, tract, ci, cfg=CONFIG, fig_dir="Figures"):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams.update({
        "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
        "font.size": 8, "axes.labelsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
    teal, gold = "#2a7f7f", "#c9a227"
    os.makedirs(fig_dir, exist_ok=True)

    def save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(f"{fig_dir}/{name}.{ext}")
        plt.close(fig)
        print(f"  wrote {fig_dir}/{name}")

    print("\nFigures")
    # Figure 4: observed burden by predicted-risk decile
    y = df["EPDO_per_mile"]
    lift = y.groupby(pd.qcut(df["Safety_Risk_Pred"], 10, labels=False,
                             duplicates="drop")).mean()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.bar(lift.index + 1, lift.values, color=teal)
    ax.axhline(y.mean(), ls="--", c="k", lw=1, label=f"Network mean ({y.mean():.1f})")
    ax.set(xlabel="Predicted-risk decile (1 = lowest)",
           ylabel="Mean observed EPDO per mile", xticks=range(1, 11))
    ax.legend(frameon=False)
    save(fig, "Fig4_decile_lift")

    # Figure 5: SHAP summary on the log scale
    try:
        import shap
        X, target = design_matrix(df, cfg), df["EPDO_per_mile"]
        model = HistGradientBoostingRegressor(loss="poisson", random_state=SEED)
        model.fit(X, target)
        sample = X.sample(n=min(cfg["shap_sample_n"], len(X)), random_state=SEED)
        values = shap.TreeExplainer(model).shap_values(sample)
        labels = {cfg["aadt"]: "AADT", cfg["speed"]: "Speed limit",
                  cfg["lanes"]: "Lane count", cfg["truck"]: "Truck route",
                  cfg["divided"]: "Divided roadway", "Pop_Density": "Population density",
                  **{f"{cfg['rtype']}_{k}": f"Road type: {v}" for k, v in TYPE_NAMES.items()}}
        keep = [c for c in sample.columns if c not in (f"{cfg['rtype']}_30", f"{cfg['rtype']}_90")]
        idx = [sample.columns.get_loc(c) for c in keep]
        shap.summary_plot(np.asarray(values)[:, idx],
                          sample[keep].rename(columns=lambda c: labels.get(c, c)),
                          show=False, plot_size=(7, 4.5))
        fig = plt.gcf()
        fig.axes[0].set_xlabel("SHAP value (log-scale contribution to EPDO per mile)")
        save(fig, "Fig5_shap")
    except ImportError:
        print("  shap not installed, skipping Figure 5")

    # Figure 7: concentration curves. Legend values come from the computed index.
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    for col, color, label in [("obs_burden", gold, "Observed"),
                              ("pred_burden", teal, "Predicted")]:
        x, yy = concentration_curve(tract.svi, tract[col], tract.miles)
        ax.plot(x, yy, color=color, label=f"{label} (CI = {ci[col]:+.3f})")
        if col == "obs_burden":
            ax.fill_between(x, yy, x, color=color, alpha=0.15)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Proportional")
    ax.set(xlabel="Cum. share of network miles", ylabel="Cum. share of crash burden")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "Fig7_concentration")


def export_for_gis(df, cfg=CONFIG, out_dir="outputs"):
    """Segment scores join to the street layer on OBJECTID, tracts join on GEOID."""
    os.makedirs(out_dir, exist_ok=True)
    df["TypeName"] = df[cfg["rtype"]].map(TYPE_NAMES).fillna("Other")
    cols = [cfg["id_col"], "TypeName", "ScreenClass", "Safety_Risk_Pred",
            "Safety_Pred_Lo", "Safety_Pred_Hi", "q_seg", "Safety_Score",
            "Mobility_Score", "SVI_Score", "SMVI_Choquet", "SMVI_median_rank",
            "SMVI_rank_range", "robust_priority", "obs_burden", "pred_burden",
            "aadt_imputed"]
    seg = df[[c for c in cols if c in df.columns]].copy()
    for c in ("robust_priority", "aadt_imputed"):
        seg[c] = seg[c].astype(int)                      # ArcGIS reads 0/1, not True/False
    seg.to_csv(f"{out_dir}/SMVI_segments_for_GIS.csv", index=False)

    tract = (df.groupby("_tract")
               .agg(SVI=("SVI_Score", "first"), Miles=(cfg["length_mi"], "sum"),
                    ObsBurden=("obs_burden", "sum"), PredBurden=("pred_burden", "sum"))
               .reset_index().rename(columns={"_tract": "GEOID"}))
    tract["ObsBurdenPerMi"] = tract.ObsBurden / tract.Miles
    tract["PredBurdenPerMi"] = tract.PredBurden / tract.Miles
    tract.to_csv(f"{out_dir}/SMVI_tracts_for_GIS.csv", index=False)
    print(f"\nWrote {out_dir}/SMVI_segments_for_GIS.csv and SMVI_tracts_for_GIS.csv")


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Part 2: uncertainty-aware screening.")
    ap.add_argument("--prepared", default=CONFIG["prepared_csv"],
                    help="output of composite_index.py")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--compare-models", action="store_true",
                    help="also reproduce the Table 2 model comparison (slow)")
    args = ap.parse_args()

    if not os.path.exists(args.prepared):
        print(f"{args.prepared} not found, running Part 1 first")
        run_part1([])

    np.random.seed(SEED)
    df = pd.read_csv(args.prepared, dtype={"_tract": str})

    validate_safety_index(df)
    if args.compare_models:
        compare_models(df)
    df, _ = mondrian_screening(df)
    profile_tiers(df)
    empirical_bayes_benchmark(df)
    df, tract, ci = distributional_audit(df)
    if not args.no_figures:
        make_figures(df, tract, ci)
    export_for_gis(df)


if __name__ == "__main__":
    main()
