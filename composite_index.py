"""
Part 1: building the composite Safety, Mobility and Vulnerability Index (SMVI).

Paper: Uncertainty-Aware Network Screening for Road Safety Prioritization.
Sections 3.1 to 3.7 and 4.1 to 4.6.

Steps
    1. Load the Lincoln segment table and clean it
    2. Impute AADT, lane count and divided status with random forests (Table 1)
    3. Safety index: out-of-fold predicted EPDO per mile
    4. Mobility index: peak-hour volume-to-capacity percentile
    5. Social vulnerability: CDC/ATSDR SVI 2022 joined by census tract
    6. Composite: 2-additive Choquet integral with a SHAP-learned capacity (Table 3)
    7. Robustness across five weighting schemes (Tables 4 to 6)

Output
    outputs/smvi_segments.csv, read by uncertainty_screening.py (Part 2)

Usage
    python composite_index.py
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.model_selection import KFold, cross_val_score

# =============================================================================
# Settings. Paths, column names and fixed parameters live here and nowhere else.
# =============================================================================
SEED = 42

CONFIG = {
    # input files
    "segments_csv": "data/Merged_Data_Lincoln.csv",
    "svi_csv":      "data/SVI_2022_Nebraska_tract.csv",
    "out_dir":      "outputs",
    "prepared_csv": "outputs/smvi_segments.csv",

    # column names in the segment table
    "id_col":       "OBJECTID",
    "tract_id_col": "GEOID",
    "crash_count":  "COUNT_K_original_crash_key_1",
    "fatalities":   "SUM_GI_numberof_fatalities_1",
    "injuries":     "SUM_GI_numberof_non_fatally_injured_1",
    "epdo":         "SUM_EPDO_score",
    "length_mi":    "LENGTH_MI",
    "aadt":         "ADT_FromADTdata",
    "lanes":        "LaneNumber_FromADTdata",
    "divided":      "Divided_FromADTdata",
    "speed":        "SPEEDLIM",
    "rtype":        "TYPE",
    "truck":        "ltuTruckRt",
    "major":        "fMajorRoad",
    "nfsc":         "eNFSC",
    "drive_actual": "DrivePubli",
    "drive_posted": "DrivePoste",
    "population":   "DP05_0001E",
    "land_area":    "ALAND",

    # modeling
    "outlier_cap_q":  0.99,   # per-mile outcomes capped at this quantile
    "skill_gate_auc": 0.50,   # supervising classifier must beat chance (Section 3.6)
    "shap_sample_n":  500,
    "top_share":      0.10,   # "top decile" used in the robustness checks

    # mobility index (Section 3.4)
    "k_factor": 0.09,         # peak-hour share of AADT
    "d_factor": 0.55,         # directional split
}

# Through lanes per direction and capacity per lane (veh/h/ln, NCHRP 387) by TYPE.
THRU_LANES = {10: 2, 20: 2, 40: 2, 50: 1, 60: 1, 70: 1, 80: 1}
LANE_CAP = {10: 2000, 20: 1800, 40: 750, 50: 700, 60: 550, 70: 550, 80: 550}
FALLBACK_LANES, FALLBACK_CAP = 1, 700          # TYPE 0, 30 and 90

TYPE_NAMES = {10: "Interstate", 20: "Expressway", 40: "Major arterial",
              50: "Minor arterial", 60: "Local street", 70: "Local, other",
              80: "Access road"}

COMPONENTS = ["Safety_Score", "Mobility_Score", "SVI_Score"]


# =============================================================================
# 1. Load and clean (Section 3.1)
# =============================================================================
def load_and_clean(cfg=CONFIG):
    """
    A segment with no joined crash gets zero crashes, not a missing value.
    Outcomes are per mile, capped at the 99th percentile so that very short
    segments cannot produce extreme rates. Segment length is exposure and is
    never used as a predictor.
    """
    df = pd.read_csv(cfg["segments_csv"])
    print(f"Loaded {len(df):,} segments, {df.shape[1]} columns")

    for c in (cfg["crash_count"], cfg["fatalities"], cfg["injuries"], cfg["epdo"]):
        df[c] = df[c].fillna(0)
    for c in (cfg["aadt"], cfg["lanes"], cfg["speed"], cfg["length_mi"]):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["Travel_Time_Delay"] = (
        (df[cfg["drive_actual"]] - df[cfg["drive_posted"]]).clip(lower=0).fillna(0))

    if not pd.api.types.is_numeric_dtype(df[cfg["divided"]]):
        df[cfg["divided"]] = (df[cfg["divided"]].astype("object")
                              .map({"Yes": 1, "No": 0, "Y": 1, "N": 0}))
    df[cfg["divided"]] = pd.to_numeric(df[cfg["divided"]], errors="coerce")

    df["Pop_Density"] = df[cfg["population"]] / df[cfg["land_area"]].replace(0, np.nan)
    df["Pop_Density"] = df["Pop_Density"].fillna(df["Pop_Density"].median())

    length = df[cfg["length_mi"]].replace(0, np.nan)
    outcomes = {"EPDO_per_mile":   df[cfg["epdo"]],
                "Crash_per_mile":  df[cfg["crash_count"]],
                "Injury_per_mile": df[cfg["fatalities"]] + df[cfg["injuries"]]}
    for name, numerator in outcomes.items():
        rate = (numerator / length).fillna(0)
        df[name] = rate.clip(upper=rate.quantile(cfg["outlier_cap_q"]))
    return df


# =============================================================================
# 2. Imputation of AADT, lane count and divided status (Section 3.2, Table 1)
# =============================================================================
def impute_rf(frame, target, features, cfg=CONFIG, kind="reg",
              treat_zero_missing=True):
    """
    Random-forest imputation with 5-fold cross-validation on the observed
    values. Only cross-validated performance is reported, since training fit
    flatters tree ensembles. Zeros in AADT and lane count mean "not measured".
    """
    data = frame[features + [target]].copy()
    data = pd.get_dummies(data, columns=[c for c in [cfg["rtype"]] if c in features],
                          drop_first=True)
    for c in data.columns:
        if c != target and data[c].isna().any():
            data[c] = data[c].fillna(data[c].median())

    missing = data[target].isna()
    if treat_zero_missing:
        missing |= data[target] == 0
    known, unknown = data[~missing], data[missing]

    Model = RandomForestRegressor if kind == "reg" else RandomForestClassifier
    model = Model(n_estimators=200, random_state=SEED, n_jobs=-1)
    scoring = "r2" if kind == "reg" else "accuracy"
    cv = cross_val_score(model, known.drop(columns=[target]), known[target],
                         cv=5, scoring=scoring)
    model.fit(known.drop(columns=[target]), known[target])

    imputed = frame[target].copy()
    if len(unknown):
        imputed.loc[unknown.index] = model.predict(unknown.drop(columns=[target]))
    flag = pd.Series(False, index=frame.index)
    flag.loc[unknown.index] = True

    row = {"Attribute": target, "Observed": len(known), "Imputed": len(unknown),
           "Imputed (%)": round(100 * len(unknown) / len(frame)),
           "Metric": scoring, "CV mean": cv.mean(), "CV std": cv.std()}
    return imputed, flag, row


def run_imputation(df, cfg=CONFIG):
    """Impute in the order AADT, lane count, divided status (Table 1)."""
    df = df.copy()
    if ((df[cfg["aadt"]].isna()) | (df[cfg["aadt"]] == 0)).sum() == 0:
        raise RuntimeError("AADT has no missing values. This frame looks already "
                           "imputed. Reload the raw CSV first.")

    base = [cfg["speed"], "Travel_Time_Delay", cfg["rtype"], cfg["major"],
            cfg["truck"], cfg["nfsc"], "Pop_Density"]
    rows = []

    df[cfg["aadt"]], df["aadt_imputed"], r = impute_rf(df, cfg["aadt"], base, cfg)
    rows.append(r)
    df[cfg["lanes"]], df["lanes_imputed"], r = impute_rf(
        df, cfg["lanes"], base + [cfg["aadt"]], cfg)
    rows.append(r)
    df[cfg["lanes"]] = df[cfg["lanes"]].round().clip(lower=1).astype(int)
    df[cfg["divided"]], df["divided_imputed"], r = impute_rf(
        df, cfg["divided"], base + [cfg["aadt"]], cfg, kind="clf",
        treat_zero_missing=False)
    rows.append(r)
    df[cfg["divided"]] = df[cfg["divided"]].astype(int)

    print("\nTable 1. Random-forest imputation (5-fold cross-validation)")
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    return df


# =============================================================================
# 3. Safety index (Section 3.3)
# =============================================================================
def safety_features(cfg=CONFIG):
    """The seven variables of the safety index."""
    return [cfg["aadt"], cfg["speed"], cfg["lanes"], cfg["truck"],
            cfg["divided"], cfg["rtype"], "Pop_Density"]


def design_matrix(df, cfg=CONFIG):
    return pd.get_dummies(df[safety_features(cfg)], columns=[cfg["rtype"]],
                          drop_first=True)


def out_of_fold(X, y):
    """
    Gradient-boosted trees under Poisson deviance, scored strictly out-of-fold.
    Each segment is predicted by a model trained on the other four folds, so no
    segment is scored by a model that saw its own outcome.
    """
    pred = np.full(len(y), np.nan)
    for train, test in KFold(5, shuffle=True, random_state=SEED).split(X):
        model = HistGradientBoostingRegressor(loss="poisson", random_state=SEED)
        model.fit(X.iloc[train], y.iloc[train])
        pred[test] = model.predict(X.iloc[test])
    return pred


def minmax(x):
    x = np.asarray(x, float)
    span = x.max() - x.min()
    return (x - x.min()) / (span if span else 1.0)


def build_safety_index(df, cfg=CONFIG):
    """Safety_Risk_Pred is the index. Safety_Score is the same on a 0 to 1 scale."""
    X, y = design_matrix(df, cfg), df["EPDO_per_mile"]
    df["Safety_Risk_Pred"] = out_of_fold(X, y)
    df["Safety_Score"] = minmax(df["Safety_Risk_Pred"])
    return df


# =============================================================================
# 4. Mobility index (Section 3.4)
# =============================================================================
def build_mobility_index(df, cfg=CONFIG):
    """
    No measured travel time or speed was available, so mobility is the
    peak-hour volume-to-capacity ratio, converted to a network percentile.
    Higher means a more heavily loaded segment.
    """
    capacity = df[cfg["rtype"]].map(
        lambda t: THRU_LANES.get(t, FALLBACK_LANES) * LANE_CAP.get(t, FALLBACK_CAP))
    df["VC_ratio"] = df[cfg["aadt"]] * cfg["k_factor"] * cfg["d_factor"] / capacity
    df["Mobility_Score"] = df["VC_ratio"].rank(pct=True)

    print(f"\nV/C ratio: median {df.VC_ratio.median():.2f}, "
          f"90th percentile {df.VC_ratio.quantile(.9):.2f}, "
          f"{(df.VC_ratio > 1).sum()} segments above 1.0")
    return df


# =============================================================================
# 5. Social vulnerability (Section 3.5)
# =============================================================================
def join_svi(df, cfg=CONFIG):
    """
    CDC/ATSDR SVI 2022, census tracts. Missing values are coded -999 and are
    dropped. All segments in a tract share one score. The join is checked to be
    many-to-one so that no segment is duplicated.
    """
    cols = ["FIPS", "RPL_THEMES", "RPL_THEME1", "RPL_THEME2", "RPL_THEME3", "RPL_THEME4"]
    svi = pd.read_csv(cfg["svi_csv"])[cols].replace(-999, np.nan)
    svi["FIPS"] = svi["FIPS"].astype(str).str.zfill(11)

    df["_tract"] = df[cfg["tract_id_col"]].astype(str).str.zfill(11)
    n = len(df)
    df = df.merge(svi.drop_duplicates("FIPS"), left_on="_tract", right_on="FIPS",
                  how="left", validate="many_to_one")
    assert len(df) == n, "SVI join changed the row count"

    matched = df["RPL_THEMES"].notna().mean()
    assert matched > 0.9, "Low SVI match rate. Check the tract id column."
    df["SVI_Score"] = df["RPL_THEMES"].fillna(df["RPL_THEMES"].median())
    print(f"SVI matched for {matched:.1%} of segments ({df['_tract'].nunique()} tracts)")
    return df


# =============================================================================
# 6. Composite index: 2-additive Choquet integral (Section 3.6, Table 3)
# =============================================================================
def build_capacity(phi, interactions, shrink=0.9, max_iter=200):
    """Rescale interactions until phi_k - 0.5 * sum_l |I_kl| >= 0 for every k."""
    phi = np.asarray(phi, float)
    I = np.asarray(interactions, float).copy()
    total = np.abs(np.triu(I, 1)).sum()
    if total > 0:
        I = I / total * min(0.5, total)
    for _ in range(max_iter):
        if (phi - 0.5 * np.abs(I).sum(axis=1) >= -1e-12).all():
            break
        I *= shrink
    return phi, I


def choquet(X, phi, I):
    """Equation 3: closed form of the 2-additive Choquet integral."""
    X = np.asarray(X, float)
    out = X @ (phi - 0.5 * np.abs(I).sum(axis=1))
    for k in range(X.shape[1]):
        for l in range(k + 1, X.shape[1]):
            if I[k, l] > 0:
                out += I[k, l] * np.minimum(X[:, k], X[:, l])
            elif I[k, l] < 0:
                out += -I[k, l] * np.maximum(X[:, k], X[:, l])
    return out


def build_composite(df, cfg=CONFIG):
    """
    A gradient-boosted classifier predicts whether a segment had any injury or
    fatal crash from the three component scores. Its SHAP main effects give the
    weights phi and its SHAP interaction values give the interactions I.

    Skill gate: the learned capacity is used only if the classifier's 5-fold
    cross-validated AUC is above 0.5. Otherwise the composite is equal weights.
    """
    import shap

    X = df[COMPONENTS]
    y = ((df[cfg["fatalities"]] + df[cfg["injuries"]]) > 0).astype(int)
    clf = HistGradientBoostingClassifier(random_state=SEED)
    auc = cross_val_score(clf, X, y, cv=5, scoring="roc_auc")
    print(f"\nInjury-crash rate {y.mean():.1%}, supervisor AUC {auc.mean():.3f} "
          f"+/- {auc.std():.3f}")

    if auc.mean() > cfg["skill_gate_auc"]:
        clf.fit(X, y)
        explainer = shap.TreeExplainer(clf)
        sample = X.sample(n=min(cfg["shap_sample_n"], len(X)), random_state=SEED)
        values = np.asarray(explainer.shap_values(sample))
        inter = np.asarray(explainer.shap_interaction_values(sample))
        if values.ndim == 3:
            values = values[..., 1]
        if inter.ndim == 4:
            inter = inter[..., 1]

        phi = np.abs(values).mean(axis=0)
        phi = phi / phi.sum()
        I = inter.mean(axis=0)
        np.fill_diagonal(I, 0.0)
        I = I + I.T
        phi, I = build_capacity(phi, I)
    else:
        print("Supervisor below the skill gate. Using equal weights.")
        phi = np.full(3, 1 / 3)
        I = np.zeros((3, 3))

    df["SMVI_Choquet"] = minmax(choquet(X.values, phi, I))

    print("\nTable 3. Learned Choquet capacity")
    table = pd.DataFrame(I, index=COMPONENTS, columns=COMPONENTS)
    table.insert(0, "Weight", phi)
    print(table.round(3).to_string())
    return df, phi


# =============================================================================
# 7. Robustness across weighting schemes (Section 3.7, Tables 4 to 6)
# =============================================================================
def entropy_weights(X):
    P = np.asarray(X, float) + 1e-12
    P = P / P.sum(axis=0)
    d = 1 + (P * np.log(P)).sum(axis=0) / np.log(len(P))
    return d / d.sum()


def critic_weights(X):
    X = np.asarray(X, float)
    c = X.std(axis=0, ddof=1) * (1 - np.nan_to_num(np.corrcoef(X, rowvar=False))).sum(axis=0)
    return c / c.sum()


def robustness(df, phi, cfg=CONFIG):
    """
    Recompute the composite under four other schemes. Reports the Spearman
    matrix, each segment's rank range across schemes, the robust priority set
    (top decile under all five schemes) and an observed-AADT-only check.
    """
    X = df[COMPONENTS].values
    schemes = pd.DataFrame({
        "Choquet":      df["SMVI_Choquet"].values,
        "SHAP sum":     X @ phi,
        "Entropy sum":  X @ entropy_weights(X),
        "CRITIC sum":   X @ critic_weights(X),
        "Equal sum":    X.mean(axis=1)}, index=df.index)
    ranks = schemes.rank(ascending=False)

    df["SMVI_median_rank"] = ranks.median(axis=1)
    df["SMVI_rank_range"] = ranks.max(axis=1) - ranks.min(axis=1)
    cutoff = cfg["top_share"] * len(df)
    df["robust_priority"] = (ranks <= cutoff).all(axis=1)

    print("\nTable 4. Spearman correlation between weighting schemes")
    print(schemes.corr(method="spearman").round(3).to_string())

    top = ranks["Choquet"] <= cutoff
    stable = (df.loc[top, "SMVI_rank_range"] < 0.05 * len(df)).mean()
    print("\nTable 5. Rank stability across the five schemes")
    print(f"  Median rank range: {df.SMVI_rank_range.median():.0f} positions "
          f"({df.SMVI_rank_range.median() / len(df):.1%} of network)")
    print(f"  Top-decile segments stable within 5% of network: {stable:.0%}")
    print(f"  Robust priority set: {int(df.robust_priority.sum())} segments, "
          f"{df.loc[df.robust_priority, cfg['length_mi']].sum():.1f} miles")

    observed = ~df["aadt_imputed"]
    rows = {name: (spearmanr(schemes["Choquet"], schemes[name]).statistic,
                   spearmanr(schemes.loc[observed, "Choquet"],
                             schemes.loc[observed, name]).statistic)
            for name in schemes.columns[1:]}
    print(f"\nTable 6. Spearman with Choquet, full network vs "
          f"{int(observed.sum()):,} observed-AADT segments")
    print(pd.DataFrame(rows, index=["Full network", "Observed AADT only"]).T.round(3))
    return df


# =============================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description="Part 1: build the composite SMVI.")
    ap.add_argument("--segments", default=CONFIG["segments_csv"])
    ap.add_argument("--svi", default=CONFIG["svi_csv"])
    ap.add_argument("--out", default=CONFIG["prepared_csv"])
    args = ap.parse_args(argv)

    cfg = dict(CONFIG, segments_csv=args.segments, svi_csv=args.svi,
               prepared_csv=args.out)
    np.random.seed(SEED)

    df = load_and_clean(cfg)
    df = run_imputation(df, cfg)
    df = build_safety_index(df, cfg)
    df = build_mobility_index(df, cfg)
    df = join_svi(df, cfg)
    df, phi = build_composite(df, cfg)
    df = robustness(df, phi, cfg)

    os.makedirs(os.path.dirname(cfg["prepared_csv"]) or ".", exist_ok=True)
    df.to_csv(cfg["prepared_csv"], index=False)
    print(f"\nWrote {cfg['prepared_csv']}  ({len(df):,} rows)")


if __name__ == "__main__":
    main()
