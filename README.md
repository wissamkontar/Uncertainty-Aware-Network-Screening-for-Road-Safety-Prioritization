# Uncertainty-Aware Network Screening for Road Safety Prioritization

Code for the paper *Uncertainty-Aware Network Screening for Road Safety Prioritization* by Omid Armantalab, William Brown, Li Zhao and Wissam Kontar, University of Nebraska-Lincoln.

The framework scores every street segment on three dimensions, which are crash risk, traffic loading and social vulnerability. It combines them into one composite index, the Safety, Mobility and Vulnerability Index (SMVI). It then screens segments with a prediction interval around each safety prediction, so every segment is placed in one of three tiers instead of a single ranked list. The paper applies it to the 15,520 street segments of Lincoln, Nebraska.

## Method

The code follows the order of the paper. It is split into two scripts.

**Part 1, building the composite index (`composite_index.py`)**

1. **Data and imputation.** AADT, lane count and divided status are observed on only about 16 to 18 percent of segments. They are imputed with random forests in that order, and only cross-validated accuracy is reported.
2. **Safety index.** Predicted EPDO per mile from a gradient-boosted model with Poisson loss, using seven roadway variables. Every segment is scored out-of-fold, so no segment is judged by a model that saw its own crash record.
3. **Mobility index.** Peak-hour volume divided by a capacity set by road type (NCHRP 387), converted to a network percentile.
4. **Vulnerability.** The CDC/ATSDR Social Vulnerability Index 2022, joined by census tract.
5. **Composite.** A 2-additive Choquet integral. A classifier predicts injury or fatal crashes from the three scores, and its SHAP values give the weights and the pairwise interactions. If the classifier is no better than chance, the composite falls back to equal weights.
6. **Robustness.** The composite is recomputed under SHAP-weighted, entropy, CRITIC and equal weights. The script reports rank agreement, rank range per segment, and a robust priority set that stays in the top decile under all five schemes.

**Part 2, uncertainty-aware screening (`uncertainty_screening.py`)**

1. **Validation of the safety index.** R², Spearman correlation, top-decile hit rate, and a simulated noise ceiling that shows how much of the outcome a perfect model could explain from one year of crashes. The optional `--compare-models` flag also reproduces the comparison of nine model specifications.
2. **Conformal screening.** Split conformal prediction gives each prediction a 90 percent interval. The interval width is calibrated separately for each road type (the Mondrian form). A segment is Tier 1 if its whole interval is above the screening threshold, Tier 3 if it is entirely below, and Tier 2 if it crosses the threshold.
3. **Profile of the tiers.** The tiers are checked against observed crashes, roadway characteristics and road type.
4. **Benchmark.** The Tier 1 set is compared with the Highway Safety Manual empirical Bayes screen.
5. **Distributional audit.** A concentration index shows whether crash burden sits in more vulnerable tracts. An audit of the screening rule shows whether attention matches the burden each vulnerability tier carries.

Screening uses the safety index and not the composite. Conformal prediction needs an observed outcome to calibrate against, and the safety index has one while the composite does not.

## Repository files

| File | Contents |
| --- | --- |
| `composite_index.py` | Part 1. Cleaning, imputation, safety, mobility and vulnerability scores, the Choquet composite and the robustness checks. Also holds the shared settings. |
| `uncertainty_screening.py` | Part 2. Safety validation, conformal tiers, tier profiles, empirical Bayes benchmark, distributional audit, figures and ArcGIS exports. |
| `requirements.txt` | Python packages. |

## Where each paper result comes from

| Paper | Printed or written by |
| --- | --- |
| Table 1, imputation | `composite_index.py` |
| Table 3, learned weights and interactions | `composite_index.py` |
| Tables 4 to 6, robustness | `composite_index.py` |
| Section 4.2, safety metrics and noise ceiling | `uncertainty_screening.py` |
| Table 2, model comparison | `uncertainty_screening.py --compare-models` |
| Table 7, interval widths and tiers | `uncertainty_screening.py` |
| Tables 8 and 9, tier profiles | `uncertainty_screening.py` |
| Section 4.8, empirical Bayes benchmark | `uncertainty_screening.py` |
| Table 10, concentration index | `uncertainty_screening.py` |
| Figures 4, 5 and 7 | `uncertainty_screening.py`, saved to `Figures/` |

The maps in Figures 2 and 6 were made in ArcGIS Pro from the exported files described below.

## Data

The input data are not included in this repository.

* **Segment table.** `data/Merged_Data_Lincoln.csv` has one row per street segment from the City of Lincoln open data portal. It carries road type, speed limit, truck route, AADT, lane count, divided status, tract population and land area, tract identifier, and the 2022 police-reported crashes joined to each segment.
* **Social vulnerability.** `data/SVI_2022_Nebraska_tract.csv` is the 2022 Nebraska census tract file from the CDC/ATSDR Social Vulnerability Index page. Missing values are coded as -999 and are dropped.

Paths and column names are set in the `CONFIG` block at the top of `composite_index.py`.

## Installation and reproduction

Python 3.10 or newer.

```bash
git clone https://github.com/wissamkontar/Uncertainty-Aware-Network-Screening-for-Road-Safety-Prioritization.git
cd Uncertainty-Aware-Network-Screening-for-Road-Safety-Prioritization
pip install -r requirements.txt
```

Put the two data files in `data/`, then run the scripts in order.

```bash
python composite_index.py
python uncertainty_screening.py
```

`uncertainty_screening.py` reads the file written by the first script. If that file is missing, it runs Part 1 first.

The model comparison in Table 2 refits nine models and is slow, so it only runs on request.

```bash
python uncertainty_screening.py --compare-models
```

## Outputs

| File | Contents |
| --- | --- |
| `outputs/smvi_segments.csv` | Every segment with its imputed fields, component scores, composite and rank statistics. Read by Part 2. |
| `outputs/SMVI_segments_for_GIS.csv` | Segment scores and tiers, joined to the street layer on `OBJECTID`. |
| `outputs/SMVI_tracts_for_GIS.csv` | Tract vulnerability and crash burden, joined on `GEOID`. |
| `Figures/Fig4_decile_lift`, `Fig5_shap`, `Fig7_concentration` | PDF and 300 dpi PNG. |

## Default settings

| Setting | Value |
| --- | --- |
| Random seed | 42 |
| Per-mile outcome cap | 99th percentile |
| Cross-validation | 5-fold, shuffled |
| Imputation model | Random forest, 200 trees |
| Safety model | Gradient boosting with Poisson loss |
| Peak-hour factor and directional split | 0.09 and 0.55 |
| Skill gate for the learned weights | Cross-validated AUC above 0.5 |
| SHAP sample | 500 segments |
| Prediction interval coverage | 90 percent (alpha = 0.10) |
| Calibration share | 25 percent of segments |
| Minimum calibration segments per road type | 50 |
| Screening threshold | 90th percentile of predicted risk |
| Noise ceiling replicates | 20 |
| Bootstrap resamples of tracts | 1,000 |

Road types with fewer than 50 calibration segments share one network-wide interval width.

## Reproducibility

The seed is fixed at 42 everywhere a seed is needed. This covers the cross-validation folds, the calibration split, the imputation forests, the SHAP sample and the bootstrap. Each script prints its tables, so every number in the paper traces back to one run. Re-run both scripts from the start after any change to the data or settings, because a partial re-run can leave old numbers in the output files.

Only one year of crash data is used. With more years, divide each segment's crash burden by the number of years and run the same code.

## Funding

The U.S. Department of Transportation supported this research through the University of Nebraska-Lincoln Mid-America Transportation Center (MATC), contract number 69A3552348307. The findings and opinions are those of the authors and do not reflect the views of the sponsor.

## Contact

Wissam Kontar, University of Nebraska-Lincoln, is the corresponding author. See the manuscript for contact details.
