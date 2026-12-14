# Prediction target choice and group bias in FinTech customer targeting

Code, open input data, results tables and figures for a study of how the choice of prediction target (churn risk or customer value) changes which groups of customers a FinTech provider reaches. The study uses the Global Findex 2024 survey microdata for 40,696 account holders in 85 emerging economies.

The manuscript is not part of this repository.

## Contents

| Folder | What it holds |
|---|---|
| `Code/` | Python scripts, run in numbered order from inside `Code/` |
| `Data/` | Open economy-level inputs (World Bank indicators), the variable dictionary and the list of dropped economies |
| `Results/` | Every results table as CSV |
| `Figures/` | Figures as PNG |

## Data you need to download

The individual-level survey data cannot be shared here. The World Bank Microdata Library licence does not allow redistribution, so each user downloads the files directly and places them as shown.

| File | Source | Place it in |
|---|---|---|
| `WLD_2024_FINDEX_v02_M_CSV.zip` | Global Findex Database 2025 (2024 survey wave), World Bank Microdata Library, https://doi.org/10.48529/bk9n-8r43 | `Data/Raw/` |
| `WLD_2017_FINDEX_v02_M_CSV.zip` | Global Findex Database 2017, World Bank Microdata Library, https://doi.org/10.48529/d3cf-fj47 | `Data/Raw/Findex2017/` |
| Findex 2021 microdata | Global Findex Database 2021, World Bank Microdata Library (catalog 4607) | combined with 2024 and the controls in `Data/Raw/country_controls_by_wave.csv` into `Data/Raw/findex_emerging_2021_2024_with_controls.zip` |
| `Mobile_Money_Regulatory_Index_Database_2024.xlsx` | GSMA Mobile Money Regulatory Index 2024 (free download from GSMA) | `Data/Raw/GSMA/` |
| `Berka_PKDD1999.zip` | PKDD'99 Discovery Challenge financial data (Czech bank, Berka) | `Data/Raw/Berka/` |

`common.py` reads the combined file `Data/Raw/findex_emerging_2021_2024_with_controls.zip` (one CSV with the 2021 and 2024 emerging-economy samples and the country controls, merged on `economycode` and `year`). The analysis sample is rebuilt from it by `02_measures.py`, so no cleaned microdata are needed.

## How to run

Python 3.10 or later with pandas, numpy, scipy, statsmodels, scikit-learn, lightgbm, shap and matplotlib. Run the scripts from inside `Code/` in this order. Input and output folders can be changed with the environment variables `CHURN_ROOT` and `CHURN_OUT`; by default they are this repository and its `Results/` folder.

1. `01_build_constructs.py` first-pass sample (kept for the record; superseded by 02)
2. `02_measures.py` dormancy of financial-institution accounts confirmed by fin7, observed value index, features and weights
3. `03_stages_fairness.py` out-of-fold LightGBM models (folds grouped by economy), SHAP driver ranks, fairness audit with economy-bootstrap intervals (500 draws)
4. `04_frontier.py` value-fairness frontier
5. `05_decomposition.py` access versus use, SHAP attribution and Oaxaca-Blinder decomposition of the value gap
6. `06_long_difference.py` economy-level change from 2021 to 2024
7. `07_robustness.py` seeds, weights, model families, information set, symmetric dormancy, leave-one-region-out
8. `08_figures.py` first version of the reversal figure (replaced by 14)
9. `09_bank_replication.py` partial replication on the Berka bank data
10. `10_h4_three_wave_panel.py` economy panel for 2017, 2021 and 2024
11. `11_sensitivity_h3_h4_gsma.py` budget, cut-off and revenue sensitivity; cross-economy test; GSMA regulatory index interaction
12. `12_revision_fixes.py` group-blind model, common sample, within-economy value threshold, primary versus tertiary frontier, weighted and unweighted AUC, cross-economy slope with HC1 errors, sample loss, simulation of the stylized model
13. `13_refit_bootstrap.py` bootstrap that refits the models in each of 200 economy draws
14. `14_figure_reversal_frontier.py` reversal and frontier figure
15. `15_figure_framework.py` conceptual framework figure

The main scripts (01 to 08) take about three minutes on a laptop; 13 takes longer because it refits the models 200 times.

## A note on 2021 variables

Several 2021 Findex variables keep their official 2021 meaning, which differs from the 2024 meaning in `variable_dictionary.csv`. For example, 2021 fin5 is "used a mobile phone or internet to access account" and 2021 fin7 is "has a credit card"; the 2021 activity items are fin9, fin10 and fin10b. `06_long_difference.py` uses the correct 2021 items.

## Open data in this repository

`Data/worldbank_bank_margins_2015_2024.csv` and `Data/Raw/WorldBank_margins/` come from the World Bank API (Global Financial Development Database and World Development Indicators, CC BY 4.0); see the README in that folder. `Data/Raw/country_controls_by_wave.csv` holds economy-level World Bank indicators (WDI and WGI) by survey wave.
