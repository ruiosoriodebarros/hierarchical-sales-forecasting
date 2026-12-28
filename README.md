# Hierarchical Sales Forecasting

Six-month sales forecasts that add up at every level of the organisation, from 134 subsegments to the company total.

This was a university case study (Business Cases 2025-2026, Group AH) with an industry partner, called "Company A" here for confidentiality.

## The problem

Company A forecasts monthly Orders and Revenue for each part of the business separately, so the detailed forecasts don't sum to the totals and different teams see different numbers.

The goal was to forecast months 43 to 48 from 42 months of history, and to make the numbers agree across the whole hierarchy:

**Company total → 4 business units → 24 segments → 134 subsegments**

## Approach

1. **Prepare the data.** Build a complete monthly panel, classify sparse series and clean 77 macroeconomic indicators from 8 countries.
2. **Create features.** Lags, rolling means and momentum for sales, plus 8 selected macro indicators.
3. **Train models.** Compare Seasonal Naive, AutoETS, AutoARIMA and LightGBM, then blend the last three for the 30 most important Revenue subsegments.
4. **Reconcile.** Compare Bottom-Up, Top-Down, Middle-Out and MinT so that all levels agree.
5. **Forecast.** Retrain on all 42 months and predict the next six, feeding each LightGBM prediction into the next month.

## Results

Revenue was scored with a weighted, normalised RMSE: 50% subsegment, 25% segment and 25% business unit. Lower is better. All scores are for the validation period (months 37 to 42).

| Model | Score |
|---|---|
| Seasonal Naive (baseline)* | 0.1572 |
| LightGBM (tuned) | 0.1018 |
| AutoETS* | 0.1004 |
| AutoARIMA* | 0.0966 |
| **Per-subsegment blend** | **0.0608** |

\* Scored on the 107 series with enough history. LightGBM covers all 134.

Reconciliation methods, starting from the single best model per subsegment:

| Method | Score |
|---|---|
| Top-Down | 0.2037 |
| Middle-Out | 0.1256 |
| Bottom-Up | 0.0693 |
| **MinT** | **0.0553** |

The final forecast uses Bottom-Up for both Orders and Revenue, with the blended models for Revenue.

## Limitations

- **Data leakage:** the momentum features (`orders_mom`, `revenue_mom`) include the current month's value, so the validation scores for LightGBM, and for anything built on it, are probably too optimistic. The fix is to shift them by one month and re-run notebooks 04 to 07.
- **Tuned on the validation period:** model selection and blend weights were chosen on the same six months used for scoring.
- **Final method:** MinT scored best in notebook 06, but the final forecast uses Bottom-Up. The conclusions in notebook 07 still mention MinT for Revenue.

## Notebooks

| Notebook | Purpose |
|---|---|
| [01_EDA](notebooks/01_EDA.ipynb) | Explore the hierarchy, sales patterns and market data |
| [02_Data_Preparation_Sales](notebooks/02_Data_Preparation_Sales.ipynb) | Clean the sales data and classify series |
| [03_Data_Preparation_Market](notebooks/03_Data_Preparation_Market.ipynb) | Clean the macroeconomic data |
| [04_Feature_Engineering](notebooks/04_Feature_Engineering.ipynb) | Create sales and market features |
| [05_Modelling](notebooks/05_Modelling.ipynb) | Train, tune and compare models |
| [06_Reconciliation](notebooks/06_Reconciliation.ipynb) | Compare four reconciliation methods |
| [07_Final_Forecast](notebooks/07_Final_Forecast.ipynb) | Produce the final forecast |

## Data and running the code

The data is confidential and is not included, so the notebooks can be read but not re-run. With access to the data, set `DATA_DIR` in each notebook and run them in order from 01 to 07.

```
pip install pandas numpy scipy matplotlib seaborn scikit-learn statsmodels statsforecast lightgbm pyarrow openpyxl python-calamine
```

Built with Python 3.13.
