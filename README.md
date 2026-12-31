# Kaggle House Prices (Ames, 79 Messy Features) — 5-Fold Hybrid Stacking Regressor

Domain-aware data cleaning (`6,958` missing cells resolved, `79 -> 95` engineered features) + zero-leakage **5-Fold OOF Ridge + ElasticNet + LightGBM + XGBoost + CatBoost** stacking ensemble.

## 5-Fold CV Results
| Model | 5-Fold CV RMSLE | CV MAE ($) | CV R² (Log) |
|---|---:|---:|---:|
| Ridge | 0.11526 | $13,868 | 0.9168 |
| ElasticNet | 0.11336 | $13,705 | 0.9195 |
| LightGBM | 0.12210 | $14,808 | 0.9066 |
| XGBoost | 0.11640 | $14,279 | 0.9151 |
| CatBoost | 0.11455 | $13,920 | 0.9178 |
| **Stacked Hybrid Ensemble** | **0.11064** | **$13,169** | **0.9233** |

Full rationale: [METHODOLOGY-AND-WHY.md](METHODOLOGY-AND-WHY.md).

![House Prices Stacking Benchmark](charts/01-House-Prices-Stacking-Benchmark.png)
