# Methodology & Engineering Rationale: House Prices (Ames) 5-Fold Hybrid Stacking

## 1. Domain-Aware Data Cleaning (`6,958` Missing Cells Resolved)
- **Structural `NA` vs True Missingness:** In Ames Housing, `NA` in `PoolQC`, `Alley`, `Fence`, `FireplaceQu`, `GarageType`, and `BsmtQual` means *"does not exist"*, not missing data. We encoded those as explicit `"None"` / `0.0` before imputation.
- **Neighborhood-Stratified `LotFrontage` Imputation:** Imputed missing street frontage using each neighborhood's median rather than the global median.
- **Partial-Sale Outlier Removal:** Removed the 2 extreme >4,000 sq ft partial-sale anomalies (`GrLivArea > 4000 & SalePrice < 300000`) that distort squared error.
- **Leakage-Free Preprocessing:** `RobustScaler`, `SimpleImputer`, and `OneHotEncoder` were fit strictly inside each of the 5 CV folds.

## 2. Feature Engineering (`79 -> 95` Features)
- **Ordinal Quality Mapping (`0..5`):** Mapped `Po/Fa/TA/Gd/Ex` across 10 quality/condition columns.
- **Composite Physical & Age Features:** `TotalSF`, `TotalBath`, `TotalPorchSF`, `HouseAge`, `RemodAge`, and `OverallQual_x_TotalSF = OverallQual * log1p(TotalSF)`.

## 3. Why Linear + GBDT Stacking (`0.11064` RMSLE) Beats Every Single Model
- **Regularized Linear Models (`ElasticNet 0.11336`, `Ridge 0.11526`)** extrapolate smooth additive price-per-square-foot trends cleanly.
- **Gradient Boosted Trees (`CatBoost 0.11455`, `XGBoost 0.11640`, `LightGBM 0.12210`)** capture nonlinear neighborhood × quality × age interactions.
- **5-Fold OOF Ridge Meta-Learner:** Blending both model families achieved **`0.11064` CV RMSLE** (`$13,169` MAE, `0.9233` R²), outperforming every individual model.
