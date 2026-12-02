# Phase 3 mathematical notes

The target is the observed count (y_t) in recorded hour (t). We issue a provisional recorded-clock proxy prediction at (o=t-1). The publisher did not document whether the timestamp labels an hour's start or end, its timezone, or the count's actual release latency. The operational assumption here is that the completed count at (o) is immediately available. Thus the formulas below are conditional on that assumption and cannot be interpreted as guarantees about physical elapsed hours.

## Seasonal persistence

For recorded offset (s\in\{24,168\}), 
\[\hat y_t^{(s)}=y_{t-s}.\]
We join by the exact recorded timestamp and reject a missing or duplicate reference. A row shift would select the wrong hour after a gap. Daily persistence follows yesterday's pattern; weekly persistence follows the same recorded weekday and hour. Neither is expected to adapt promptly to irregular events.

## Ordinary least squares

For (n) complete training records and (p=11) standardized or fixed-calendar predictors, (X\in\mathbb R^{n\times(p+1)}) includes a leading column of ones. With (y\in\mathbb R^n), minimize
\[L(\beta)=\|y-X\beta\|_2^2=y^Ty-2\beta^TX^Ty+\beta^TX^TX\beta.\]
Differentiating gives (\nabla L=-2X^T(y-X\beta)), hence (X^TX\hat\beta=X^Ty). Under full column rank, ((X^TX)^{-1}X^Ty) is the unique solution. Our code instead uses twice-reorthogonalized modified Gram–Schmidt QR and back substitution; rank-deficient columns receive zero coefficients, so coefficient identity is not guaranteed even though fitted values are least-squares projections. The residual is orthogonal to the training design up to floating point error. This implementation is an offline reference and lacks the numerical robustness of a production LAPACK least-squares solver.

## Ridge

The intercept is excluded from the penalty. With standardized predictors (Z) and unscaled target (y), minimize
\[\sum_{i=1}^n(y_i-b_0-z_i^T\beta)^2+\alpha\|\beta\|_2^2.\]
Centering (Z) and (y) yields ((Z_c^TZ_c+\alpha I)\hat\beta=Z_c^Ty_c), with (\hat b_0=\bar y-\bar z^T\hat\beta). Our features are centered by the training-fold mean; the leading intercept is left unpenalized in the regularized Gram solver. The penalty is on **sum** of squared errors, so an MSE-normalized loss would use (\alpha/n). In eigen-directions of (Z_c^TZ_c), denominators grow by \(\alpha\), reducing variance and shrinking slopes at the cost of bias. Larger \(\alpha\) need not improve future accuracy.

## Squared-loss gradient boosting

Start with (F_0=\bar y). For (L_i=\tfrac12(y_i-F(x_i))^2), the negative gradient at stage (m) is (r_{im}=y_i-F_{m-1}(x_i)). Fit a shallow regression tree (h_m) to these residuals, with leaf values equal to local mean residuals, then update
\[F_m(x)=F_{m-1}(x)+\eta h_m(x).\]
Our deterministic tree scans exact feature split positions to minimize squared error, enforces 20 observations in each child, and uses no subsampling, internal validation, or early stopping. Tree depth controls interactions; stage count and learning rate control iterative fit. This is a small offline reference implementation, **not scikit-learn's GradientBoostingRegressor** and should not be treated as parameter-equivalent. Unlike random forests, each tree corrects the current ensemble's residuals. Quantile boosting is a different loss and is outside Phase 3.

## Scoring and interpretation

Every model is scored on the same predeclared eligible targets. Set \(\tilde y_i=\max(0,\hat y_i)\) and \(e_i=y_i-\tilde y_i\). Then
\[\mathrm{MAE}=n^{-1}\sum|e_i|,\quad\mathrm{RMSE}=\sqrt{n^{-1}\sum e_i^2},\quad\mathrm{Bias}=n^{-1}\sum e_i.\]
The outcome is never clipped, smoothed, or imputed. Positive bias means underprediction. These are development selection scores, not independent holdout estimates. Coefficients are predictive associations and iid standard errors are not justified by this dependent hourly sequence. A smaller point-forecast MAE does not by itself establish conformal interval coverage.
