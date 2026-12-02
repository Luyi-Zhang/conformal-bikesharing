# Phase 4 — Conditional quantiles and raw prediction intervals

All formulas refer to the inherited recorded-clock target (Y_t), with features available by the assumed forecast origin (t-1). The unknown timezone, source interval labeling and actual count-release delay remain limitations. The empirical code uses separate scikit-learn fits at \(\tau=.05,.50,.95\), with exactly the same feature information across families. These are **uncalibrated** models; Phase 5 will address conformal scores.

## 1. Conditional quantiles of discrete demand

For (0<\tau<1), let (F_{Y\mid X=x}(z)=P(Y\le z\mid X=x)). The lower generalized inverse is

\[
q_\tau(x)=\inf\{z:F_{Y\mid X=x}(z)\ge\tau\}.
\]

At an atom, the CDF can jump over \(\tau\). Then the correct relation is
\(P(Y<q_\tau\mid X=x)\le\tau\le P(Y\le q_\tau\mid X=x)\), not necessarily \(F(q_\tau)=\tau\). Counts may have ties, and fitted real-valued quantiles are not rounded. The conditional mean minimizes expected squared loss, while a conditional median minimizes expected absolute loss. Three quantiles describe three parts of the distribution; they do not identify a complete distribution. A changing gap \(q_{.95}(x)-q_{.05}(x)\) can represent changing uncertainty even if the median follows a similar pattern.

## 2. Pinball loss and its minimizer

Set \(u=y-q\), so positive \(u\) means underprediction. The check or pinball loss is

\[
\rho_\tau(u)=u(\tau-\mathbf1\{u<0\})=\begin{cases}
\tau u,&u\ge0,\\(1-\tau)(-u),&u<0.
\end{cases}
\]

A positive residual is weighted by \(\tau\); a negative one by \(1-\tau\). For example, at \(\tau=.95\), predicting 8 when the true count is 10 costs \(.95(2)=1.9\), whereas predicting 10 when the count is 8 costs \(.05(2)=.1\). At \(u=0\) the cost is zero. At \(\tau=.5\), \(\rho_{.5}(u)=|u|/2\); its mean is half the MAE.

For \(L(q)=E[\rho_\tau(Y-q)\mid X=x]\), finite first conditional moment gives the left derivative \(F(q-)-\tau\) and right derivative \(F(q)-\tau\). A convex function is minimized when its left derivative is at most zero and its right derivative is at least zero, yielding \(F(q-)\le\tau\le F(q)\). An atom produces a subgradient interval, so differentiating as though the distribution were smooth would be wrong. The labeled theoretical curves in `figures/quantile_regression/01_pinball_theory.png` use a synthetic residual axis, not bike data.

## 3. Linear quantile regression as a linear program

With (n) training observations and (p=11) predictors, let (X\in\mathbb R^{n\times p}\) and include a separate unpenalized intercept (b_0\). For each quantile, minimize

\[
\frac1n\sum_{i=1}^n\rho_\tau(y_i-b_0-x_i^T\beta)+\lambda\|\beta\|_1.
\]

When \(\lambda=0\), introduce \(u_i,v_i\ge0\) with \(y_i-b_0-x_i^T\beta=u_i-v_i\). The objective becomes \(\sum_i[\tau u_i+(1-\tau)v_i]\) (division by \(n\) does not alter its unregularized minimizer). This is a convex linear program. Its kink at zero precludes OLS normal equations; collinearity and ties may make coefficients nonunique. The fitted predictions, not a particular coefficient vector, are evaluated. Our scikit-learn `QuantileRegressor` uses the **mean** pinball loss plus an L1 slope penalty `alpha=lambda`; `fit_intercept=True` leaves the intercept unpenalized. `StandardScaler` is fitted only on each fold's training predictors. Larger `alpha` is not Ridge, and the coefficient magnitudes remain predictive associations, not causal effects. Version and solver are recorded in the input manifest.

## 4. Quantile gradient boosting

The initial constant is an empirical \(\tau\)-quantile. At stage (m), for (y_i\ne F_{m-1}(x_i)\), the negative derivative of pinball loss with respect to prediction is

\[
r_{im}=\tau-\mathbf1\{y_i<F_{m-1}(x_i)\}.
\]

At a tie, any value in \([\tau-1,\tau]\) is a valid negative subgradient; implementation details may pick one representative. A regression tree captures feature-dependent directions, and a piecewise constant optimal unshrunk leaf correction is a residual quantile within that leaf. With a learning rate \(\eta\), \(F_m(x)=F_{m-1}(x)+\eta g_m(x)\). The actual implementation is `GradientBoostingRegressor(loss='quantile', alpha=tau, subsample=1, n_iter_no_change=None)` with a separate fit for every \(\tau\). Its `alpha` selects the quantile, unlike the linear model's regularization `alpha` and the interval's miscoverage \(\alpha\). A squared-error booster estimates a different target and is not silently reused. Depth, leaves, stages and rate control complexity; more stages need not improve chronological validation.

## 5. Raw intervals, crossing and proper scoring

For \(\alpha=.1\), raw tails at \(.05,.95\) define a nominal central 90% interval. Independent fits can cross. The frozen correction sorts each row's three raw predictions, then projects each to nonnegative support: \(\tilde q=\max(0,\operatorname{sort}(q_{.05},q_{.5},q_{.95}))\). This depends **only on predictions**, preserves raw outputs for audit, yields ordered nonnegative endpoints and does not round. Sorting can change which original fit supplied a particular corrected level. It is an engineering rule, not a guarantee of quantile calibration. Multiple levels would be rearranged together to maintain nested intervals.

For ordered lower and upper endpoints \(l\le u\), the interval score is

\[
IS_\alpha(l,u;y)=(u-l)+\frac2\alpha(l-y)\mathbf1\{y<l\}+\frac2\alpha(y-u)\mathbf1\{y>u\}.
\]

It balances width and misses. Expanding the piecewise pinball definitions gives

\[
IS_\alpha=\frac2\alpha\{\rho_{\alpha/2}(y-l)+\rho_{1-\alpha/2}(y-u)\}.
\]

Inside \([l,u]\), the two terms sum to \(u-l\); outside, the excess adds the relevant tail penalty. Closed intervals include values equal to either endpoint. Even ideal conditional quantiles of discrete demand can cover more than nominal because of atoms. Estimated quantiles may cover less or more; empirical PICP is descriptive, not a finite-sample guarantee. Narrow intervals are useful only together with their miss rates and score.

## 6. Bridge to Phase 5, without calibration here

For a future frozen ordered interval \([l_i,u_i]\) and a calibration outcome available **after** its forecast, standard CQR defines \(s_i=\max(l_i-y_i,y_i-u_i)\). It can be negative for a point strictly inside the interval; replacing it by zero changes the method. With \(n\) calibration scores, \(k=\lceil(n+1)(1-\alpha)\rceil\); the \(k\)th order statistic is the threshold when \(k\le n\), and otherwise the conventional threshold is infinite. The conceptual set is \([l(x)-s_{(k)},u(x)+s_{(k)}]\). Negative thresholds can shrink it or produce an empty set, requiring an explicit Phase 5 rule. These equations are a future interface only: no real calibration scores, thresholds or test outcomes are computed in this phase. Classical split-conformal marginal coverage relies on assumptions such as exchangeability that cannot simply be presumed for a dependent hourly series.

## Implementation references

- [scikit-learn QuantileRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.QuantileRegressor.html): pinball objective, L1 `alpha`, unpenalized intercept, HiGHS solver.
- [scikit-learn GradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html): quantile loss and its `alpha`, early-stopping control.
