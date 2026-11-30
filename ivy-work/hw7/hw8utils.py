import numpy as np
import pandas as pd
import statsmodels.api as sm

# ---------------------------------------------------------------------------
# LTCM Case Study helpers
# ---------------------------------------------------------------------------

def summary_stats(rets, ann = 12, quantile = 0.05):
    """
    Annualized mean, vol and Sharpe, plus skewness, excess kurtosis and a lower quantile.

    Args:
    - rets (pd.DataFrame): periodic returns, one column per series
    - ann (int): periods per year used to annualize (12 for monthly data)
    - quantile (float): lower quantile to report

    Returns (pd.DataFrame): one row per series, one column per statistic
    """
    out = pd.DataFrame(index = rets.columns)
    out["Mean"] = rets.mean() * ann
    out["Vol"] = rets.std() * np.sqrt(ann)
    out["Sharpe"] = out["Mean"] / out["Vol"]
    out["Skewness"] = rets.skew()
    out["Excess Kurtosis"] = rets.kurtosis()
    out[f"{quantile:.0%} Quantile"] = rets.quantile(quantile)
    return out


def lfd(y, X, ann = 12):
    """
    Linear factor decomposition: OLS of y on X with an intercept.

    Args:
    - y (pd.Series): returns being explained
    - X (pd.Series or pd.DataFrame): factor returns, one column per factor
    - ann (int): periods per year used to annualize (12 for monthly data)

    Returns (pd.Series): annualized alpha, one beta per factor, t(alpha), r-squared and info ratio
    """
    X = X.to_frame() if isinstance(X, pd.Series) else X
    df = pd.concat([y, X], axis = 1).dropna()
    model = sm.OLS(df.iloc[:, 0], sm.add_constant(df.iloc[:, 1:])).fit()
    out = pd.Series({"Alpha": model.params["const"] * ann})
    out = pd.concat([out, model.params.drop("const").add_prefix("Beta ")])
    out["t(Alpha)"] = model.tvalues["const"]
    out["R-squared"] = model.rsquared
    out["Info Ratio"] = model.params["const"] * ann / (model.resid.std() * np.sqrt(ann))
    return out


def nested_f_test(y, X_restricted, X_full):
    """
    F-test of whether the extra factors in a larger regression improve on a nested smaller one.

    Args:
    - y (pd.Series): returns being explained
    - X_restricted (pd.Series or pd.DataFrame): factors in the smaller model
    - X_full (pd.DataFrame): factors in the larger model (must include those in X_restricted)

    Returns (pd.Series): F-statistic, p-value and the number of restrictions tested
    """
    X_restricted = X_restricted.to_frame() if isinstance(X_restricted, pd.Series) else X_restricted
    df = pd.concat([y, X_full], axis = 1).dropna()
    restricted = sm.OLS(df.iloc[:, 0], sm.add_constant(df[X_restricted.columns])).fit()
    full = sm.OLS(df.iloc[:, 0], sm.add_constant(df[X_full.columns])).fit()
    f_stat, p_value, df_diff = full.compare_f_test(restricted)
    return pd.Series({"F-statistic": f_stat, "p-value": p_value, "Restrictions": df_diff})


def captioned(df, caption, precision = 4, formats = None, row_formats = None):
    """
    Attach a bold caption above a table so it renders as part of the table in the notebook.

    Args:
    - df (pd.DataFrame): table to display
    - caption (str): caption shown above the table, e.g. "Table 2.7: ..."
    - precision (int): decimal places shown for float columns
    - formats (dict): optional {column: format string} overrides, e.g. {"Mean": "{:.2%}"}
    - row_formats (dict): optional {row: format string} overrides, for tables with statistics in rows

    Returns (pandas.io.formats.style.Styler): styled table with the caption
    """
    styler = df.style.set_caption(caption).format(precision = precision)
    for col, fmt in (formats or {}).items():
        styler = styler.format(fmt, subset = [col])
    for row, fmt in (row_formats or {}).items():
        styler = styler.format(fmt, subset = pd.IndexSlice[[row], :])
    return styler.set_table_styles([{"selector": "caption", "props": "caption-side: top; font-weight: bold; font-size: 1.1em; text-align: left; padding-bottom: 6px;"}])


# ---------------------------------------------------------------------------
# Forecasting with LFPMs Exercise helpers
# ---------------------------------------------------------------------------

def rolling_lfpm(rets, factors, window = 60):
    """
    Rolling-window OLS of every asset on the factors (with an intercept), estimated jointly.

    Args:
    - rets (pd.DataFrame): asset excess returns, one column per asset
    - factors (pd.DataFrame): factor excess returns on the same dates
    - window (int): number of months in each estimation window

    Returns (dict of pd.DataFrame): {"Alpha": ..., factor: ...}, each indexed by the window's last
    month t (so it uses only data through t), one column per asset
    """
    X = sm.add_constant(factors).to_numpy()
    Y = rets.to_numpy()
    names = ["Alpha"] + list(factors.columns)
    params = {name: {} for name in names}
    for end in range(window, len(rets) + 1):
        coefs = np.linalg.lstsq(X[end - window:end], Y[end - window:end], rcond = None)[0]
        t = rets.index[end - 1]
        for k, name in enumerate(names):
            params[name][t] = coefs[k]
    return {name: pd.DataFrame(params[name], index = rets.columns).T for name in names}


def lfpm_forecast(params, factor_fcst, include_alpha = False):
    """
    Forecast of r_{t+1} = (alpha_t +) beta_t' x_{t+1}, using betas estimated through t.

    Args:
    - params (dict of pd.DataFrame): output of rolling_lfpm, indexed by estimation month t
    - factor_fcst (pd.DataFrame): factor values to plug in, indexed by the forecast month t+1
    - include_alpha (bool): add the rolling intercept to the forecast

    Returns (pd.DataFrame): forecasts indexed by the month being forecast (t+1), one column per asset
    """
    #lag the parameters one month so row t+1 holds the betas estimated through t
    fcst = sum(params[k].shift().mul(factor_fcst[k], axis = 0) for k in factor_fcst.columns)
    if include_alpha:
        fcst = fcst + params["Alpha"].shift()
    return fcst.dropna(how = "all")


def ts_ic(fcst, rets, method = "pearson"):
    """Time-series IC: correlation over time between each asset's forecast and realized return."""
    return fcst.corrwith(rets.loc[fcst.index], method = method)


def cs_ic(fcst, rets, method = "pearson"):
    """Cross-sectional IC: correlation across assets between forecasts and realized returns, each month."""
    return fcst.corrwith(rets.loc[fcst.index], axis = 1, method = method)


def forecast_r2(rets, fcst, null):
    """
    Forecast R-squared of each asset relative to a null forecast, over identical dates.

    R^2_i = 1 - sum_t (r_{t+1} - f_t)^2 / sum_t (r_{t+1} - null_t)^2
    """
    rets = rets.loc[fcst.index]
    return 1 - ((rets - fcst) ** 2).sum() / ((rets - null.loc[fcst.index]) ** 2).sum()


def relative_weights(fcst):
    """Demeaned forecasts scaled to gross weight 2 (net weight 0) each month."""
    d = fcst.sub(fcst.mean(axis = 1), axis = 0)
    return 2 * d.div(d.abs().sum(axis = 1), axis = 0)


def portfolio_returns(weights, rets):
    """Excess return of the portfolio: sum_i w_{i,t} r^i_{t+1}, with weights dated by the return month."""
    return (weights * rets.loc[weights.index]).sum(axis = 1)


def turnover(weights):
    """One-way turnover each month, 0.5 * sum_i |w_t - w_{t-1}|, starting from zero positions."""
    return 0.5 * weights.diff().fillna(weights).abs().sum(axis = 1)


def turnover_limited(target, budget = 0.10):
    """
    Trade toward the target weights by the largest fraction lambda in [0, 1] meeting a turnover budget.

    w_t = w_{t-1} + lambda_t (w*_t - w_{t-1}),  0.5 * sum_i |w_t - w_{t-1}| <= budget

    Args:
    - target (pd.DataFrame): desired weights w*_t, one column per asset
    - budget (float): maximum one-way turnover per month

    Returns (pd.DataFrame, pd.Series): implemented weights and lambda_t
    """
    w_prev = np.zeros(target.shape[1])
    weights, lambdas = [], []
    for w_star in target.to_numpy():
        gap = 0.5 * np.abs(w_star - w_prev).sum()
        lam = 1.0 if gap <= budget else budget / gap
        w_prev = w_prev + lam * (w_star - w_prev)
        weights.append(w_prev)
        lambdas.append(lam)
    return (pd.DataFrame(weights, index = target.index, columns = target.columns),
            pd.Series(lambdas, index = target.index, name = "lambda"))


def crsp_oracle_forecasts(crsp, factors, rf, start, end, n_stocks = 500, window = 60):
    """
    Four-factor oracle forecasts for the largest eligible CRSP stocks each month.

    Each forecast month m selects the n_stocks largest stocks by month m-1 mktcap among those with
    positive m-1 prc and mktcap, exchcd in (1, 2, 3), missing m-1 dlstcd and `window` complete excess
    returns over m-window..m-1. Betas come from that window (with an intercept, which is dropped).

    Args:
    - crsp (pd.DataFrame): long CRSP data with permno, date, ret, mktcap, prc, exchcd, dlstcd
    - factors (pd.DataFrame): factor excess returns, indexed by month-end
    - rf (pd.Series): risk-free rate, indexed by month-end
    - start, end (str): first and last forecast months
    - n_stocks (int): number of stocks selected each month
    - window (int): number of months in each beta estimation window

    Returns (pd.DataFrame): long table of date (forecast month), permno, forecast, realized excess return
    and rf, where realized is NaN if the selected stock's return is missing
    """
    crsp = crsp.assign(date = pd.to_datetime(crsp["date"]) + pd.offsets.MonthEnd(0))
    wide = {col: crsp.pivot_table(index = "date", columns = "permno", values = col, aggfunc = "last", dropna = False)
            for col in ["ret", "mktcap", "prc", "exchcd", "dlstcd"]}
    dates = factors.index
    wide = {col: df.reindex(dates) for col, df in wide.items()}
    xret = wide["ret"].sub(rf.reindex(dates), axis = 0)

    out = []
    for m in dates[(dates >= start) & (dates <= pd.Timestamp(end) + pd.offsets.MonthEnd(0))]:
        i = dates.get_loc(m)
        if i < window:
            continue
        prev = dates[i - 1]
        hist = xret.iloc[i - window:i]
        eligible = ((wide["mktcap"].loc[prev] > 0) & (wide["prc"].loc[prev] > 0)
                    & wide["exchcd"].loc[prev].isin([1, 2, 3]) & wide["dlstcd"].loc[prev].isna()
                    & hist.notna().all())
        permnos = wide["mktcap"].loc[prev][eligible].nlargest(n_stocks).index

        X = sm.add_constant(factors.iloc[i - window:i]).to_numpy()
        coefs = np.linalg.lstsq(X, hist[permnos].to_numpy(), rcond = None)[0]
        fcst = factors.loc[m].to_numpy() @ coefs[1:]
        out.append(pd.DataFrame({"date": m, "permno": permnos, "forecast": fcst,
                                 "realized": xret.loc[m, permnos].to_numpy(), "rf": rf.loc[m]}))
    return pd.concat(out, ignore_index = True)
