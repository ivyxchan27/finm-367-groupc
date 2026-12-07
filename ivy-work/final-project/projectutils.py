import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm


###
# Section 1: pay on own P&L vs. pay on netted P&L
###
def expected_positive_part(mu, sigma):
    """
    E[max(X, 0)] for X ~ N(mu, sigma^2), i.e. sigma * [phi(s) + s * Phi(s)] with s = mu / sigma.

    Args:
    - mu (float or np.ndarray): mean of X
    - sigma (float or np.ndarray): standard deviation of X

    Returns (float or np.ndarray): expected positive part of X
    """
    s = mu / sigma
    return sigma * (norm.pdf(s) + s * norm.cdf(s))


def expected_pay(sharpe, n_pods = 36, pay_rate = 0.15, pod_vol = 0.10):
    """
    Expected annual pay under each contract for n_pods independent pods with Normal annual P&L.

    Each pod's P&L per $1 of pod capital is N(sharpe * pod_vol, pod_vol^2). The platform holds the
    pods with equal capital, so amounts are per $1 of platform capital (the average over pods).

    Args:
    - sharpe (float): annual Sharpe ratio S of each pod
    - n_pods (int): number of independent pods
    - pay_rate (float): share of positive P&L paid out
    - pod_vol (float): annual volatility of each pod's P&L

    Returns (pd.Series): expected gross P&L, own-P&L pay, netted pay, their ratio, and each pay
    as a share of expected gross P&L
    """
    mu, sigma = sharpe * pod_vol, pod_vol
    #own-P&L: each pod is paid on its own P&L, so average the per-pod expectation
    own = pay_rate * expected_positive_part(mu, sigma)
    #netted: the platform's P&L (average of pods) is N(mu, sigma^2 / n_pods)
    netted = pay_rate * expected_positive_part(mu, sigma / np.sqrt(n_pods))
    return pd.Series({"E[Gross P&L]": mu,
                      "Own-P&L Pay": own,
                      "Netted Pay": netted,
                      "Own / Netted": own / netted,
                      "Own Pay / E[Gross P&L]": own / mu,
                      "Netted Pay / E[Gross P&L]": netted / mu})


def expected_pay_table(sharpes, n_pods = 36, pay_rate = 0.15, pod_vol = 0.10):
    """
    Expected annual pay under each contract, from the formula, for a list of pod Sharpe ratios.

    Args:
    - sharpes (list of float): annual Sharpe ratios S to evaluate
    - n_pods (int): number of independent pods
    - pay_rate (float): share of positive P&L paid out
    - pod_vol (float): annual volatility of each pod's P&L

    Returns (pd.DataFrame): one row per Sharpe ratio with the columns of expected_pay, plus the
    pay premium of own-P&L pay over netted pay (Own / Netted - 1)
    """
    table = pd.DataFrame({s: expected_pay(s, n_pods, pay_rate, pod_vol) for s in sharpes}).T
    table.insert(table.columns.get_loc("Own / Netted") + 1, "Pay Premium", table["Own / Netted"] - 1)
    table.index.name = "Pod Sharpe S"
    return table


def pay_ratio(sharpe, n_pods = 36, rho = 0.0):
    """
    Ratio of expected own-P&L pay to expected netted pay, k g(S) / g(k S) with g(s) = phi(s) + s Phi(s).

    k = sqrt(N / (1 + (N - 1) rho)) is the ratio of the platform's Sharpe ratio to a pod's when every
    pair of pods has correlation rho; with independent pods (rho = 0), k = sqrt(N). The ratio does not
    depend on the pay rate or pod volatility.

    Args:
    - sharpe (float or np.ndarray): annual Sharpe ratio S of each pod
    - n_pods (int): number of pods
    - rho (float): correlation between every pair of pods' annual P&L

    Returns (float or np.ndarray): own-P&L pay / netted pay
    """
    g = lambda s: norm.pdf(s) + s * norm.cdf(s)
    k = np.sqrt(n_pods / (1 + (n_pods - 1) * rho))
    return k * g(sharpe) / g(k * sharpe)


def sharpe_for_pay_ratio(target, n_pods = 36, rho = 0.0, bracket = (1e-6, 10)):
    """
    Pod Sharpe ratio at which own-P&L pay is `target` times netted pay (the ratio falls with S).

    Args:
    - target (float): ratio of own-P&L pay to netted pay, e.g. 1.25
    - n_pods (int): number of pods
    - rho (float): correlation between every pair of pods' annual P&L
    - bracket (tuple): interval of Sharpe ratios to search

    Returns (float): the Sharpe ratio S solving pay_ratio(S) = target
    """
    return brentq(lambda s: pay_ratio(s, n_pods, rho) - target, *bracket)


def pay_gap_table(sharpes, n_pods = 36, pay_rate = 0.15, pod_vol = 0.10):
    """
    Where the gap between own-P&L pay and netted pay comes from, for a list of pod Sharpe ratios.

    Uses the identity sum_i max(X_i, 0) - max(sum_i X_i, 0) = sum_i max(-X_i, 0) - max(-sum_i X_i, 0):
    the pay gap is the pay rate times the losing pods' losses that netting offsets against winners.
    Amounts are expected annual values per $1 of platform capital (equal capital across pods).

    Args:
    - sharpes (list of float): annual Sharpe ratios S to evaluate
    - n_pods (int): number of independent pods
    - pay_rate (float): share of positive P&L paid out
    - pod_vol (float): annual volatility of each pod's P&L

    Returns (pd.DataFrame): one row per Sharpe ratio with loss probabilities, expected losses, the pay
    gap and its decomposition, the gap as a share of gross P&L, and the investor's net return under each contract
    """
    rows = {}
    for s in sharpes:
        mu, sigma, sigma_platform = s * pod_vol, pod_vol, pod_vol / np.sqrt(n_pods)
        own = pay_rate * expected_positive_part(mu, sigma)
        netted = pay_rate * expected_positive_part(mu, sigma_platform)
        #E[max(-X, 0)]: expected loss of one pod, and of the platform as a whole
        pod_loss = expected_positive_part(-mu, sigma)
        platform_loss = expected_positive_part(-mu, sigma_platform)
        rows[s] = {"E[Gross P&L]": mu,
                   "P(Pod Loss)": norm.cdf(-s),
                   "P(Platform Loss)": norm.cdf(-np.sqrt(n_pods) * s),
                   "E[Pod Loss]": pod_loss,
                   "E[Platform Loss]": platform_loss,
                   "E[Losses Netted Away]": pod_loss - platform_loss,
                   "E[Pay Gap]": own - netted,
                   "Pay Gap / E[Gross P&L]": (own - netted) / mu if mu > 0 else np.nan,
                   "E[Net Return (Own)]": mu - own,
                   "E[Net Return (Netted)]": mu - netted}
    table = pd.DataFrame(rows).T
    table.index.name = "Pod Sharpe S"
    return table


###
# Section 2: what the statements assume
###
def two_state_sharpe_table(means, high = 0.10, low = 0.00):
    """
    Annual Sharpe ratio implied by a stated mean return and a two-state swing ("high one year, low the next").

    The swing sets the volatility under two readings: equally likely high and low years (population
    standard deviation, |high - low| / 2) and a two-year sample of one high and one low year (sample
    standard deviation, |high - low| / sqrt(2)). Sharpe ratios do not depend on leverage, so returns on
    gross market value give the same Sharpe ratio as returns on capital.

    Args:
    - means (list of float): stated mean annual excess returns, e.g. [0.03, 0.04, 0.05]
    - high (float): return in a good year
    - low (float): return in a bad year

    Returns (pd.DataFrame): one row per mean, with the implied Sharpe ratio under each volatility reading
    """
    vols = {"Sharpe (Population Vol": abs(high - low) / 2, "Sharpe (Sample Vol": abs(high - low) / np.sqrt(2)}
    table = pd.DataFrame({f"{name} = {vol:.2%})": {m: m / vol for m in means} for name, vol in vols.items()})
    table.index.name = "Expected Return on GMV"
    return table


def scale_to_vol(rets, target_vol = 0.10, window = 36, ann = 12):
    """
    Hold each series at a target volatility using its trailing sample volatility.

    The return in month t is multiplied by target_vol over the annualized sample standard deviation
    of the `window` months through t-1, so the scaling uses only past data. Months without a full
    window are dropped.

    Args:
    - rets (pd.DataFrame): monthly returns, one column per series
    - target_vol (float): annualized volatility to target
    - window (int): number of trailing months used to estimate volatility
    - ann (int): periods per year used to annualize

    Returns (pd.DataFrame, pd.DataFrame): scaled returns and the scaling factors, from the first month
    with a full window
    """
    trailing_vol = rets.rolling(window).std().shift(1) * np.sqrt(ann)
    factors = (target_vol / trailing_vol).dropna(how = "all")
    return rets.loc[factors.index] * factors, factors


def sharpe_ratios(rets, ann = 12):
    """Annualized Sharpe ratio of each column: mean x ann over standard deviation x sqrt(ann)."""
    return rets.mean() * ann / (rets.std() * np.sqrt(ann))


def sharpe_se(sharpe, n_years):
    """Standard error of an annual Sharpe ratio estimated from n_years of data, sqrt((1 + S^2 / 2) / N)."""
    return np.sqrt((1 + sharpe ** 2 / 2) / n_years)


def sharpe_distribution_table(rets, windows, benchmark, ann = 12):
    """
    Cross-sectional distribution of annualized Sharpe ratios in each window.

    Args:
    - rets (pd.DataFrame): monthly excess returns, one column per series
    - windows (dict): {label: (first year, last year)}, each running from January to December
    - benchmark (float): Sharpe ratio to compare against (share of series above it)
    - ann (int): periods per year used to annualize

    Returns (pd.DataFrame, pd.DataFrame): one row per window with the 10th, 50th and 90th percentiles,
    the share above the benchmark, the number of years and the standard error at the median; and the
    Sharpe ratio of every series in every window
    """
    sharpes = pd.DataFrame({label: sharpe_ratios(rets.loc[str(start):str(end)], ann)
                            for label, (start, end) in windows.items()})
    rows = {}
    for label, (start, end) in windows.items():
        s = sharpes[label]
        n_years = len(rets.loc[str(start):str(end)]) / ann
        rows[label] = {"10th Percentile": s.quantile(0.10),
                       "Median": s.median(),
                       "90th Percentile": s.quantile(0.90),
                       f"Share Above S* = {benchmark:.2f}": (s > benchmark).mean(),
                       "Years (N)": n_years,
                       "SE at Median": sharpe_se(s.median(), n_years)}
    return pd.DataFrame(rows).T, sharpes


def average_pairwise_corr(rets):
    """Average correlation over all distinct pairs of columns (the off-diagonal mean of the correlation matrix)."""
    corr = rets.corr().to_numpy()
    n = len(corr)
    return (corr.sum() - n) / (n * (n - 1))


def pre_post_publication_sharpe(rets, publication_years, min_months = 60, ann = 12):
    """
    Sharpe ratio of each series before and after the publication of its study.

    "Before" runs from the start of rets through December of the publication year; "after" starts the
    following January, since each factor was public after its publication year. Series without a
    publication year, or with fewer than min_months on either side, are dropped.

    Args:
    - rets (pd.DataFrame): monthly excess returns, one column per series
    - publication_years (pd.Series): publication year of each series, indexed like rets.columns
    - min_months (int): minimum number of months required before and after publication
    - ann (int): periods per year used to annualize

    Returns (pd.DataFrame): one row per series with its publication year, years and Sharpe ratio before
    and after publication, and the change
    """
    rows = {}
    for pod in rets.columns:
        year = publication_years.get(pod)
        if pd.isna(year):
            continue
        before = rets.loc[:str(int(year)), [pod]]
        after = rets.loc[str(int(year) + 1):, [pod]]
        if len(before) < min_months or len(after) < min_months:
            continue
        rows[pod] = {"Publication Year": int(year),
                     "Years Before": len(before) / ann,
                     "Years After": len(after) / ann,
                     "Sharpe Before": sharpe_ratios(before, ann).iloc[0],
                     "Sharpe After": sharpe_ratios(after, ann).iloc[0]}
    table = pd.DataFrame(rows).T
    table["Change"] = table["Sharpe After"] - table["Sharpe Before"]
    return table


###
# Section 3: pay on the historical platform
###
def fee_eligible_pnl(annual_pnl, high_water_mark):
    """
    Calendar-year P&L that pay is charged on, for each series.

    Without a high-water mark, pay is charged on each year's positive P&L. With one, pay is charged only
    on the amount by which cumulative P&L rises above its previous year-end high (floored at zero).

    Args:
    - annual_pnl (pd.Series or pd.DataFrame): calendar-year P&L, one column per series
    - high_water_mark (bool): whether pay is charged only above the previous year-end high

    Returns (pd.Series or pd.DataFrame): P&L eligible for pay each year, shaped like annual_pnl
    """
    if not high_water_mark:
        return annual_pnl.clip(lower = 0)

    year_end_high = annual_pnl.cumsum().cummax().clip(lower = 0)
    return year_end_high - year_end_high.shift(1, fill_value = 0)


def summarize_platform_pay(pod_returns, windows, target_vol, pay_rate = 0.15, high_water_mark = False):
    """
    Compare own-P&L pay and netted pay on an equal-capital platform over each window.

    Args:
    - pod_returns (pd.DataFrame): monthly excess returns, one column per pod
    - windows (dict): label -> (start year, end year)
    - target_vol (float): annual platform volatility that net returns are scaled to
    - pay_rate (float): share of eligible P&L paid out
    - high_water_mark (bool): whether pay is charged only above the previous year-end high

    Returns (pd.DataFrame): one row per window with the gross Sharpe ratio, each pay as a share of gross
    P&L, their ratio, and the annualized net return under each contract at target_vol
    """
    rows = {}
    for label, (start, end) in windows.items():
        monthly = pod_returns.loc[str(start):str(end)]
        # Weight each pod's P&L by its share of investor capital.
        pod_pnl = monthly.groupby(monthly.index.year).sum() / monthly.shape[1]
        platform_pnl = pod_pnl.sum(axis = 1)
        gross_pnl = platform_pnl.sum()

        own_pay = pay_rate * fee_eligible_pnl(pod_pnl, high_water_mark).sum().sum()
        netted_pay = pay_rate * fee_eligible_pnl(platform_pnl, high_water_mark).sum()
        own_share = own_pay / gross_pnl
        netted_share = netted_pay / gross_pnl

        gross_sharpe = sharpe_ratios(monthly.mean(axis = 1))
        gross_return_at_target = target_vol * gross_sharpe
        rows[label] = {
            "Gross Sharpe": gross_sharpe,
            "Own pay / gross P&L": own_share,
            "Netted pay / gross P&L": netted_share,
            "Own pay / netted pay": own_pay / netted_pay,
            "Net return (own P&L)": gross_return_at_target * (1 - own_share),
            "Net return (netted)": gross_return_at_target * (1 - netted_share),
        }

    return pd.DataFrame.from_dict(rows, orient = "index").rename_axis("Window")


###
# Section 4: cutting pods
###
def cutting_results(pod_returns, scores, initial_roster, first_year, last_year, draws = 500, n_cut = 7, seed = 36704):
    """
    Paired simulation of the Section 4 removal rule against random cuts over one window.

    Each December (except the last in the window), the rule removes the n_cut incumbents with the lowest
    trailing score (ties broken by column order) and the control removes n_cut incumbents at random. Both
    arms replace cuts from off-platform pods using the same random ordering of candidates.

    Args:
    - pod_returns (pd.DataFrame): monthly scaled returns, one column per pod (all 153)
    - scores (pd.DataFrame): trailing score of each pod each month, aligned with pod_returns
    - initial_roster (np.ndarray): column positions of the starting platform pods
    - first_year (int): first calendar year of the window
    - last_year (int): last calendar year of the window
    - draws (int): number of paired draws
    - n_cut (int): pods removed at each December decision
    - seed (int): base seed; each window uses its own stream seeded by (seed, first_year)

    Returns (dict): mean annual advantage of the rule over the control, removals per year, and the share
    of draws in which the rule beats the control
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, first_year]))
    window = pod_returns.loc[str(first_year):str(last_year)]
    annual = window.groupby(window.index.year).sum().to_numpy()
    december_scores = scores.loc[window.index[window.index.month == 12]].to_numpy()
    n_pods = window.shape[1]
    rows = np.arange(draws)[:, None]
    rule = np.tile(initial_roster, (draws, 1))
    control = rule.copy()
    advantage = np.zeros(draws)
    cuts = 0

    for year, returns in enumerate(annual):
        advantage += returns[rule].mean(axis = 1) - returns[control].mean(axis = 1)
        score = december_scores[year]
        if year == len(annual) - 1 or not np.isfinite(score).all():
            continue

        ranked = np.lexsort((rule, score[rule]), axis = 1)
        random_cuts = rng.random(control.shape).argsort(axis = 1)
        priorities = rng.random((draws, n_pods))
        for roster, slots in ((rule, ranked[:, :n_cut]), (control, random_cuts[:, :n_cut])):
            # December decisions are 12 months apart. Only this month's cuts are still barred.
            eligible_order = priorities.copy()
            eligible_order[rows, roster] = np.inf
            replacements = eligible_order.argsort(axis = 1)[:, :n_cut]
            roster[rows, slots] = replacements
        cuts += n_cut

    advantage *= 12 / len(window)
    return {
        "Mean annual advantage": advantage.mean(),
        "Removals per year": cuts / len(annual),
        "Rule wins": (advantage > 0).mean(),
    }
