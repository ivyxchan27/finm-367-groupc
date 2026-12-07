"""
Section 6 (The Offer) for the Multi-Manager Funds project.

Self-contained: it only needs numpy, pandas and scipy, not projectutils, so it runs on any copy of the
notebook. gather_inputs() takes what Sections 1-5 left in the notebook (scaled pods, leverage, pay tables,
removal results) and falls back to recomputing from the data file whatever is missing. It reports
which source each input came from and how far the notebook's version is from Section 6's own recompute.
save_results() / compare_results() let two runs (e.g. the scratch copy vs. the group's notebook) be diffed.
"""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm, spearmanr

PAY_RATE = 0.15
POD_VOL = 0.10
TARGET_VOL = 0.10
N_PODS = 36
ANN = 12
DATA_FILE = "project_multi_manager_20261122.xlsx"
WINDOWS = {"1975-2025": (1975, 2025), "2005-2025": (2005, 2025), "2015-2025": (2015, 2025)}

#notebook variable names Section 6 looks for; override any of them with gather_inputs(globals(), names = {...})
DEFAULT_NAMES = {"FILE": "FILE", "pods": "pods", "platform": "platform", "descriptions": "descriptions",
                 "market": "market", "scaled_pods": "scaled_pods", "scale_factors": "scale_factors",
                 "s_quarter": "s_quarter", "pay_31": "pay_31", "pay_32": "pay_32",
                 "removal_results": "removal_results", "L_t": "L_t", "levered": "levered"}


###
# core conventions (from the project Notes)
###
def scale_to_vol(rets, target_vol = POD_VOL, window = 36, ann = ANN):
    """Multiply month t by target_vol over the annualized sample vol of the `window` months through t-1."""
    trailing_vol = rets.rolling(window).std().shift(1) * np.sqrt(ann)
    factors = (target_vol / trailing_vol).dropna(how = "all")
    return rets.loc[factors.index] * factors, factors


def sharpe(rets, ann = ANN):
    """Annualized Sharpe ratio of a Series (or of each column of a DataFrame)."""
    return rets.mean() * ann / (rets.std() * np.sqrt(ann))


def annual_pnl(monthly):
    """Calendar-year P&L per $1 of capital: the sum of monthly returns within each year."""
    return monthly.groupby(monthly.index.year).sum()


def pay_with_hwm(annual, pay_rate = PAY_RATE, hwm = False):
    """Pay on each column's positive annual P&L; with hwm, only on cumulative P&L above its previous high (start 0)."""
    if not hwm:
        return pay_rate * annual.clip(lower = 0)
    cum = annual.cumsum()
    prev_high = cum.cummax().shift(1).fillna(0).clip(lower = 0)
    return pay_rate * (cum - prev_high).clip(lower = 0)


def resolve_teams(teams, pods, descriptions = None):
    """
    Map each pod to the team that is paid on its netted P&L.

    'pod' = own-P&L pay (each pod its own team), 'platform' = netted pay (one team),
    'theme' = pods netted within their theme, or a pd.Series {pod: team}.
    """
    if isinstance(teams, pd.Series):
        return teams.reindex(pods)
    if teams == "pod":
        return pd.Series(pods, index = pods)
    if teams == "platform":
        return pd.Series("platform", index = pods)
    if teams == "theme":
        return descriptions["theme"].reindex(pods)
    raise ValueError(f"unknown teams: {teams}")


def window_stats(scaled, start, end, teams = "pod", hwm = False, add_annual = 0.0, pay_rate = PAY_RATE,
                 descriptions = None, target_vol = TARGET_VOL, ann = ANN):
    """
    Gross Sharpe, pay share and investor net return of an equal-capital platform of `scaled` pods over a window.

    Pay is 15% of each team's positive annual P&L (teams: see resolve_teams). Pay share = total pay over total
    pod P&L. Net return = platform gross mean scaled by one constant to target_vol over the window, x (1 - pay share).
    add_annual adds the same gross return to every pod-year (and add_annual / 12 to every platform month).
    """
    monthly = scaled.loc[str(start):str(end)]
    pods = list(monthly.columns)
    n = len(pods)
    pod_annual = annual_pnl(monthly) + add_annual
    team_of = resolve_teams(teams, pods, descriptions)
    team_annual = pod_annual.T.groupby(team_of).sum().T / n
    pay = pay_with_hwm(team_annual, pay_rate, hwm).to_numpy().sum()
    gross = pod_annual.to_numpy().sum() / n
    platform_monthly = monthly.mean(axis = 1) + add_annual / ann
    s = sharpe(platform_monthly, ann)
    share = pay / gross
    return pd.Series({"Gross Sharpe": s,
                      "Gross Return at 10% Vol": s * target_vol,
                      "Pay / Gross P&L": share,
                      "Net Return at 10% Vol": s * target_vol * (1 - share),
                      "Mean Pod-Year P&L": pod_annual.to_numpy().mean()})


def offer_table(scaled_platform, windows = WINDOWS, hwm = False):
    """The 3.1 (hwm = False) or 3.2 (hwm = True) statistics, recomputed by Section 6, one row per window."""
    rows = {}
    for label, (a, b) in windows.items():
        own = window_stats(scaled_platform, a, b, "pod", hwm)
        net = window_stats(scaled_platform, a, b, "platform", hwm)
        rows[label] = {"Gross Sharpe": own["Gross Sharpe"],
                       "Gross Return at 10% Vol": own["Gross Return at 10% Vol"],
                       "Own Pay / Gross P&L": own["Pay / Gross P&L"],
                       "Netted Pay / Gross P&L": net["Pay / Gross P&L"],
                       "Own / Netted": own["Pay / Gross P&L"] / net["Pay / Gross P&L"],
                       "Net Return (Own)": own["Net Return at 10% Vol"],
                       "Net Return (Netted)": net["Net Return at 10% Vol"]}
    return pd.DataFrame(rows).T


def rolling_leverage(unlevered, target_vol = TARGET_VOL, window = 36, cap = None, ann = ANN):
    """5.2 rule: L_t = target_vol / annualized vol of the unlevered return in the `window` months through t-1, optionally capped."""
    L = (target_vol / (unlevered.rolling(window).std().shift(1) * np.sqrt(ann))).dropna()
    return L.clip(upper = cap) if cap is not None else L


def drawdown_stats(rets):
    """Largest fall of compounded value prod(1 + r) from its previous high, with peak, trough and recovery months."""
    value = (1 + rets).cumprod()
    dd = value / value.cummax() - 1
    trough = dd.idxmin()
    peak = value.loc[:trough].idxmax()
    after = value.loc[trough:]
    rec = after[after >= value.loc[peak]]
    return pd.Series({"Largest Drawdown": dd.min(), "Peak": f"{peak:%Y-%m}", "Trough": f"{trough:%Y-%m}",
                      "Recovery": f"{rec.index[0]:%Y-%m}" if len(rec) else "not recovered"}), dd


###
# inputs from Sections 1-5
###
#column labels teammates may use for the same quantity -> Section 6's label (matched case-insensitively)
COLUMN_ALIASES = {"own pay / netted pay": "own / netted", "net return (own p&l)": "net return (own)",
                  "net return (netted p&l)": "net return (netted)"}


def _normalize_labels(df):
    """Lower-case column and index labels and map known aliases, so differently labelled tables line up."""
    norm_ = lambda x: COLUMN_ALIASES.get(str(x).strip().lower(), str(x).strip().lower()).replace("–", "-")
    return df.rename(columns = norm_, index = norm_)


def _compare_frames(a, b):
    """Max absolute difference over the overlapping numeric cells of two Series/DataFrames, or None."""
    try:
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):
            a, b = a.rename("value"), b.rename("value")   #compare values, not Series names
        a, b = pd.DataFrame(a), pd.DataFrame(b)
        if not isinstance(a.index, pd.DatetimeIndex):
            a, b = _normalize_labels(a), _normalize_labels(b)
        rows, cols = a.index.intersection(b.index), a.columns.intersection(b.columns)
        if len(rows) == 0 or len(cols) == 0:
            return None
        d = (a.loc[rows, cols].apply(pd.to_numeric, errors = "coerce") - b.loc[rows, cols].apply(pd.to_numeric, errors = "coerce")).abs()
        return float(np.nanmax(d.to_numpy())) if d.notna().any().any() else None
    except Exception:
        return None


def gather_inputs(ns, names = None, file = None):
    """
    Collect Section 6's inputs from the notebook namespace (pass globals()), recomputing anything missing.

    Returns (SimpleNamespace, pd.DataFrame): the inputs, and a provenance table saying for each input whether it
    came from the notebook or a Section 6 fallback, with the max |difference| from Section 6's own recompute.
    """
    names = {**DEFAULT_NAMES, **(names or {})}
    def get(k):
        n = names[k]
        if isinstance(n, (list, tuple)):   #several tables (e.g. Section 4's early and holdout results): stack them
            parts = [ns[x] for x in n if isinstance(ns.get(x), (pd.DataFrame, pd.Series))]
            return pd.concat([pd.DataFrame(x) for x in parts]) if parts else None
        return ns.get(n)
    prov = []
    def note(key, source, check = ""):
        prov.append({"Input": key, "Notebook Variable": ", ".join(names[key]) if isinstance(names.get(key), (list, tuple)) else names.get(key, "-"), "Source": source, "Check vs Section 6 Recompute": check})
    def diff_note(x):
        return "no overlap to compare" if x is None else f"max |diff| = {x:.2e}" + ("" if x < 1e-6 else "  <-- DIFFERS")

    file = file or get("FILE") or DATA_FILE
    loaders = {"pods": lambda: pd.read_excel(file, sheet_name = "pod returns", index_col = "date", parse_dates = True),
               "descriptions": lambda: pd.read_excel(file, sheet_name = "descriptions").set_index("pod"),
               "platform": lambda: pd.read_excel(file, sheet_name = "platform pods").set_index("pod"),
               "market": lambda: pd.read_excel(file, sheet_name = "market", index_col = "date", parse_dates = True)}
    data = {}
    for key, load in loaders.items():
        val = get(key)
        if isinstance(val, pd.DataFrame):
            data[key] = val; note(key, "notebook")
        else:
            data[key] = load(); note(key, "fallback: loaded from data file")

    own_scaled, own_factors = scale_to_vol(data["pods"])
    scaled = get("scaled_pods")
    if isinstance(scaled, pd.DataFrame):
        note("scaled_pods", "notebook (Section 2.2)", diff_note(_compare_frames(scaled, own_scaled)))
    else:
        scaled = own_scaled; note("scaled_pods", "fallback: Section 6 recompute")
    factors = get("scale_factors")
    if isinstance(factors, pd.DataFrame):
        note("scale_factors", "notebook (Section 2.2)", diff_note(_compare_frames(factors, own_factors)))
    else:
        factors = own_factors; note("scale_factors", "fallback: Section 6 recompute")

    g = lambda s: norm.pdf(s) + s * norm.cdf(s)
    own_sq = brentq(lambda s: np.sqrt(N_PODS) * g(s) / g(np.sqrt(N_PODS) * s) - 1.25, 1e-6, 10)
    sq = get("s_quarter")
    if isinstance(sq, (float, np.floating)):
        note("s_quarter", "notebook (Section 1.2)", diff_note(abs(sq - own_sq)))
    else:
        sq = own_sq; note("s_quarter", "fallback: Section 6 recompute")

    platform_pods = list(data["platform"].index)
    unlev = scaled[platform_pods].mean(axis = 1)
    own_L = rolling_leverage(unlev)
    own_lev = (own_L * unlev.reindex(own_L.index)).loc["1978":"2025"]
    L_t = get("L_t")
    if isinstance(L_t, pd.Series):
        note("L_t", "notebook (Section 5.2)", diff_note(_compare_frames(L_t, own_L)))
    else:
        L_t = own_L; note("L_t", "fallback: Section 6 recompute")
    levered = get("levered")
    if isinstance(levered, pd.Series):
        note("levered", "notebook (Section 5.2)", diff_note(_compare_frames(levered, own_lev)))
    else:
        levered = own_lev; note("levered", "fallback: Section 6 recompute")

    own_31, own_32 = offer_table(scaled[platform_pods], hwm = False), offer_table(scaled[platform_pods], hwm = True)
    extras = {}
    for key, own in {"pay_31": own_31, "pay_32": own_32, "removal_results": None}.items():
        val = get(key)
        extras[key] = val
        if val is None:
            note(key, "MISSING: section not done yet" + ("" if own is None else "; Section 6 uses its own recompute"))
        elif own is None:
            note(key, "notebook", "shown as-is")
        else:
            note(key, "notebook", diff_note(_compare_frames(val, own)))

    inputs = SimpleNamespace(file = file, **data, scaled_pods = scaled, scale_factors = factors, s_quarter = sq,
                             platform_pods = platform_pods, unlev = unlev, L_t = L_t, levered = levered,
                             own_pay_31 = own_31, own_pay_32 = own_32, **extras)
    return inputs, pd.DataFrame(prov).set_index("Input")


###
# 6.1 evidence
###
def sharpe_evidence(S6, windows = WINDOWS):
    """Pod Sharpe ratios at 10% vol by window: all 153 pods vs. the 36 platform pods, and the platform's implied pod Sharpe."""
    rows = {}
    plat = S6.scaled_pods[S6.platform_pods]
    for label, (a, b) in windows.items():
        all_s = sharpe(S6.scaled_pods.loc[str(a):str(b)])
        plat_s = sharpe(plat.loc[str(a):str(b)])
        p = plat.loc[str(a):str(b)]
        corr = p.corr().to_numpy(); n = len(corr)
        rho = (corr.sum() - n) / (n * (n - 1))
        k = np.sqrt(n / (1 + (n - 1) * rho))
        n_years = len(p) / ANN
        rows[label] = {"Median Pod Sharpe (153)": all_s.median(),
                       "Median Pod Sharpe (36 Platform)": plat_s.median(),
                       "Mean Pod Sharpe (36 Platform)": plat_s.mean(),
                       "Platform Gross Sharpe": sharpe(p.mean(axis = 1)),
                       "Avg Pairwise Corr (Platform)": rho,
                       "Implied Pod Sharpe = Platform / k": sharpe(p.mean(axis = 1)) / k,
                       "SE of One Pod Sharpe": np.sqrt((1 + plat_s.median() ** 2 / 2) / n_years),
                       "SE of Mean of 36 (Indep.)": np.sqrt((1 + plat_s.mean() ** 2 / 2) / n_years / 36)}
    return pd.DataFrame(rows).T


def post_publication_sharpe(S6, start = 1975, end = 2025, min_months = 60):
    """Median pod Sharpe after each pod's publication year (pods with at least min_months after), all pods and platform pods."""
    pub = S6.descriptions["publication year"]
    out = {}
    for pod in S6.scaled_pods.columns:
        y = pub.get(pod)
        if pd.isna(y):
            continue
        r = S6.scaled_pods.loc[str(int(y) + 1):str(end), pod]
        if len(r) >= min_months:
            out[pod] = sharpe(r)
    s = pd.Series(out)
    return pd.Series({"Pods": len(s), "Median Post-Publication Sharpe (All)": s.median(),
                      "Median Post-Publication Sharpe (Platform)": s.reindex(S6.platform_pods).median()})


###
# 6.2 break-even additional return
###
def breakeven_model(S, n_pods = N_PODS, pay_rate = PAY_RATE, pod_vol = POD_VOL, rho = 0.0):
    """
    In the 1.1 model (Normal annual P&L, Sharpe S, pods with pairwise correlation rho), the extra gross return a
    per pod-year at which the investor's net under own-P&L pay equals the net under netted pay with a = 0.
    Amounts per $1 of platform capital.
    """
    mu, sig = S * pod_vol, pod_vol
    sig_p = sig * np.sqrt((1 + (n_pods - 1) * rho) / n_pods)
    epos = lambda m, s: s * (norm.pdf(m / s) + (m / s) * norm.cdf(m / s))
    target = mu - pay_rate * epos(mu, sig_p)
    f = lambda a: (mu + a) - pay_rate * epos(mu + a, sig) - target
    a = brentq(f, -1, 1)
    return pd.Series({"Pod Sharpe S": S, "Gross Return (a = 0)": mu,
                      "Netted Net Return (a = 0)": target,
                      "Own Net Return (a = 0)": mu - pay_rate * epos(mu, sig),
                      "Break-Even a": a,
                      "a / Gross Return": a / mu if mu > 0 else np.nan,
                      "Own Pay at a": pay_rate * epos(mu + a, sig)})


def breakeven_data(scaled_platform, windows = WINDOWS, bracket = (-0.2, 0.5)):
    """On the platform pods: extra return x per pod-year where own-pay net (with x) = netted net (x = 0), per window."""
    rows = {}
    for label, (a, b) in windows.items():
        base = window_stats(scaled_platform, a, b, "platform", False)
        own0 = window_stats(scaled_platform, a, b, "pod", False)
        f = lambda x: window_stats(scaled_platform, a, b, "pod", False, add_annual = x)["Net Return at 10% Vol"] - base["Net Return at 10% Vol"]
        x = brentq(f, *bracket)
        at = window_stats(scaled_platform, a, b, "pod", False, add_annual = x)
        rows[label] = {"Netted Net Return (x = 0)": base["Net Return at 10% Vol"],
                       "Own Net Return (x = 0)": own0["Net Return at 10% Vol"],
                       "Mean Pod-Year P&L (x = 0)": base["Mean Pod-Year P&L"],
                       "Break-Even x (per Pod-Year)": x,
                       "x / Mean Pod-Year P&L": x / base["Mean Pod-Year P&L"],
                       "Gross Sharpe at x": at["Gross Sharpe"],
                       "Implied Pod Sharpe Gain (x / 10%)": x / POD_VOL,
                       "Own Pay / Gross at x": at["Pay / Gross P&L"]}
    return pd.DataFrame(rows).T


###
# 6.3 does a pod's record persist?
###
def pnl_persistence(scaled, start, end, pods = None, pay_rate = PAY_RATE):
    """
    Year-to-year persistence of pod annual P&L: mean Spearman rank correlation across consecutive years (with t-stat),
    P(top half next year | top half this year), and the share of own-P&L pay that goes to pods losing money next year.
    """
    m = scaled.loc[str(start):str(end)]
    if pods is not None:
        m = m[pods]
    annual = annual_pnl(m)
    corrs, stay, pay_to_losers = [], [], []
    for t in range(len(annual) - 1):
        x, y = annual.iloc[t], annual.iloc[t + 1]
        corrs.append(spearmanr(x, y).correlation)
        top = x > x.median()
        stay.append((y[top] > y.median()).mean())
        pay = pay_rate * x.clip(lower = 0)
        pay_to_losers.append(pay[y < 0].sum() / pay.sum() if pay.sum() > 0 else np.nan)
    corrs = np.array(corrs)
    return pd.Series({"Year Pairs": len(corrs),
                      "Mean Rank Corr (t, t+1)": corrs.mean(),
                      "t-stat": corrs.mean() / (corrs.std(ddof = 1) / np.sqrt(len(corrs))),
                      "P(Top Half Next | Top Half)": np.mean(stay),
                      "Own Pay to Pods Losing Next Year": np.nanmean(pay_to_losers)})


###
# 6.4 / 6.5 platform designs
###
OFFER = {"name": "Offer", "pods": "platform", "teams": "pod", "hwm": False, "lev_window": 36, "lev_cap": None,
         "pay_rate": PAY_RATE, "removal": False}

#Section 4's removal rule (as declared in 4.1): each December, cut the 7 incumbents with the lowest trailing
#120-month Sharpe ratio of scaled returns; replace from off-platform pods at random; 500 draws, seed 36704
REMOVAL_RULE = {"lookback": 120, "n_cut": 7, "draws": 500, "seed": 36704}


def removal_paths(scaled, initial_pods, start, end, lookback = 120, n_cut = 7, draws = 500, seed = 36704):
    """
    Monthly returns of each platform slot under the Section 4 removal rule, one panel per random draw.

    Mirrors projectutils.cutting_results: the window starts with initial_pods; each December except the last,
    if every pod has a full trailing record, the n_cut incumbents with the lowest trailing `lookback`-month Sharpe
    ratio are cut (ties by column order) and replaced by off-platform pods in a random order, holding from January.

    Returns (np.ndarray, pd.DatetimeIndex): returns of shape (draws, months, slots), and the months
    """
    window = scaled.loc[str(start):str(end)]
    cols = list(scaled.columns)
    R = window.to_numpy()
    trailing = scaled.rolling(lookback)
    score = (trailing.mean() / trailing.std()).reindex(window.index).to_numpy()
    rng = np.random.default_rng(np.random.SeedSequence([seed, start]))
    roster = np.tile([cols.index(p) for p in initial_pods], (draws, 1))
    rows = np.arange(draws)[:, None]
    out = np.empty((draws, len(window), roster.shape[1]))
    years = window.index.year
    last_year = years.max()
    for y in np.unique(years):
        m = np.where(years == y)[0]
        out[:, m, :] = R[m][:, roster].transpose(1, 0, 2)
        sc = score[m[-1]]
        if y == last_year or not np.isfinite(sc).all():
            continue
        cut = np.lexsort((roster, sc[roster]), axis = 1)[:, :n_cut]
        priority = rng.random((draws, len(cols)))
        priority[rows, roster] = np.inf
        roster[rows, cut] = priority.argsort(axis = 1)[:, :n_cut]
    return out, window.index


def _design_paths(d, S6, start, end):
    """Slot returns over the window (one DataFrame per draw) and the unlevered history used to set leverage."""
    pods = S6.platform_pods if d["pods"] == "platform" else (list(S6.scaled_pods.columns) if d["pods"] == "all" else list(d["pods"]))
    if not d["removal"]:
        scaled = S6.scaled_pods[pods]
        return [(scaled.loc[str(start):str(end)], scaled.mean(axis = 1))], len(pods)
    if len(pods) == S6.scaled_pods.shape[1]:
        raise ValueError("a removal rule needs off-platform pods to replace from")
    if not (isinstance(d["teams"], str) and d["teams"] in ("pod", "platform")):
        raise ValueError("with a removal rule, pay teams must be 'pod' (each slot) or 'platform'")
    rule = {**REMOVAL_RULE, **(d["removal"] if isinstance(d["removal"], dict) else {})}
    panels, dates = removal_paths(S6.scaled_pods, pods, start, end, **rule)
    #before the window the platform holds its starting pods, so leverage has a 36-month history at the start
    warmup = S6.scaled_pods[pods].loc[:str(start - 1)].mean(axis = 1)
    paths = []
    for k in range(panels.shape[0]):
        slots = pd.DataFrame(panels[k], index = dates, columns = [f"slot {i}" for i in range(panels.shape[2])])
        paths.append((slots, pd.concat([warmup, slots.mean(axis = 1)])))
    return paths, len(pods)


def _evaluate_path(slots, unlev, d, S6, start, end):
    L = rolling_leverage(unlev, window = d["lev_window"], cap = d["lev_cap"])
    lev = (L * unlev.reindex(L.index)).loc[str(start):str(end)]
    dd, _ = drawdown_stats(lev)
    ws = window_stats(slots, start, end, d["teams"], d["hwm"], pay_rate = d["pay_rate"], descriptions = S6.descriptions)
    mkt = S6.market["Mkt-RF"].reindex(lev.index)
    return {"Net Return at 10% Vol": ws["Net Return at 10% Vol"],
            "Gross Sharpe": ws["Gross Sharpe"],
            "Pay / Gross P&L": ws["Pay / Gross P&L"],
            "Largest Drawdown (Levered, Before Pay)": dd["Largest Drawdown"],
            "DD Peak": dd["Peak"], "DD Trough": dd["Trough"], "DD Recovery": dd["Recovery"],
            "Levered Vol": lev.std() * np.sqrt(ANN),
            "Worst Month": lev.min(),
            "Avg Leverage": L.loc[lev.index].mean(),
            "Max Leverage": L.loc[lev.index].max(),
            "Beta to Mkt-RF": np.polyfit(mkt.to_numpy(), lev.to_numpy(), 1)[0]}, lev


def run_design(design, S6, start = 2005, end = 2025):
    """
    Investor net return at 10% platform vol and the levered platform's record (before pay) for one design.

    design keys (missing ones default to the offer): pods ('platform', 'all' or a list), teams ('pod', 'platform',
    'theme' or a Series), hwm, lev_window, lev_cap, pay_rate, removal (False, True for the Section 4 rule, or a dict
    overriding REMOVAL_RULE). With a removal rule the figures are means over the random replacement draws; the
    drawdown is the median draw's (its dates shown), with its 10th-90th percentile range.
    """
    d = {**OFFER, **design}
    paths, n_pods = _design_paths(d, S6, start, end)
    stats = pd.DataFrame([_evaluate_path(slots, unlev, d, S6, start, end)[0] for slots, unlev in paths])
    dd = stats["Largest Drawdown (Levered, Before Pay)"]
    median_draw = (dd - dd.median()).abs().idxmin()
    row = stats.loc[median_draw].copy()
    for c in ["Net Return at 10% Vol", "Gross Sharpe", "Pay / Gross P&L", "Levered Vol", "Worst Month", "Avg Leverage", "Beta to Mkt-RF"]:
        row[c] = stats[c].mean()
    row["Max Leverage"] = stats["Max Leverage"].max()
    row["Largest Drawdown (Levered, Before Pay)"] = dd.median()
    out = pd.Series({"Pods": n_pods, "Draws": len(stats), **row.to_dict(),
                     "Drawdown 10th Pct": dd.quantile(0.10), "Drawdown 90th Pct": dd.quantile(0.90),
                     "Net Return 10th Pct": stats["Net Return at 10% Vol"].quantile(0.10),
                     "Net Return 90th Pct": stats["Net Return at 10% Vol"].quantile(0.90)}, name = d["name"])
    return out


def design_table(designs, S6, start = 2005, end = 2025):
    """run_design for each design, one row per design."""
    return pd.DataFrame([run_design(d, S6, start, end) for d in designs])


def levered_path(design, S6, start = 2005, end = 2025):
    """Monthly levered return (before pay) of a design over the window, for plotting (median-drawdown draw if random)."""
    d = {**OFFER, **design}
    paths, _ = _design_paths(d, S6, start, end)
    results = [_evaluate_path(slots, unlev, d, S6, start, end) for slots, unlev in paths]
    dds = pd.Series([r[0]["Largest Drawdown (Levered, Before Pay)"] for r in results])
    return results[(dds - dds.median()).abs().idxmin()][1].rename(d["name"])


###
# saving and comparing runs
###
def _flatten(results):
    flat = {}
    for key, obj in results.items():
        if isinstance(obj, pd.DataFrame):
            for r in obj.index:
                for c in obj.columns:
                    flat[f"{key} | {r} | {c}"] = obj.loc[r, c]
        elif isinstance(obj, pd.Series):
            for r in obj.index:
                flat[f"{key} | {r}"] = obj.loc[r]
        else:
            flat[key] = obj
    out = {}
    for k, v in flat.items():
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        out[k] = v if isinstance(v, (int, float, str, bool)) or v is None else str(v)
    return out


def save_results(results, path, tag):
    """Save a dict of DataFrames / Series / scalars as flat JSON, tagged with the run name."""
    with open(path, "w", encoding = "utf-8") as f:
        json.dump({"tag": tag, "results": _flatten(results)}, f, indent = 1)
    return path


def compare_results(path_a, path_b, tol = 1e-4):
    """Side-by-side table of two saved runs: every key, both values, the difference, and a flag where they disagree."""
    a, b = (json.load(open(p, encoding = "utf-8")) for p in (path_a, path_b))
    ra, rb = a["results"], b["results"]
    rows = []
    for k in sorted(set(ra) | set(rb)):
        va, vb = ra.get(k), rb.get(k)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool):
            diff = vb - va
            flag = abs(diff) > tol
        else:
            diff = None
            flag = va != vb
        rows.append({"Result": k, a["tag"]: va, b["tag"]: vb, "Difference": diff, "Differs": flag})
    return pd.DataFrame(rows).set_index("Result")
