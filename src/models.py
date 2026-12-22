"""
The statistics, in one place.

Counterfactual = "what ridership would have been on a normal-air day with the same hour,
weekday, weather and point in the season". We learn that from the days WITHOUT smoke,
then predict the smoke days and compare.

Model (Poisson regression, because rides are counts):
    log E[rides_h] = a_(hour of week) + f(day) + b * weather_h + g * holiday_h
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrix

# Imported as cfg, not C: patsy formulas use C(...) for categories, and a module
# named C in this file would shadow it.
from . import config as cfg
from .utils import AQI_CATEGORIES


def rhs(spline_df=cfg.SPLINE_DF, weather=True, school=False, extra=None):
    """Right-hand side of the model formula (the predictors)."""
    terms = [
        "C(how, levels=list(range(168)))",                        # 168 hour-of-week baselines
        f"cr(day_index, df={spline_df}, constraints='center')",   # smooth seasonal trend
    ]
    if weather:
        terms += [
            "I(temp_f - 70)", "I((temp_f - 70) ** 2)",            # too hot or too cold both cut rides
            "rain_flag", "np.log1p(precip_mm)", "np.log1p(precip_mm_lag1)",
            "wind_mph", "rh",
        ]
    terms.append("holiday")
    if school:
        terms.append("school_day")
    if extra:
        terms += list(extra)
    return " + ".join(terms)


def design(df, formula):
    return dmatrix(formula, df, return_type="dataframe", NA_action="raise")


def poisson_irls(X, y, w=None, beta0=None, maxit=60, tol=1e-10):
    """Fit a Poisson regression by iteratively reweighted least squares.

    Same answer as statsmodels' GLM (tests/test_core.py checks this), but faster, which
    matters when we refit hundreds of times in the bootstrap. Least squares via lstsq
    handles redundant columns safely.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    eta = np.log((y + y.mean()) / 2 + 0.1) if beta0 is None else X @ beta0
    dev_old = np.inf
    beta = beta0
    for _ in range(maxit):
        mu = np.exp(np.clip(eta, -30, 30))
        z = eta + (y - mu) / mu
        sw = np.sqrt(w * mu)
        beta, *_ = np.linalg.lstsq(X * sw[:, None], z * sw, rcond=None)
        eta = X @ beta
        mu = np.exp(np.clip(eta, -30, 30))
        ylogy = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0)
        dev = 2 * np.sum(w * (ylogy - (y - mu)))
        if abs(dev_old - dev) <= tol * (abs(dev) + 0.1):
            break
        dev_old = dev
    return beta


class Counterfactual:
    """Fit on normal days, predict every hour."""

    def __init__(self, df, train_mask, formula):
        self.df = df.reset_index(drop=True)
        self.formula = formula
        self.X = design(self.df, formula).to_numpy()
        self.y = self.df["rides"].to_numpy(dtype=float)
        self.train = np.asarray(train_mask, dtype=bool)
        self.beta = poisson_irls(self.X[self.train], self.y[self.train])
        self.mu = np.exp(self.X @ self.beta)
        t = pd.DataFrame({"date": self.df["date"].to_numpy()[self.train],
                          "y": self.y[self.train], "mu": self.mu[self.train]})
        daily = t.groupby("date")[["y", "mu"]].sum()
        # How far each normal day landed from the model: the day-to-day noise we must beat.
        self.day_log_resid = np.log(daily["y"] / daily["mu"])


def bootstrap(models, target_mask, reps=cfg.BOOTSTRAP_REPS, seed=cfg.RANDOM_SEED):
    """Uncertainty for the counterfactual, shared across series so differences are paired.

    Each repetition (1) resamples the normal days with replacement, within weekday, and
    refits; (2) multiplies each target day by the leftover error of a randomly chosen
    normal day of the same kind (weekday or weekend). So the interval answers: "how far
    from the model could a NORMAL day have landed?" A smoke day outside it is not noise.
    """
    m0 = next(iter(models.values()))
    dates = pd.to_datetime(m0.df["date"]).to_numpy()
    train_days = pd.DatetimeIndex(sorted(pd.unique(dates[m0.train])))
    dows = np.asarray(train_days.dayofweek)
    rows_by_day = {d: np.where((dates == d.to_datetime64()) & m0.train)[0] for d in train_days}

    target_idx = np.where(np.asarray(target_mask, dtype=bool))[0]
    tdays = pd.DatetimeIndex(sorted(pd.unique(dates[target_idx])))
    day_pos = tdays.get_indexer(pd.DatetimeIndex(dates[target_idx]))
    holiday = pd.Series(m0.df["holiday"].to_numpy(), index=pd.DatetimeIndex(dates)).groupby(level=0).max()
    is_wkend = lambda ds: (np.asarray(ds.dayofweek) >= 5) | (holiday.reindex(ds).fillna(0).to_numpy() > 0)
    train_wkend = is_wkend(train_days)
    target_wkend = is_wkend(tdays)

    rng = np.random.default_rng(seed)
    out = {s: np.empty((reps, len(target_idx))) for s in models}
    for b in range(reps):
        picked = np.concatenate([rng.choice(train_days[dows == k], size=int((dows == k).sum()), replace=True)
                                 for k in range(7) if (dows == k).any()])
        counts = pd.Series(picked).value_counts()
        rows = np.concatenate([rows_by_day[d] for d in counts.index])
        wts = np.concatenate([np.full(len(rows_by_day[d]), counts[d]) for d in counts.index])
        noise_days = pd.DatetimeIndex([rng.choice(train_days[train_wkend == tw]) for tw in target_wkend])
        for s, m in models.items():
            beta = poisson_irls(m.X[rows], m.y[rows], w=wts, beta0=m.beta, maxit=25)
            mu_t = np.exp(m.X[target_idx] @ beta)
            resid = m.day_log_resid.reindex(noise_days).to_numpy()
            out[s][b] = mu_t * np.exp(resid[day_pos])
    return out, target_idx


def change_summary(actual, expected, draws):
    """Percent change vs normal, with a 95% interval from the bootstrap draws."""
    a, e = float(np.sum(actual)), float(np.sum(expected))
    sims = a / draws.sum(axis=1) - 1
    return {"actual": a, "expected": e, "change": a / e - 1,
            "ci_low": float(np.percentile(sims, 2.5)), "ci_high": float(np.percentile(sims, 97.5)),
            "rides_missing": e - a}


def dose_response(df, controls):
    """Percent change in rides in each AQI category vs 'Good', holding time and weather fixed.

    Standard errors are clustered by day: hours within one day share surprises (a street
    fair, a subway outage), so they are not 24 independent pieces of evidence.
    """
    d = df.dropna(subset=["aqi_cat"]).copy()
    cats = [c for c in AQI_CATEGORIES if (d["aqi_cat"] == c).any()]
    d["aqi_cat"] = pd.Categorical(d["aqi_cat"], categories=cats)
    groups = pd.factorize(d["date"])[0]
    res = smf.glm(f"rides ~ C(aqi_cat, Treatment('Good')) + {controls}", data=d,
                  family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": groups})
    rows = []
    for c in cats:
        n_hours = int((d["aqi_cat"] == c).sum())
        n_days = int(d.loc[d["aqi_cat"] == c, "date"].nunique())
        if c == "Good":
            rows.append(dict(category=c, change=0.0, ci_low=0.0, ci_high=0.0, n_hours=n_hours, n_days=n_days))
            continue
        name = f"C(aqi_cat, Treatment('Good'))[T.{c}]"
        b, se = res.params[name], res.bse[name]
        rows.append(dict(category=c, change=np.exp(b) - 1, ci_low=np.exp(b - 1.96 * se) - 1,
                         ci_high=np.exp(b + 1.96 * se) - 1, n_hours=n_hours, n_days=n_days))
    return pd.DataFrame(rows)


def per_doubling(df, controls):
    """Continuous version: percent change in rides each time PM2.5 doubles."""
    d = df.dropna(subset=["pm25"]).copy()
    groups = pd.factorize(d["date"])[0]
    res = smf.glm(f"rides ~ np.log2(pm25 + 1) + {controls}", data=d,
                  family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": groups})
    b, se = res.params["np.log2(pm25 + 1)"], res.bse["np.log2(pm25 + 1)"]
    return {"change": np.exp(b) - 1, "ci_low": np.exp(b - 1.96 * se) - 1, "ci_high": np.exp(b + 1.96 * se) - 1}
