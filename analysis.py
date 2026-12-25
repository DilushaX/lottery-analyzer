"""Expanding-window experiments with prespecified fair-draw nulls."""

import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
from scipy.stats import binomtest, hypergeom
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from draws import SIGNS, dt

SEED = 36266
SIM = 10000


def holm(p):
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(np.array(p)[order] * np.arange(len(p), 0, -1))
    )
    return adjusted.tolist()


def tail(null, obs):
    return (1 + int(np.sum(null >= obs - 1e-9))) / (len(null) + 1)


def diagnostics(y, w, b):
    rng = np.random.default_rng(SEED)
    n = len(y)

    def stats(z):
        counts = np.bincount(z, minlength=12)
        wd = np.bincount(w * 12 + z, minlength=84).reshape(7, 12)
        e = np.outer(wd.sum(1), counts) / n
        streak = (z[:-1] == z[1:]).sum()
        binary = z < 6
        runs = 1 + (binary[:-1] != binary[1:]).sum()
        return [
            np.sum((counts - n / 12) ** 2),
            np.sum((wd - e) ** 2 / np.where(e, e, 1)),
            abs(streak - (n - 1) / 12),
            abs(runs - (n + 1) / 2),
        ]

    actual = stats(y)
    samples = np.array([stats(rng.integers(12, size=n)) for _ in range(SIM)])
    ps = [tail(col, v) for col, v in zip(samples.T, actual)]

    # Conditional permutations preserve all four numbers in each draw.
    def shift(z):
        h = n // 2
        return np.sum((z[:h].mean(0) - z[h:].mean(0)) ** 2)

    ps.append(
        tail(np.array([shift(b[rng.permutation(n)]) for _ in range(1999)]), shift(b))
    )
    # Simulate four distinct numbers per draw using sequential skipping.
    obs = np.sum((b.sum(0) - 4 * n / 62) ** 2)
    sims = []
    for _ in range(SIM // 100):
        a = rng.integers(62, size=(100, n, 1), dtype=np.int16)
        for j in range(1, 4):
            x = rng.integers(62 - j, size=(100, n), dtype=np.int16)
            for old in np.sort(a, axis=2).transpose(2, 0, 1):
                x += x >= old
            a = np.concatenate([a, x[:, :, None]], axis=2)
        counts = np.bincount(
            (a + 62 * np.arange(100)[:, None, None]).ravel(), minlength=6200
        ).reshape(100, 62)
        sims.extend(((counts - 4 * n / 62) ** 2).sum(1))
    ps.append(tail(np.array(sims), obs))
    return list(
        zip(
            [
                "Sign uniformity",
                "Weekday × sign",
                "Lag 1 • repeated sign",
                "Runs • first six vs last six signs",
                "Number mix • first vs second half",
                "Number uniformity",
            ],
            ps,
            holm(ps),
        )
    )


def reservoir(seq):
    """Fixed LSTM gates. Only the supervised readout is fitted."""
    rng = np.random.default_rng(SEED)
    weights = rng.normal(0, 0.35, (12 + 20, 80))
    cell = np.zeros(20)
    h = cell.copy()
    out = [h]
    for x in seq:
        f, i, o, g = np.split(np.r_[x, h] @ weights, 4)
        cell = cell / (1 + np.exp(-f - 1)) + np.tanh(g) / (1 + np.exp(-i))
        h = np.tanh(cell) / (1 + np.exp(-o))
        out.append(h)
    return np.array(out)


def estimates(y, w, b, start):
    n = len(y)
    one = np.eye(12)[y]
    freq = np.ones(12)
    weekly = np.ones((7, 12))
    mark = np.ones((12, 12))
    balls = np.ones((7, 62))
    p = {name: [] for name in ["Frequency", "Weekday", "Markov", "Bayesian"]}
    picks = []
    features = []
    inclusion = []
    for t, d in enumerate(w):
        q = freq / freq.sum()
        p["Frequency"].append(q)
        p["Weekday"].append(weekly[d] / weekly[d].sum())
        prior = mark[y[t - 1]] if t else freq
        p["Markov"].append(prior / prior.sum())
        p["Bayesian"].append((weekly[d] - 1 + 60 * q) / (weekly[d].sum() - 12 + 60))
        # Beta(1,14.5) marginal prior per ball, expected total = 4
        marginal = balls[d] / ((balls[d].sum() - 62) / 4 + 15.5)
        inclusion.append(marginal)
        picks.append(np.argsort(-marginal, kind="stable")[:4] + 1)
        features.append(
            np.r_[
                np.eye(7)[d],
                one[t - 1] if t else np.zeros(12),
                one[max(0, t - 30) : t].sum(0) / 30,
            ]
        )
        if t < n:
            if t:
                mark[y[t - 1], y[t]] += 1
            freq[y[t]] += 1
            weekly[d, y[t]] += 1
            balls[d] += b[t]
    X = np.array(features)
    memory = reservoir(one)
    for name, model, x in [
        ("Logistic", LogisticRegression(max_iter=300), X),
        (
            "Forest",
            RandomForestClassifier(
                n_estimators=64, min_samples_leaf=15, random_state=SEED
            ),
            X,
        ),
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=15,
                max_depth=2,
                learning_rate=0.08,
                n_jobs=1,
                random_state=SEED,
            ),
            X,
        ),
        ("LSTM readout", LogisticRegression(max_iter=300), memory),
    ]:
        probs = np.zeros((n + 1, 12))
        for t in range(start, n + 1, 60):
            labels, codes = np.unique(y[:t], return_inverse=True)
            if len(labels) < 2:
                probs[t : t + 60] = 1 / 12
                continue
            model.fit(x[:t], codes)
            probs[t : t + 60, labels] = model.predict_proba(x[t : t + 60])
        p[name] = (probs + 0.0001) / (probs.sum(1, keepdims=True) + 0.0012)
    return {k: np.array(v) for k, v in p.items()}, np.array(picks), inclusion[-1]


def run(rows):
    n = len(rows)
    if n < 120:
        raise ValueError("Need at least 120 draws")
    y = np.array([SIGNS.index(r[2]) for r in rows])
    dates = [dt.date.fromisoformat(r[1]) for r in rows]
    nxt = dates[-1] + dt.timedelta(days=1)
    w = np.array([d.weekday() for d in dates + [nxt]])
    b = np.zeros((n, 62), dtype=np.int8)
    b[np.arange(n)[:, None], np.array([r[3:] for r in rows]) - 1] = 1
    start = int(0.70 * n)
    cut = int(0.85 * n)
    m = n - cut
    p, picks, inc = estimates(y, w, b, start)
    from rankers import fit

    first = max(50, min(start, n - 1000))
    signs = np.eye(12)[y]
    trace = dates + [nxt]
    number_models = fit(b, signs, trace, first, SEED)
    p.update(fit(signs, b, trace, start, SEED))
    rank = {k: np.argsort(-a, axis=1, kind="stable") for k, a in p.items()}
    val = {k: float(np.mean(r[start:cut, 0] == y[start:cut])) for k, r in rank.items()}
    selected = max(val, key=val.get)
    rng = np.random.default_rng(SEED)
    null = rng.binomial(m, 1 / 12, SIM)
    scores = []
    history = []
    for k, a in p.items():
        r = rank[k]
        hit = r[cut:n, 0] == y[cut:]
        h = int(hit.sum())
        ci = binomtest(h, m).proportion_ci()
        scores.append(
            dict(
                model=k,
                validation=val[k],
                hits=h,
                accuracy=h / m,
                lo=ci.low,
                hi=ci.high,
                top3=float((r[cut:n, :3] == y[cut:, None]).any(1).mean()),
                loss=float(-np.log(a[np.arange(cut, n), y[cut:]]).mean()),
                brier=float(((a[cut:n] - np.eye(12)[y[cut:]]) ** 2).sum(1).mean()),
                p=binomtest(h, m, 1 / 12, alternative="greater").pvalue,
                mc=tail(null, h),
            )
        )
    pmf = hypergeom.pmf(np.arange(5), 62, 4, 4)
    chance = rng.multinomial(m, pmf, SIM) @ np.arange(5)
    cards = []
    ranks = {}
    for name, probs in number_models.items():
        ids = np.argsort(-probs, axis=1, kind="stable")[:, :4]
        ranks[name] = ids + 1
        allhits = np.take_along_axis(b, ids[:n], axis=1).sum(1)
        testhits = allhits[cut:]
        cards.append(
            dict(
                name=name,
                validation=float(allhits[start:cut].mean()),
                mean=float(testhits.mean()),
                any=float((testhits > 0).mean()),
                two=float((testhits >= 2).mean()),
                brier=float(((probs[cut:n] - b[cut:]) ** 2).mean()),
                p=tail(chance, testhits.sum()),
                distribution=np.bincount(testhits, minlength=5).tolist(),
                windows=[
                    float(allhits[-size:].mean()) if size <= n - first else None
                    for size in (100, 500, 1000)
                ],
            )
        )
    best = max(cards, key=lambda r: (r["validation"], r["name"] == "Equal blend"))
    picks = ranks[best["name"]]
    inc = number_models[best["name"]][-1]
    hits = b[np.arange(cut, n)[:, None], picks[cut:n] - 1].sum(1)
    adj = holm([s["p"] for s in scores] + [s["p"] for s in cards])
    for s, v in zip(scores + cards, adj):
        s["adjusted"] = v
    ballp = best["p"]
    signhit = rank[selected][cut:n, 0] == y[cut:]
    joint = int(((hits == 4) & signhit).sum())
    detail = [
        [
            rows[t][1],
            *sorted(picks[t].tolist()),
            SIGNS[rank[selected][t, 0]],
            *rows[t][3:],
            rows[t][2],
            int(hits[t - cut]),
            int(signhit[t - cut]),
        ]
        for t in range(cut, n)
    ]
    for t in range(cut, n):
        history.append(
            [
                *rows[t][:3],
                int(hits[t - cut]),
                " ".join(map(str, picks[t])),
                *[SIGNS[r[t, 0]] for r in rank.values()],
            ]
        )
    return dict(
        rows=rows,
        signs=SIGNS,
        start=start,
        cut=cut,
        selected=selected,
        scores=scores,
        history=history,
        next=str(nxt),
        forecast={k: v[-1].tolist() for k, v in p.items()},
        inclusion=inc.tolist(),
        ballHits=float(hits.mean()),
        ballP=ballp,
        ballAdj=best["adjusted"],
        ballModels=cards,
        ballModel=best["name"],
        joint=joint,
        detail=detail,
        numberForecast={k: v[-1].tolist() for k, v in number_models.items()},
        diagnostics=diagnostics(y, w[:-1], b),
    )
