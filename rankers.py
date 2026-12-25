"""Shared candidate features, independent fits for balls and zodiac signs."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from itertools import combinations


def design(target, context, dates):
    n, k = target.shape
    hits = np.zeros(k)
    lag = np.zeros(k)
    last = np.full(k, -1)
    week = np.zeros((7, k))
    month = np.zeros((12, k))
    trans = np.zeros((k, k))
    cross = np.zeros((context.shape[1], k))
    paired = np.zeros((k, k))
    triples = {}
    out = []
    for t, date in enumerate(dates):
        wd = date.weekday()
        mo = date.month - 1
        before = target[t - 1] if t else np.zeros(k)
        prev = np.flatnonzero(before)
        prior = context[t - 1] if t else np.zeros(context.shape[1])
        trip = sum(
            (triples.get(pair, np.zeros(k)) for pair in combinations(prev, 2)),
            np.zeros(k),
        )
        fields = [
            hits / max(t, 1),
            week[wd] / (t / 7 + 1),
            month[mo] / (t / 12 + 1),
            np.log1p(t - last),
            lag,
            before @ trans,
            prior @ cross,
            before @ paired,
            trip,
        ]
        fields.extend(
            target[t - d] if t >= d else np.zeros(k) for d in (1, 2, 3, 7, 14, 30)
        )
        for days in (7, 30, 90, 180, 365):
            l = t
            while l and (date - dates[l - 1]).days <= days:
                l -= 1
            fields.append(target[l:t].sum(axis=0) / max(1, t - l))
        out.append(np.stack(fields, axis=1))
        if t == n:
            break
        now = target[t]
        trans += np.outer(before, now)
        cross += np.outer(prior, now)
        paired += np.outer(now, now) - np.diag(now)
        active = np.flatnonzero(now)
        for pair in combinations(active, 2):
            arr = triples.setdefault(pair, np.zeros(k))
            arr += now
            arr[list(pair)] -= 1
        last[active] = t
        hits += now
        week[wd] += now
        month[mo] += now
        lag = 0.94 * lag + now
    return np.asarray(out, dtype=np.float32)


def fit(target, context, dates, first, seed):
    x = design(target, context, dates)
    n, k = target.shape
    count = int(target[0].sum())
    models = {
        "Ridge logistic": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.005, max_iter=150)
        ),
        "Extra trees": ExtraTreesClassifier(
            n_estimators=32,
            max_depth=8,
            min_samples_leaf=40,
            random_state=seed,
            n_jobs=1,
        ),
        "Boosted rank": XGBClassifier(
            n_estimators=35,
            max_depth=3,
            learning_rate=0.055,
            subsample=0.85,
            reg_lambda=5,
            random_state=seed,
            n_jobs=1,
            tree_method="hist",
        ),
    }
    ans = {}
    for name, model in models.items():
        a = np.full((n + 1, k), count / k)
        for t in range(first, n + 1, 120):
            train = x[30:t].reshape(-1, x.shape[2])
            labels = target[30:t].ravel()
            if len(np.unique(labels)) < 2:
                continue
            model.fit(train, labels)
            z = x[t : t + 120].reshape(-1, x.shape[2])
            p = model.predict_proba(z)[:, 1].reshape(-1, k).astype(float) + 1e-8
            p *= count / p.sum(1, keepdims=True)
            a[t : t + 120] = p
        ans[name] = a
    ans["Equal blend"] = np.mean(list(ans.values()), axis=0)
    if count == 4:
        for name, j in [
            ("Legacy weekday", 1),
            ("Recent 90 days", 17),
            ("Pair affinity", 7),
            ("Triplet affinity", 8),
            ("Transitions", 5),
        ]:
            raw = x[:, :, j].astype(float)
            prior = 0.03 if j in (1, 17) else 3
            raw += prior
            ans[name] = raw * count / raw.sum(1, keepdims=True)
        # Preserve the original weekday ranking and Beta-smoothed marginals.
        freq = np.ones((7, k))
        for t, d in enumerate(dates):
            h = freq[d.weekday()]
            ans["Legacy weekday"][t] = h * 4 / h.sum()
            if t < n:
                h += target[t]
    for scores in ans.values():
        # Shrink extreme marginal scores toward uniform while retaining order.
        peak = scores.max(axis=1, keepdims=True)
        ratio = np.minimum(1, (0.999 - count / k) / np.maximum(peak - count / k, 1e-9))
        scores[:] = count / k + (scores - count / k) * ratio
    return ans
