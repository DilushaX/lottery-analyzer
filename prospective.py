"""Save one immutable set of picks per model and date, then score on arrival."""

import datetime as dt
import csv, io
from draws import SIGNS


def audit(d, path, now):
    header = ["Created", "Date", "Task", "Model", "Pick", "Actual", "Hits"]
    log = list(csv.reader(io.StringIO(path.read_text()))) if path.exists() else [header]
    known = {r[1]: r for r in d["rows"]}
    target = dt.date.fromisoformat(d["next"])
    if (
        target == now.date()
        and now.hour < 20
        or target == now.date() + dt.timedelta(days=1)
    ) and not any(r[1] == d["next"] for r in log):
        for kind, models in [("Numbers", d["numberForecast"]), ("Sign", d["forecast"])]:
            for name, values in models.items():
                if kind == "Numbers":
                    picks = sorted(range(1, 63), key=lambda i: -values[i - 1])[:4]
                    pick = " ".join(map(str, sorted(picks)))
                else:
                    pick = SIGNS[values.index(max(values))]
                log.append(
                    [
                        now.isoformat(timespec="minutes"),
                        d["next"],
                        kind,
                        name,
                        pick,
                        "",
                        "",
                    ]
                )
    for row in log[1:]:
        actual = known.get(row[1])
        if actual:
            row[5] = (
                " ".join(map(str, actual[3:])) if row[2] == "Numbers" else actual[2]
            )
            row[6] = str(len(set(row[4].split()) & set(row[5].split())))
    return log
