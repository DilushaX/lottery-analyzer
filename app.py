"""Local dashboard builder and daily refresh service."""

import argparse, csv, json, time, threading, webbrowser, datetime as dt, os, io, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from openpyxl import Workbook
from analysis import run
from draws import ROOT, HEADER, collect, dbrows, readcsv, SIGNS

OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)
SL = dt.timezone(dt.timedelta(hours=5, minutes=30))


def atomic(name, raw):
    path = OUT / name
    temp = path.with_suffix(".tmp")
    temp.write_bytes(raw)
    os.replace(temp, path)


def ledger(d):
    path = OUT / "forward.csv"
    old = (
        list(csv.reader(io.StringIO(path.read_text())))
        if path.exists()
        else [["created_SL", "target", "model", "prediction", "actual", "hit"]]
    )
    if len(old[0]) == 6:
        old[0].extend(["numbers", "result_numbers", "matches", "numbers_saved_SL"])
        for row in old[1:]:
            row.extend([""] * 4)
    if len(old[0]) == 10:
        old[0].append("number_model")
        for row in old[1:]:
            row.append("Legacy weekday")
    lookup = {r[1]: r for r in d["rows"]}
    for row in old[1:]:
        if row[1] in lookup:
            result = lookup[row[1]]
            row[4] = result[2]
            row[7] = " ".join(map(str, result[3:]))
            if row[6]:
                row[8] = str(len(set(row[6].split()) & set(row[7].split())))
            row[5] = str(int(row[3] == row[4]))
    now = dt.datetime.now(SL)
    target = dt.date.fromisoformat(d["next"])
    if (
        (target > now.date() or (target == now.date() and now.hour < 20))
        and target <= now.date() + dt.timedelta(days=1)
        and not any(r[1] == str(target) for r in old)
    ):
        k = d["selected"]
        v = d["forecast"][k]
        old.append(
            [
                now.isoformat(timespec="minutes"),
                str(target),
                k,
                SIGNS[v.index(max(v))],
                "",
                "",
            ]
        )
    if target == now.date() + dt.timedelta(days=1) or (
        target == now.date() and now.hour < 20
    ):
        for row in old[1:]:
            if row[1] == str(target):
                if len(row) == 6:
                    row.extend([""] * 4)
                if not row[6]:
                    best = sorted(range(1, 63), key=lambda i: -d["inclusion"][i - 1])[
                        :4
                    ]
                    row[6] = " ".join(map(str, sorted(best)))
                    row[9] = now.isoformat(timespec="minutes")
    for row in old[1:]:
        if len(row) == 10:
            row.append(d["ballModel"])
    buf = io.StringIO()
    csv.writer(buf).writerows(old)
    atomic("forward.csv", buf.getvalue().encode())
    return old


def build(rows):
    return publish(rows, run(rows))


def publish(rows, d):
    from prospective import audit

    log = audit(d, OUT / "prospective.csv", dt.datetime.now(SL))
    buf = io.StringIO()
    csv.writer(buf).writerows(log)
    atomic("prospective.csv", buf.getvalue().encode())
    d["prospective"] = log
    d["forward"] = ledger(d)
    doc = (
        (ROOT / "dashboard.html")
        .read_text(encoding="utf8")
        .replace(
            "__DRAW_DATA__", json.dumps(d, allow_nan=False).replace("<", "\\u003c")
        )
    )
    book = Workbook()
    book.remove(book.active)

    def sheet(name, header, rows):
        ws = book.create_sheet(name)
        ws.append(header)
        for row in rows:
            ws.append(list(row))
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = max(
                14, len(str(col[0].value)) + 3
            )

    sheet(
        "Number models",
        [
            "Rule",
            "Validation",
            "Test",
            "One or more",
            "Two or more",
            "Brier",
            "MC p",
            "Holm p",
            "0",
            "1",
            "2",
            "3",
            "4",
            "Last 100",
            "Last 500",
            "Last 1000",
        ],
        [
            [
                r["name"],
                r["validation"],
                r["mean"],
                r["any"],
                r["two"],
                r["brier"],
                r["p"],
                r["adjusted"],
                *r["distribution"],
                *r["windows"],
            ]
            for r in d["ballModels"]
        ],
    )
    sheet(
        "Comparison",
        [
            "Date",
            "Pick 1",
            "Pick 2",
            "Pick 3",
            "Pick 4",
            "Sign",
            "Ball 1",
            "Ball 2",
            "Ball 3",
            "Ball 4",
            "Actual sign",
            "Matches",
            "Sign hit",
        ],
        d["detail"],
    )
    sheet("Draws", HEADER, rows)
    sheet("Models", list(d["scores"][0]), [s.values() for s in d["scores"]])
    sheet("Tests", ["Test", "Raw p", "Holm p"], d["diagnostics"])
    sheet(
        "History",
        ["ID", "Date", "Actual", "Ball matches", "Ball choices", *d["forecast"]],
        d["history"],
    )
    sheet(
        "Sign forecasts", ["Sign", *d["forecast"]], zip(SIGNS, *d["forecast"].values())
    )
    sheet("Number forecasts", ["Number", "Inclusion"], enumerate(d["inclusion"], 1))
    sheet("All forward forecasts", log[0], log[1:])
    sheet("Forward", d["forward"][0], d["forward"][1:])
    sheet(
        "Summary",
        ["Metric", "Value"],
        [
            ["Holdout start", rows[d["cut"]][1]],
            ["Sign model", d["selected"]],
            ["Number model", d["ballModel"]],
            ["Full ticket hits", d["joint"]],
            ["Random top 1", 1 / 12],
            ["Random top 3", 0.25],
            ["Random matches", 16 / 62],
            ["Matches", d["ballHits"]],
            ["Matches Holm p", d["ballAdj"]],
            ["Forecast date", d["next"]],
        ],
    )
    buf = io.BytesIO()
    book.save(buf)
    atomic("analysis.xlsx", buf.getvalue())
    atomic("Lagna.html", doc.encode())
    atomic("last_id.txt", str(rows[-1][0]).encode())
    print(
        len(rows),
        "draws through",
        rows[-1][1],
        d["selected"],
        next(s for s in d["scores"] if s["model"] == d["selected"]),
        flush=True,
    )
    return d


def refresh():
    old = dbrows()
    data = collect(old[-1][0])
    rows = dbrows(data)
    marker = OUT / "last_id.txt"
    if (
        not marker.exists()
        or marker.read_text() != str(rows[-1][0])
        or not (OUT / "Lagna.html").exists()
        or not (OUT / "analysis.xlsx").exists()
    ):
        build(rows)
    print("DLB checked through", rows[-1][1], flush=True)


def monitor():
    while True:
        try:
            refresh()
        except Exception as e:
            print(
                "Update failed. Keeping prior report:", e, file=sys.stderr, flush=True
            )
        now = dt.datetime.now(SL)
        tomorrow = now.date() + dt.timedelta(days=int(now.hour >= 22))
        due = dt.datetime.combine(tomorrow, dt.time(22), SL)
        time.sleep(
            max(
                60,
                min(
                    (due - now).total_seconds(),
                    3600 if now.hour >= 22 or now.hour < 2 else 86400,
                ),
            )
        )


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        target = {
            "/": ("Lagna.html", "text/html; charset=utf-8"),
            "/analysis.xlsx": (
                "analysis.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ),
        }.get(self.path)
        if not target:
            return self.send_error(404)
        raw = (OUT / target[0]).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", target[1])
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--import-csv", type=str)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.import_csv:
        build(dbrows(readcsv((ROOT / args.import_csv).read_bytes())))
    elif args.build:
        build(dbrows())
    elif args.sync:
        refresh()
    else:
        if not (OUT / "Lagna.html").exists():
            build(dbrows())
        server = HTTPServer(("127.0.0.1", 8765), Handler)
        if not args.offline:
            threading.Thread(target=monitor, daemon=True).start()
        print("http://127.0.0.1:8765  •  Ctrl+C to stop", flush=True)
        webbrowser.open("http://127.0.0.1:8765")
        server.serve_forever()
