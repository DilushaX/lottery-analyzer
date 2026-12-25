"""Official DLB main draws only. Validate complete batches before committing."""

from pathlib import Path
import csv, io, sqlite3, datetime as dt, re, time, urllib.request
from lxml import html

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data/draws.sqlite"
URL = "https://www.dlb.lk/result/18/about.php"
SIGNS = "Mesha Wushaba Mithuna Kataka Sinha Kanya Thula Vushchika Danu Makara Kumba Meena".split()
HEADER = "id date zodiac n1 n2 n3 n4".split()


def validate(rows):
    out = {}
    for rid, date, s, *nums in rows:
        rid = int(rid)
        nums = list(map(int, nums))
        if (
            rid < 1
            or len(nums) != 4
            or len(set(nums)) != 4
            or min(nums) < 1
            or max(nums) > 62
            or s not in SIGNS
            or dt.date.fromisoformat(date).isoformat() != date
        ):
            raise ValueError(f"Invalid main draw {rid}: {s} {nums}")
        row = [rid, date, s, *sorted(nums)]
        if out.setdefault(rid, row) != row:
            raise ValueError(f"Conflicting draw {rid}")
    result = sorted(out.values())
    if any(a[1] >= b[1] for a, b in zip(result, result[1:])):
        raise ValueError("Dates must increase with draw ID")
    return result


def parse(node, latest=False):
    txt = " ".join(node.text_content().split())
    rid, date = re.search(r"(\d+)\s*\|\s*(\d{4}-\w{3}-\d+)", txt).groups()
    y, m, d = date.split("-")
    date = dt.date(
        int(y),
        "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split().index(m) + 1,
        int(d),
    ).isoformat()
    box = node if latest else node.xpath("./td")[1]
    src = box.xpath(".//img/@src")[0]
    sign = re.search(r"([a-zA-Z]+)\.png", src)[1].title()
    nums = node.xpath(
        ".//h6/text()" if latest else './td[3]//li[@class="res_number"]/text()'
    )
    return [rid, date, sign, *nums]


def latest(raw):
    root = html.fromstring(raw[raw.rindex(b"<div", 0, raw.index(b'id="lottery2"')) :])
    key = root.get_element_by_id("resultID2").value
    panel = root.get_element_by_id("lottery2")
    if "Lagna Wasana" not in panel.text_content():
        raise ValueError("Unexpected DLB game")
    return key, parse(panel, True)


def page(raw):
    nodes = html.fromstring(b"<table>" + raw + b"</table>").xpath("//tr[td]")
    if not nodes:
        raise ValueError("Empty DLB response")
    return [parse(n) for n in nodes]


def request(url, body=None):
    for trial in range(3):
        try:
            with urllib.request.urlopen(url, body, timeout=25) as res:
                return res.read()
        except OSError:
            if trial == 2:
                raise
            time.sleep(2)


def collect(stop=0, pages=155):
    key, first = latest(request(URL))
    rows = [first]
    for i in range(pages):
        batch = page(
            request(
                URL.split("/18/")[0] + "/pagination_re",
                f"pageId={i}&resultID={key}&lotteryID=2&lastsegment=about.php".encode(),
            )
        )
        rows.extend(batch)
        if int(batch[-1][0]) <= stop:
            break
        time.sleep(0.5)
    data = validate(rows)
    if any(b[0] != a[0] + 1 for a, b in zip(data, data[1:])) or (
        stop and data[0][0] > stop + 1
    ):
        raise ValueError("Gap in DLB response. Retry with a larger page limit.")
    return data


def readcsv(raw):
    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    if next(rows, None) != HEADER:
        raise ValueError("Required columns: " + ",".join(HEADER))
    return validate(rows)


def dbrows(add=(), db=DB):
    with sqlite3.connect(db) as conn:
        conn.execute(
            "create table if not exists draws(id integer primary key,date text unique,zodiac text,n1 integer,n2 integer,n3 integer,n4 integer)"
        )
        conn.execute("begin immediate")
        old = conn.execute("select * from draws order by id").fetchall()
        if not old:
            old = readcsv((ROOT / "data/history.csv").read_bytes())
        data = validate([*old, *add])
        if any(b[0] != a[0] + 1 for a, b in zip(data, data[1:])):
            raise ValueError("Missing draw ID. Import intervening results together.")
        conn.executemany("insert or ignore into draws values(?,?,?,?,?,?,?)", data)
    return data


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pages", type=int, default=155, help="Reload this many archive pages"
    )
    args = parser.parse_args()
    print(len(dbrows(collect(pages=args.pages))), "validated draws")
