import unittest, tempfile
from unittest.mock import patch
from draws import *
from analysis import estimates, holm, np


class TestProject(unittest.TestCase):
    def setUp(self):
        self.rows = readcsv((ROOT / "data/history.csv").read_bytes())

    def test_continuity(self):
        self.assertEqual([r[0] for r in self.rows], list(range(3178, 5098)))

    def test_invalid(self):
        for nums in [[0, 2, 3, 4], [1, 2, 3, 63], [1, 1, 2, 3], [1, 2]]:
            with self.assertRaises(ValueError):
                validate([[1, "2024-01-01", "Mesha", *nums]])

    def test_db_transaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.sqlite"
            self.assertEqual(dbrows(self.rows, path), self.rows)
            with self.assertRaises(ValueError):
                dbrows([[3178, "2021-06-28", "Kanya", 1, 2, 3, 4]], path)
            self.assertEqual(dbrows(db=path), self.rows)

    def test_holm(self):
        np.testing.assert_allclose(holm([0.02, 0.01, 0.8]), [0.04, 0.03, 0.8])

    def test_parser(self):
        html = (
            b'<tr><td>5096 | 2026-Dec-23 Wednesday</td><td><img src="1483600332kumba.png"></td><td>'
            + b"".join(b'<li class="res_number">%d</li>' % i for i in (7, 19, 20, 32))
            + b"</td><td>Extra</td></tr>"
        )
        self.assertEqual(validate(page(html)), [self.rows[-2]])

    def test_future_isolation(self):
        rng = np.random.default_rng(6)
        y = rng.integers(12, size=180)
        w = np.arange(181) % 7
        b = np.zeros((180, 62))
        b[:, :4] = 1
        p, a, inc = estimates(y, w, b, 125)
        self.assertAlmostEqual(inc.sum(), 4)
        y[140:] = (y[140:] + 1) % 12
        b[140:] = np.roll(b[140:], 5, axis=1)
        q, c, _ = estimates(y, w, b, 125)
        np.testing.assert_array_equal(a[:141], c[:141])
        for k in p:
            np.testing.assert_allclose(p[k][:141], q[k][:141])
            np.testing.assert_allclose(p[k][125:].sum(1), 1, atol=1e-6)


if __name__ == "__main__":
    unittest.main()


class ResearchTests(unittest.TestCase):
    def test_rankers_no_future(self):
        from rankers import fit

        rng = np.random.default_rng(7)
        b = np.zeros((180, 62))
        for r in b:
            r[rng.choice(62, 4, replace=False)] = 1
        c = np.eye(12)[rng.integers(12, size=180)]
        dates = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(181)]
        p = fit(b, c, dates, 90, 7)
        b[109:] = np.roll(b[109:], 5, axis=1)
        c[109:] = np.roll(c[109:], 3, axis=1)
        q = fit(b, c, dates, 90, 7)
        self.assertEqual(len(p), 9)
        for k in p:
            np.testing.assert_allclose(p[k][:110], q[k][:110])
            np.testing.assert_allclose(p[k].sum(1), 4)
            self.assertTrue(((p[k] >= 0) & (p[k] <= 1)).all())

    def test_log(self):
        from prospective import audit

        d = dict(
            rows=[],
            next="2026-12-25",
            forecast={"f": [1] + [0] * 11},
            numberForecast={"g": list(range(62))},
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.csv"
            now = dt.datetime(2026, 12, 25, 18)
            log = audit(d, path, now)
            with path.open("w") as h:
                csv.writer(h).writerows(log)
            d["rows"] = [[1, d["next"], "Mesha", 1, 3, 60, 61]]
            d["numberForecast"]["g"].reverse()
            result = audit(d, path, now)
            self.assertEqual(len(result), 3)
            self.assertEqual(result[1][4], "59 60 61 62")
            self.assertEqual([r[-1] for r in result[1:]], ["2", "1"])
