# Lagna Wasana • Draw Lab

A statistical auditing, backtesting, and experimental forecasting dashboard for Sri Lanka's **Lagna Wasana** lottery (4 numbers from 1–62 + 1 Zodiac sign from 12).

> [!NOTE]
> This project tests predictability using rolling-origin cross-validation and hypergeometric/binomial null models. It does **not** establish a betting edge or guarantee future results.

## Dashboard Preview

![Lagna Wasana Draw Lab Dashboard](assets/dashboard-home.png)

## Built With (Tech Stack)

- **Language:** Python 3.12
- **Data & Scientific Computing:** NumPy, SciPy, SQLite
- **Machine Learning:** scikit-learn (Regularized Logistic Regression, Extra Trees, Random Forest), XGBoost
- **Web Scraping & Reporting:** `lxml`, `openpyxl` (Excel audit workbooks), HTML5 / CSS3 / Vanilla JavaScript (self-contained dashboard)

## Daily dashboard

Open reports/Lagna.html in your browser. The first panel shows the four highest-ranked numbers from the validation winner in ascending order and the validation winner's top sign. Copy prediction copies the date, numbers and sign. These are experimental estimates with no demonstrated predictive advantage. The date uses Asia/Colombo. An archived forecast stays dated and does not roll forward automatically in a downloaded HTML file.

The comparison shows three preceding calendar dates. Saved forecasts take precedence. Backtest means the predictions were reconstructed from earlier draws. Missing dates stay unscored. If today has already been drawn, its result appears above the three earlier dates and the new estimate targets the next day. For new saved forecasts the local CSV records both numbers and sign with timestamps. Run the app daily before 20:00 or keep it running overnight to log these. Keep previous forecasts separate. The earlier edition’s original forecast is preserved in reports/legacy_forward.csv.

**reports/analysis.xlsx** contains model comparisons and a draw-by-draw audit. Use Draws CSV or Filtered CSV to export records. Print / PDF opens your browser print dialog for the active view. Use landscape for wide tables, or Excel for complete history. HTML opened directly is an offline snapshot. Automatic updates need the Python app.

## Run locally

Use Python 3.12 and an internet connection for first-time setup. Extract the ZIP first. On Windows use Start.bat with the Python launcher installed. In Terminal on macOS or Linux, enter the extracted Research directory and run the following command.

```sh
bash Start.command
```

On macOS, if XGBoost reports a missing libomp.dylib, install the OpenMP runtime with Homebrew using `brew install libomp`. The manual setup below is equivalent. Windows uses .venv\Scripts\python.exe in place of .venv/bin/python.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Open http://127.0.0.1:8765 if your browser does not open. The server listens on loopback only. Keep the terminal open for automatic checks at startup and 22:00 Sri Lanka time, with overnight rechecks. Ctrl+C stops the service. Reopening collects missed draws. There is no hosted service. The web view checks for a new report every ten minutes. Check the latest ID and date before interpreting a forecast.

## Commands

Run from this folder with your environment active. Stop the running service before manual writes.

| Command | Effect |
|---|---|
| python app.py --offline | Serve the latest report without polling DLB |
| python app.py --sync | Check the official feed once, update the database and refresh stale reports |
| python app.py --build | Recompute reports from the local database |
| python app.py --import-csv new.csv | Merge a validated batch and rebuild |
| python draws.py --pages 155 | Re-read up to 155 pages from the current DLB archive. Then run the build command |
| python -m unittest -v | Run regression tests |

The SQLite store is initialized from data/history.csv on first run. Keep backups of data/draws.sqlite and reports/forward.csv. A conflicting ID, invalid ball, missing ID or inconsistent date rejects the entire batch. If the site changes layout, keep using the last report and import CSV results checked against DLB. Use only the main draw. Required headers are id,date,zodiac,n1,n2,n3,n4 with ISO dates, source spellings and four distinct integers 1–62. Use history.csv as the template. The manual importer checks structure and continuity, not authenticity. Only import trusted results. For repeatability the shipped database is initialized from the CSV rather than redistributed.

## Data and provenance

- [DLB official results](https://www.dlb.lk/result/18/about.php), retrieved 25 December 2026. The collector reads the current Lagna Wasana panel and the site's public pagination form for lottery 2. It uses the sign image filename and ignores promotional and secondary results. The main numbers are sorted for consistency.
- [DLB game description, page 36](https://www.dlb.lk/front_attachment/1638937902Ticket_Printing_Bid_Document.pdf#page=36) describes four balls out of 62 and a separate zodiac ball out of 12. Verify rules before merging future formats.
- The retrieved archive contains 1,967 records. The initial 47 records in data/excluded.csv are retained for auditing only. IDs 3166–3172, 3174 and 3176–3177 were absent from the retrieved pages. We use 1,920 consecutive IDs 3178–5097, 28 June 2021 through 24 December 2026. Calendar gaps are allowed. Missing dates are never imputed. The bundled source series has no synthetic draws.
- Sign order is Mesha, Wushaba, Mithuna, Kataka, Sinha, Kanya, Thula, Vushchika, Danu, Makara, Kumba, Meena. Weekday and date filters act on observed draw dates. Mean intervals count matching draws, not calendar days. Prior-result comparisons always use the immediately preceding ID.

## Research edition • 25 December 2026

This project tests predictability. It does not establish a betting edge. Exact success means all four unordered balls AND the sign. Absolute numeric distance is meaningless for nominal lottery labels. Under the independent fair null the exact probability is 1 / (12 × C(62,4)) = 1 / 6,694,140. The mean overlap is 16/62. At least one number matches in 23.9448% of fair draws. Classifying all 62 balls as absent would misleadingly yield 93.55% binary accuracy without selecting a single winner. We require exactly four distinct numbers and one sign.

### Research basis

- [Coronel-Brizio et al., Statistical auditing and randomness test of lotto k/N-type games](https://arxiv.org/abs/0806.4595) describes the dependence created by drawing without replacement. We use the hypergeometric overlap null. No forecasting success is implied by this paper.
- [Hyndman and Athanasopoulos, Time series cross-validation](https://otexts.com/fpptr/tscv.html) describes rolling-origin evaluation. Each prediction uses only past outcomes. The known weekday and month of the target are permitted.
- [DLB rules](https://www.dlb.lk/front_attachment/1638937902Ticket_Printing_Bid_Document.pdf#page=36) give the reference sample space.

### Methods

1,344 initial draws, 288 validation draws, 288 historical test draws. The previous release already examined this test period, so all comparisons here are retrospective. The number model maximizes mean validation overlap. Sign models maximize validation Top-1 accuracy. No winner is switched after viewing test performance. Ties in candidate rankings use ascending number or source sign order. The 100, 500 and 1,000 draw figures are overlapping diagnostics, not selection criteria.

The pooled classifiers predict one binary label per candidate per draw. Separate sign and number fits use regularized logistic regression, extremely randomized trees and gradient boosting, plus their equal blend. Inputs include historical rates, weekday, month, log waiting time, exponentially decayed activity, lag 1/2/3/7/14/30 indicators, rolling 7/30/90/180/365 calendar-day rates, previous-draw transitions, lagged cross-game-component associations, and co-occurrence with previous balls and pairs. Within-draw co-occurrence terms are zero for single signs. Co-occurrence ranks are exploratory counts, not causal effects. The five other number rules are the old weekday estimator, 90-day frequency, pair affinity, triplet affinity and transitions. The eight original sign models remain for comparison. The recurrent model uses fixed random LSTM gates with a trained logistic readout.

The new classifiers refit on expanding prefixes every 120 draws, excluding the first 30 feature warm-up rows. The original sign classifiers refit every 60. Features update each draw. Candidate scores normalize to four or one and are ranking weights, not calibrated probabilities. The test uses 10,000 simulated hypergeometric aggregate overlaps per number rule and exact one-sided binomial p-values for the sign rules. Holm adjusts all 21 tests. Error rates across many unregistered experiments may still be higher.

### Findings

Extra trees won number validation at 0.28125 matches per draw. On test it scored 64 matches across 288 draws (0.2222), below the previous 73 (0.2535) and fair expectation 74.32 (0.2581). Exactly 230 draws had zero matches, 52 had one and six had two. Random Forest won sign validation and hit 26/288 (9.03%, exact individual 95% interval 5.98%–12.95%). The selected combination got zero exact tickets. Triplet affinity had the highest retrospective mean (95/288 = 0.3299), but Holm p = 0.1827. Its last 1,000 draw mean was 0.275. Selecting it after seeing those results would bias the evaluation. No tested strategy demonstrated a reliable edge.

Use Forecast to preview alternative models without changing the official log. The prospective.csv log records all 21 rules separately before the result. Check it on future draws before claiming an improvement. If you miss a day, no prediction is invented. Logs are local and editable. The comparison on the home screen prefers the selected edition’s saved forecast and labels reconstructed entries as Backtest.

Six archive diagnostics form a separate Holm family. Sign counts, weekday association, lag-one repetitions and binary runs use 10,000 fair sequences. Number uniformity uses 10,000 simulated archives without replacement within draws. The half-to-half difference uses 1,999 whole-draw permutations. The change-point display scans the middle 70% for the maximum weighted squared distance between sign proportions. It is exploratory. The diagnostic tests cannot prove randomness or forecast future winnings.

Rebuilding moves the split, so repeated dashboards are not independent experiments. The forward log stores the first selected sign for a target date before 20:00 local time or on the preceding day. It is scored only when that date is observed. Skipped dates can remain blank. The log is a local record, not an independently timestamped audit. Seed 36266. Tested with Python 3.12, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and XGBoost 3.5.0. Numerical results can vary across versions.

## Code map

- rankers.py builds past-only feature matrices and fits the additional models.
- prospective.py maintains the independent per-model forecast log.

- draws.py handles the source, CSV validation and SQLite transactions.
- analysis.py contains the statistical diagnostics, models, simulation and scoring.
- app.py generates Excel, HTML and the forward log and serves local updates.
- dashboard.html is the template. Open the generated copy inside reports.
- test_project.py verifies continuity, parser behavior, validation, transaction safety, Holm adjustment, probability normalization and isolation from future observations.
