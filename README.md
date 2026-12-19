# Flight Delays and Cancellations: Drivers & Pre-Departure Risk Prediction

**Interactive Tableau Public Dashboard & Story:** [View Executive Overview & Flight Delay Story](https://public.tableau.com/app/profile/data.analyst.candidate/viz/US_Flight_Delays_Dashboard/ExecutiveOverview?publish=yes)

---

### 1. What problem does this solve?
This analysis identifies which airlines, airports, routes, times of day, and operational causes drive flight delays and cancellations, and provides a leak-free pre-departure risk classifier so the operations team can warn travellers and airline partners before takeoff.

---

### 2. What is the business impact?
* **Passenger Early Warning:** Catching **about 52%** of delayed flights before departure provides early warning to **about 5,526,445 passengers per month**, based on an assumed average of **120 passengers per flight**.
* **Superior Risk Targeting:** Compared to a simple evening rule of thumb (flagging all 16:00–21:00 departures, which catches 42.35% of delays with a 74.91% false-alarm rate), the pre-departure classifier increases delay capture by **+9.62 percentage points (51.97% recall)** while reducing false alarms by **4.99 percentage points (69.92% false-alarm rate)**.
* **Targeted Cancellation & Route Mitigation:** Pinpointing regional carrier outliers—such as **MQ (5.10% cancellation rate)** and **EV (2.66%)** vs. mainline carriers like **DL (0.44%)** and **HA (0.22%)**—and high-delay corridors like **IAH–LAX (31.7%)** focuses schedule buffer and consolidation interventions where passenger disruption is highest.

---

### 3. What did you do?
* **Data Audit & Cleaning (`cleaning_log.csv`):** Validated **5,819,079** raw flight records alongside airline and airport reference tables; deduplicated 1 exact composite-key duplicate (**5,819,078** valid flights); mapped **486,165** Month 10 numeric 5-digit DOT airport IDs to 3-letter IATA codes (`ORIGIN_IATA`, `DEST_IATA`) to preserve 100% of October volume; parsed integer `HHMM` timestamps (`2400 -> 00:00`); and excluded **105,071** cancelled/diverted rows from the on-time arrival denominator while retaining them to compute cancellation rates.
* **Exploratory, Seasonality & Confounder Analysis (`NL_FlightDelays.ipynb`):** Evaluated monthly airline delay rates (`ARRIVAL_DELAY >= 15`), cancellation rates, average delay duration, and the 5 root-cause shares; tested hourly cascade accumulation, monthly seasonality, day-of-week patterns, top delayed routes, departure-to-arrival air recovery, and Top-10 congested hub confounders.
* **Leak-Free Pre-Departure Classifier (`NL_FlightDelays.ipynb`):** Trained a `HistGradientBoostingClassifier` using **only pre-departure features** (`AIRLINE`, `ORIGIN_IATA`, `DEST_IATA`, `MONTH`, `DAY_OF_WEEK`, `SCHED_DEP_HOUR`, `DISTANCE`, `SCHEDULED_TIME`) with inside-fold target encoding on an unseen **20% stratified holdout split**, and evaluated permutation feature importance across 100,000 test flights.
* **Interactive Dashboard & Storyboard (Tableau Public):** Built an executive overview dashboard and 3-point storyboard covering KPIs, monthly trends, airport risk mapping, intraday delay cascades, delay cause attribution, and top delayed routes.

---

### 4. What are the key findings?
* **Knock-On Evening Cascade:** Arrival delay rates climb steadily from **7.3% at 05:00** to a peak of **26.3% between 18:00 and 20:00**, directly tracking the surge in average `LATE_AIRCRAFT_DELAY` from nearly **0 minutes at 05:00** to **~7.8 minutes by 18:00–20:00**.
* **Flights Rarely Make Up Time in the Air:** Of the **1,050,422** completed flights departing ≥ 15 minutes late, **79.09%** still arrived ≥ 15 minutes late—only **20.91%** recovered in the air. Conversely, **95.01%** of on-time departures arrived on time.
* **Distinct Carrier Failure Modes:** Weather accounts for under **11%** of delay minutes across every airline. Point-to-point carrier **WN (Southwest)** is dominated by knock-on late aircraft delays (**51.03%**), **NK (Spirit)** is heavily impacted by air traffic/system delays (**43.52%**), and regional carriers **MQ (5.10%)** and **EV (2.66%)** cancel at 6x–11x the rate of mainline peers (**DL 0.44%**, **AS 0.39%**, **HA 0.22%**).
* **Hub Congestion, Seasonality & Route Bottlenecks:** Departing from a Top-10 congested hub increases delay rates across major carriers (e.g., **NK** jumps from **27.15%** at non-hubs to **32.64%** at Top-10 hubs; **HA** rises by **+13.16 percentage points** on mainland hubs), yet **NK (27.15%)** and **F9 (26.29%)** still experience high delays outside major hubs. Delays peak seasonally in **February (23.3%)** and **June (23.3%)**, hit weekly highs on **Thursdays (20.0%)** and **Mondays (19.7%)**, and reach **31.7%** on **IAH–LAX**.
* **Departure Hour & Month Lead Model Signal:** Permutation testing shows `SCHED_DEP_HOUR` (**+0.087** ROC-AUC drop when shuffled) and `MONTH` (**+0.052**) drive the largest pre-departure prediction gains, ahead of `AIRLINE` (**+0.027**).

---

### 5. What should someone do about it?
* **For Travellers (Trip-Planning Product Features):**
  * **Book Morning Departures (Before 10:00 AM):** Early flights carry a **7.3%–12.9%** delay risk versus **26.3%** in the evening.
  * **Trigger Proactive Rebooking on Late Inbound Legs:** Because **79.09%** of late departures remain delayed at arrival, tight connections should be flagged for rebooking as soon as pushback slips past 15 minutes.
  * **Surface Carrier, Route & Hub Reliability Scores:** Display historical delay and cancellation rates during flight search so travellers can weigh low-cost fares and high-delay corridors (such as **IAH–LAX** at **31.7%**) against connection risk.
* **For Airline & Operations Partners:**
  * **Pad Mid-Day Turnaround Buffers:** Adding 10–15 minutes of turnaround buffer on high-utilization point-to-point rotations (such as **WN**, where 51.03% of delay minutes are knock-on) dampens evening delay cascades.
  * **Pre-Consolidate Regional Feeder Schedules:** Proactively thin low-load frequencies on **MQ** and **EV** ahead of forecast disruptions and **February/June** seasonal peaks to prevent cascading last-minute cancellations.
  * **Ingest Live Inbound Tail Telemetry:** Connecting real-time `TAIL_NUMBER` previous-leg arrival status to this pre-departure model will sharply reduce the **69.92%** false-alarm rate while preserving high delay capture.

---

### Repository Structure, Dashboard & Cleaned Dataset
* **Interactive Tableau Dashboard & Story:** [US_Flight_Delays_Dashboard (Tableau Public)](https://public.tableau.com/app/profile/data.analyst.candidate/viz/US_Flight_Delays_Dashboard/ExecutiveOverview?publish=yes)
* `NL_FlightDelays.ipynb` — Full end-to-end analysis notebook (Business Context, Data Overview, Cleaning, EDA, Modeling, Recommendations)
* `NL_FlightDelays.pdf` — Executive Operations Analytics Report (10 pages)
* `src/audit.py` — Raw schema, row-count, and anomaly validation module
* `src/cleaning.py` — Reproducible, memory-safe cleaning and feature-engineering pipeline
* `cleaning_log.csv` — Step-by-step audit of all data anomalies fixed and their impact on row counts and KPIs
* **Cleaned Dataset (`flights_cleaned.zip`, 177.97 MB):** Downloadable directly from the [v1.0.0 GitHub Release](https://github.com/flight-ops-analytics/flight-delays-cancellations-analytics/releases/tag/v1.0.0) (or regenerated locally by running `src/cleaning.py`)
