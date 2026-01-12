# Mental Health Analytics Dashboard (DA/BI Portfolio Project)

A production-style **data analytics dashboard** built to explore mental health survey patterns through **cohort filtering**, **SQL segmentation**, and **statistical validation**. This project demonstrates an end-to-end workflow—from raw CSV ingestion into a relational database to an interactive dashboard that communicates insights with charts, tables, and exportable datasets.

---

## Project Intentions

This project was built to answer questions a BI/Data Analyst would typically investigate:

- **What is the overall treatment rate** in the dataset?
- **Which cohorts differ the most** in treatment outcomes (by country, occupation, gender)?
- **Which factors are most strongly associated** with treatment behavior (e.g., family history, stress, mood)?
- How do **behavioral/environmental dimensions** (e.g., days indoors × stress) relate to treatment patterns?
- How can insights be made **decision-ready** with data quality checks, statistical rigor, and reproducible exports?

> Note: This is observational survey data. Findings describe **association**, not causation.

---

## Key Findings (from this dataset)

- **Dataset size:** 292,364 responses  
- **Overall treatment rate:** 50.49%  
- **Strongest segment difference:** `family_history`
  - Treatment rate: **73.17% (Yes)** vs **35.66% (No)**
  - **Gap:** +37.51 percentage points  
  - **Relative Risk (RR):** 2.05×  
  - **Odds Ratio (OR):** 4.92×

Interpretation (resume-safe):
- Respondents with family history were **~2× as likely** to report being in treatment (RR),
- and had **~4.9× higher odds** of treatment (OR), within this dataset.

---

## What the Dashboard Includes

### Cohort filters (self-serve analytics)
- Filter all KPIs, charts, and tables by:
  - **Country**
  - **Occupation**
  - **Gender**

### Visualizations
- Treatment rate by **Family History**
- Treatment rate by **Growing Stress**
- Treatment rate by **Mood Swings**
- Heatmap: **Days Indoors × Growing Stress**

Charts are designed to be stakeholder-ready:
- Bars include **sample sizes (n)** for transparency
- Categorical dimensions follow **logical sorting** to prevent misleading comparisons

### Analytics + Rigor
- **Effect sizes:** risk difference (pp), relative risk (RR), odds ratio (OR)
- **Validation:** Fisher exact / Chi-square tests (p-values)
- **Confidence intervals:** 95% CI for OR
- **Top Segments ranking:** ranks cohorts with `min_n` guardrails to reduce small-sample noise

### Reproducibility
- **CSV exports** for:
  - filtered cohorts
  - each chart dataset
- **Data Quality panel**
  - missingness (null/blank counts)
  - distinct counts (cardinality checks)

---

## Tech Stack

**Languages:** Python, SQL, HTML/CSS/JavaScript  
**Database:** PostgreSQL  
**Backend / API:** Flask, SQLAlchemy  
**Analytics:** Pandas  
**Visualization:** Matplotlib  
**Statistics:** SciPy (Fisher exact, Chi-square, effect sizes, CI)

---

## Repository Structure (typical)

MentalHealthAnalytics/
flask_app/
app.py
templates/
dashboard.html
home.html
static/
assets/ # (optional) screenshots for README
scripts/
make_charts.py # (optional) offline chart generator
sql/
mh_postgres_ddl_and_load.sql
mh_analytics_queries.sql
data/
Mental Health Dataset.csv # not recommended to commit
requirements.txt
README.md


---

## How It Was Built (high-level)

1. **Ingest**
   - Load the CSV into PostgreSQL using `COPY`
   - Store raw responses in `mh.survey_responses_raw`

2. **Model + Optimize**
   - Create indexes on commonly filtered columns (country, occupation, timestamp, treatment)
   - Validate categorical values and ensure stable grouping

3. **Analyze**
   - Write SQL queries to compute:
     - overall KPIs
     - segment treatment rates
     - cross-dimensional breakdowns for heatmaps
   - Add guardrails (`min_n`) to prevent misleading small-sample cohorts

4. **Validate**
   - Build contingency tables for key segments
   - Compute RR / OR + 95% CI and run Fisher/Chi-square tests

5. **Deliver**
   - Serve results via Flask:
     - dashboard HTML (template)
     - JSON endpoints (tables, metrics)
     - PNG endpoints (charts)
     - CSV export endpoints (reproducibility)

---

## Setup & Run (Local)

### 1) Create the database
```bash
createdb mh_dashboard
psql -d mh_dashboard
Inside psql:

\i sql/mh_postgres_ddl_and_load.sql
\copy mh.survey_responses_raw(
  response_ts, gender, country, occupation, self_employed, family_history, treatment,
  days_indoors, growing_stress, changes_habits, mental_health_history, mood_swings,
  coping_struggles, work_interest, social_weakness, mental_health_interview, care_options
)
FROM 'data/Mental Health Dataset.csv'
WITH (FORMAT csv, HEADER true);

python3 -m venv .venv
source .venv/bin/activate

Installing dependencies:
pip install -r requirements.txt

Start dashboard:
python flask_app/app.py

Open:

http://127.0.0.1:5000/dashboard


Basic Documentations:
Treatment rate: % of responses with treatment='Yes' in a cohort

Risk difference (pp): absolute gap in treatment probability between two cohorts

Relative risk (RR): ratio of treatment probabilities between two cohorts

Odds ratio (OR): ratio of treatment odds p/(1-p) between two cohorts

Statistical tests:

Chi-square test: checks whether two categorical variables are associated (large sample approximation)

Fisher exact test: exact test, robust for small counts

Data quality guardrails:

min_n thresholds are used in ranking to avoid small-sample “top segment” artifacts.

Missingness and distinct counts are surfaced in the dashboard to support trust and auditing.

Limitations / Next Steps:

Limitations:

Observational survey data → associations only, not causal conclusions

Potential self-report and selection bias

Multiple comparisons risk when ranking many segments

Next steps:

Add multiple-testing correction (FDR q-values) for segment ranking

Add additional dimensions (age buckets, time trends, geography drilldowns)

Productionize deployment (Docker + hosted DB + cloud deployment)