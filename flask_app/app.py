import io
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, send_file
from markdown import markdown
from sqlalchemy import create_engine, text

# Thread-safe, non-GUI backend for matplotlib in Flask
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

# Real stats
from scipy.stats import chi2_contingency, fisher_exact
import numpy as np


def create_app():
    app = Flask(__name__)

    # -------------------------
    # Database connection
    # -------------------------
    db_name = os.getenv("DB_NAME", "mh_dashboard")
    db_user = os.getenv("PGUSER") or os.getenv("USER")
    db_host = os.getenv("PGHOST", "localhost")
    db_port = os.getenv("PGPORT", "5432")

    pg_password = os.getenv("PGPASSWORD")
    if pg_password:
        db_uri = f"postgresql+psycopg2://{db_user}:{pg_password}@{db_host}:{db_port}/{db_name}"
    else:
        db_uri = f"postgresql+psycopg2://{db_user}@{db_host}:{db_port}/{db_name}"

    engine = create_engine(db_uri, pool_pre_ping=True)

    charts_dir = Path(app.static_folder) / "charts"
    insights_path = charts_dir / "insights.md"

    # -------------------------
    # Helpers
    # -------------------------
    def build_filters(args):
        clauses = []
        params = {}

        country = (args.get("country") or "").strip()
        occupation = (args.get("occupation") or "").strip()
        gender = (args.get("gender") or "").strip()

        if country:
            clauses.append("country = :country")
            params["country"] = country
        if occupation:
            clauses.append("occupation = :occupation")
            params["occupation"] = occupation
        if gender:
            clauses.append("gender = :gender")
            params["gender"] = gender

        where_sql = ""
        if clauses:
            where_sql = "WHERE " + " AND ".join(clauses)

        return where_sql, params

    def get_filter_options():
        sql = """
            SELECT
              ARRAY(SELECT DISTINCT country FROM mh.survey_responses_raw ORDER BY 1) AS countries,
              ARRAY(SELECT DISTINCT occupation FROM mh.survey_responses_raw ORDER BY 1) AS occupations,
              ARRAY(SELECT DISTINCT gender FROM mh.survey_responses_raw ORDER BY 1) AS genders
        """
        with engine.connect() as conn:
            row = conn.execute(text(sql)).mappings().one()

        return {
            "countries": row["countries"],
            "occupations": row["occupations"],
            "genders": row["genders"],
        }

    def _png_from_figure(fig: Figure):
        buf = io.BytesIO()
        FigureCanvas(fig).print_png(buf)
        buf.seek(0)
        return send_file(buf, mimetype="image/png")

    def bar_png_response(categories, values, ns, title, order=None):
        df = pd.DataFrame({"cat": categories, "val": values, "n": ns})

        fig = Figure(figsize=(7, 4), dpi=200)
        ax = fig.subplots()

        if df.empty:
            ax.text(0.5, 0.5, "No data for selected filters", ha="center", va="center")
            ax.set_axis_off()
            fig.tight_layout()
            return _png_from_figure(fig)

        if order:
            df["cat"] = pd.Categorical(df["cat"], categories=order, ordered=True)
            df = df.sort_values("cat")
        else:
            df = df.sort_values("val", ascending=False)

        bars = ax.bar(df["cat"].astype(str), df["val"])
        ax.set_title(title)
        ax.set_ylabel("treatment_rate_pct")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=25)

        for bar, pct, n in zip(bars, df["val"], df["n"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                float(bar.get_height()) + 0.8,
                f"{float(pct):.2f}%\n(n={int(n):,})",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        fig.tight_layout()
        return _png_from_figure(fig)

    def df_to_csv_response(df: pd.DataFrame, filename: str) -> Response:
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        return Response(
            csv_bytes,
            mimetype="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    def safe_div(a, b):
        return None if b == 0 else a / b

    # -------------------------
    # Pages
    # -------------------------
    @app.get("/")
    def home():
        return render_template("home.html")

    @app.get("/dashboard")
    def dashboard():
        insights_md = insights_path.read_text() if insights_path.exists() else "No insights.md found."
        insights_html = markdown(insights_md)

        active = {
            "country": request.args.get("country", ""),
            "occupation": request.args.get("occupation", ""),
            "gender": request.args.get("gender", ""),
        }

        opts = get_filter_options()

        return render_template(
            "dashboard.html",
            insights_html=insights_html,
            active=active,
            countries=opts["countries"],
            occupations=opts["occupations"],
            genders=opts["genders"],
        )

    # -------------------------
    # APIs
    # -------------------------
    @app.get("/api/kpis")
    def api_kpis():
        where_sql, params = build_filters(request.args)
        sql = f"""
            SELECT
              COUNT(*) AS n,
              ROUND(100.0 * AVG((treatment='Yes')::int), 2) AS treatment_rate_pct
            FROM mh.survey_responses_raw
            {where_sql};
        """
        with engine.connect() as conn:
            row = conn.execute(text(sql), params).mappings().one()

        return jsonify(
            n=int(row["n"]),
            treatment_rate_pct=float(row["treatment_rate_pct"]) if row["treatment_rate_pct"] is not None else None,
            filters=params,
        )

    @app.get("/api/odds_ratio")
    def api_odds_ratio():
        where_sql, params = build_filters(request.args)
        sql = f"""
            WITH c AS (
              SELECT
                SUM((family_history='Yes' AND treatment='Yes')::int) AS a,
                SUM((family_history='Yes' AND treatment='No')::int)  AS b,
                SUM((family_history='No'  AND treatment='Yes')::int) AS c,
                SUM((family_history='No'  AND treatment='No')::int)  AS d
              FROM mh.survey_responses_raw
              {where_sql}
            )
            SELECT
              a, b, c, d,
              CASE
                WHEN b=0 OR c=0 OR d=0 THEN NULL
                ELSE (a::float/b) / (c::float/d)
              END AS odds_ratio
            FROM c;
        """
        with engine.connect() as conn:
            row = conn.execute(text(sql), params).mappings().one()

        return jsonify(
            a=int(row["a"]),
            b=int(row["b"]),
            c=int(row["c"]),
            d=int(row["d"]),
            odds_ratio=float(row["odds_ratio"]) if row["odds_ratio"] is not None else None,
            filters=params,
        )

    # ✅ NEW: Impact stats (real analytics)
    @app.get("/api/impact/family_history")
    def api_impact_family_history():
        """
        Returns robust effect sizes + significance for family_history vs treatment:
          - Risk difference (pp)
          - Risk ratio (RR)
          - Odds ratio (OR)
          - 95% CI for OR
          - Chi-square p-value
          - Fisher exact p-value (two-sided)
        """
        where_sql, params = build_filters(request.args)

        sql = f"""
            SELECT
              SUM((family_history='Yes' AND treatment='Yes')::int) AS a,
              SUM((family_history='Yes' AND treatment='No')::int)  AS b,
              SUM((family_history='No'  AND treatment='Yes')::int) AS c,
              SUM((family_history='No'  AND treatment='No')::int)  AS d
            FROM mh.survey_responses_raw
            {where_sql};
        """

        with engine.connect() as conn:
            row = conn.execute(text(sql), params).mappings().one()

        a = int(row["a"] or 0)
        b = int(row["b"] or 0)
        c = int(row["c"] or 0)
        d = int(row["d"] or 0)

        # Rates
        risk_yes = safe_div(a, a + b)
        risk_no = safe_div(c, c + d)

        # Effect sizes
        rd = None
        rr = None
        if risk_yes is not None and risk_no is not None:
            rd = risk_yes - risk_no
            rr = safe_div(risk_yes, risk_no)

        # Odds ratio (with guard)
        or_val = None
        if b > 0 and c > 0 and d > 0:
            or_val = (a / b) / (c / d)

        # 2x2 matrix for tests
        table = np.array([[a, b], [c, d]], dtype=float)

        # Chi-square test (no Yates correction to match typical analytics reporting)
        chi2, chi2_p, dof, expected = chi2_contingency(table, correction=False)

        # Fisher exact (two-sided) — can be very small p-values for strong effects
        # (SciPy returns OR estimate too, but we already compute OR above)
        fisher_or, fisher_p = fisher_exact(table, alternative="two-sided")

        # OR 95% CI using log(OR) Wald approximation
        # log(OR) ± 1.96 * sqrt(1/a + 1/b + 1/c + 1/d)
        or_ci = {"lower": None, "upper": None}
        if a > 0 and b > 0 and c > 0 and d > 0:
            log_or = np.log((a * d) / (b * c))
            se = np.sqrt(1/a + 1/b + 1/c + 1/d)
            z = 1.96
            lo = np.exp(log_or - z * se)
            hi = np.exp(log_or + z * se)
            or_ci = {"lower": float(lo), "upper": float(hi)}

        return jsonify(
            filters=params,
            counts={"a": a, "b": b, "c": c, "d": d},
            rates={
                "risk_yes": float(risk_yes) if risk_yes is not None else None,
                "risk_no": float(risk_no) if risk_no is not None else None,
            },
            effects={
                "risk_difference_pp": float(rd * 100) if rd is not None else None,
                "risk_ratio": float(rr) if rr is not None else None,
                "odds_ratio": float(or_val) if or_val is not None else None,
                "odds_ratio_ci95": or_ci,
            },
            tests={
                "chi2": float(chi2),
                "chi2_p": float(chi2_p),
                "dof": int(dof),
                "fisher_p": float(fisher_p),
            },
        )

    @app.get("/api/impact/occupation_odds")
    def api_impact_occupation_odds():
        """
        Per-occupation odds ratio (occupation vs everyone else) with:
          - OR + 95% CI (Haldane-Anscombe correction for stability)
          - Fisher exact p-value (two-sided)
          - Chi-square p-value
          - Treatment rate + N
          - Risk difference vs rest (pp)
        Filter-aware (country/occupation/gender filters apply to the cohort).
        """
        where_sql, params = build_filters(request.args)

        min_n = int(request.args.get("min_n") or 500)
        limit = int(request.args.get("limit") or 15)
        sort = (request.args.get("sort") or "abs_log_or_desc").strip()

        # Safety clamps
        min_n = max(1, min_n)
        limit = max(1, min(200, limit))

        # Overall totals for the *filtered* cohort
        totals_sql = f"""
            SELECT
              COUNT(*) AS n,
              SUM((treatment='Yes')::int) AS treated,
              SUM((treatment='No')::int)  AS not_treated,
              ROUND(100.0 * AVG((treatment='Yes')::int), 2) AS treatment_rate_pct
            FROM mh.survey_responses_raw
            {where_sql};
        """

        # Per-occupation counts within the *filtered* cohort
        occ_sql = f"""
            SELECT
              COALESCE(NULLIF(BTRIM(occupation), ''), 'Unknown') AS occupation,
              COUNT(*) AS n,
              SUM((treatment='Yes')::int) AS treated,
              SUM((treatment='No')::int)  AS not_treated,
              ROUND(100.0 * AVG((treatment='Yes')::int), 2) AS treatment_rate_pct
            FROM mh.survey_responses_raw
            {where_sql}
            GROUP BY 1
            HAVING COUNT(*) >= :min_n;
        """

        with engine.connect() as conn:
            totals = conn.execute(text(totals_sql), params).mappings().one()
            occ_rows = conn.execute(text(occ_sql), {**params, "min_n": min_n}).mappings().all()

        total_n = int(totals["n"] or 0)
        total_treated = int(totals["treated"] or 0)
        total_not = int(totals["not_treated"] or 0)
        overall_rate_pct = float(totals["treatment_rate_pct"]) if totals["treatment_rate_pct"] is not None else None

        results = []

        # If cohort is empty, return empty list
        if total_n == 0:
            return jsonify(
                filters=params,
                min_n=min_n,
                limit=limit,
                sort=sort,
                overall={"n": 0, "treatment_rate_pct": None},
                rows=[],
            )

        for r in occ_rows:
            occ = str(r["occupation"])
            n = int(r["n"] or 0)
            a = int(r["treated"] or 0)      # treated in occupation
            b = int(r["not_treated"] or 0)  # not treated in occupation

            # "Everyone else" in the cohort
            c = total_treated - a
            d = total_not - b

            # If the occupation is basically the whole cohort, skip (no comparison group)
            if (c + d) <= 0:
                continue

            # Rates for RD vs rest
            risk_occ = safe_div(a, a + b)
            risk_rest = safe_div(c, c + d)
            rd_pp = None
            if risk_occ is not None and risk_rest is not None:
                rd_pp = (risk_occ - risk_rest) * 100.0

            # Odds Ratio with Haldane-Anscombe correction (+0.5 each cell)
            # This prevents infinite OR when any cell is 0 and stabilizes CI.
            ac = a + 0.5
            bc = b + 0.5
            cc = c + 0.5
            dc = d + 0.5

            or_val = float((ac * dc) / (bc * cc))

            # 95% CI for OR (Wald on log(OR))
            log_or = np.log(or_val)
            se = np.sqrt(1/ac + 1/bc + 1/cc + 1/dc)
            z = 1.96
            ci_low = float(np.exp(log_or - z * se))
            ci_high = float(np.exp(log_or + z * se))

            # Significance tests (use raw integer table)
            table_int = np.array([[a, b], [c, d]], dtype=int)

            # Fisher exact (two-sided)
            _, fisher_p = fisher_exact(table_int, alternative="two-sided")

            # Chi-square (no Yates correction for typical analytics reporting)
            chi2, chi2_p, dof, expected = chi2_contingency(table_int.astype(float), correction=False)

            results.append({
                "occupation": occ,
                "n": n,
                "treated": a,
                "not_treated": b,
                "treatment_rate_pct": float(r["treatment_rate_pct"]) if r["treatment_rate_pct"] is not None else None,
                "odds_ratio": or_val,
                "odds_ratio_ci95": {"lower": ci_low, "upper": ci_high},
                "fisher_p": float(fisher_p),
                "chi2_p": float(chi2_p),
                "rd_pp_vs_rest": float(rd_pp) if rd_pp is not None else None,
            })

        # Sorting options
        def key_abs_log_or(x):
            return abs(np.log(x["odds_ratio"])) if x["odds_ratio"] and x["odds_ratio"] > 0 else 0.0

        if sort == "or_desc":
            results.sort(key=lambda x: x["odds_ratio"], reverse=True)
        elif sort == "or_asc":
            results.sort(key=lambda x: x["odds_ratio"])
        elif sort == "p_asc":
            results.sort(key=lambda x: x["fisher_p"])
        else:
            # default: biggest effect size by abs log OR
            results.sort(key=key_abs_log_or, reverse=True)

        results = results[:limit]

        return jsonify(
            filters=params,
            min_n=min_n,
            limit=limit,
            sort=sort,
            overall={"n": total_n, "treatment_rate_pct": overall_rate_pct},
            rows=results,
        )

    @app.get("/api/top_segments")
    def api_top_segments():
        where_sql, params = build_filters(request.args)
        dimension = (request.args.get("dimension") or "occupation").strip()
        min_n = int(request.args.get("min_n") or 500)
        limit = int(request.args.get("limit") or 12)

        if dimension != "occupation":
            return jsonify({"error": "Only dimension=occupation is supported right now."}), 400

        sql = f"""
            SELECT
              COALESCE(NULLIF(BTRIM(occupation), ''), 'Unknown') AS segment,
              COUNT(*) AS n,
              ROUND(100.0 * AVG((treatment='Yes')::int), 2)::float AS treatment_rate_pct
            FROM mh.survey_responses_raw
            {where_sql}
            GROUP BY 1
            HAVING COUNT(*) >= :min_n
            ORDER BY treatment_rate_pct DESC, n DESC
            LIMIT :limit;
        """

        params2 = {**params, "min_n": min_n, "limit": limit}

        with engine.connect() as conn:
            rows = conn.execute(text(sql), params2).mappings().all()

        cleaned = []
        for r in rows:
            cleaned.append({
                "segment": str(r["segment"]),
                "n": int(r["n"]),
                "treatment_rate_pct": float(r["treatment_rate_pct"]) if r["treatment_rate_pct"] is not None else None,
            })

        return jsonify(
            dimension=dimension,
            min_n=min_n,
            limit=limit,
            rows=cleaned,
            filters=params,
        )

    @app.get("/api/data_quality")
    def api_data_quality():
        where_sql, params = build_filters(request.args)

        quality_sql = f"""
            SELECT
              COUNT(*) AS n,
              MIN(response_ts) AS min_ts,
              MAX(response_ts) AS max_ts,

              SUM((gender IS NULL OR BTRIM(gender)='')::int) AS gender_missing,
              SUM((country IS NULL OR BTRIM(country)='')::int) AS country_missing,
              SUM((occupation IS NULL OR BTRIM(occupation)='')::int) AS occupation_missing,
              SUM((self_employed IS NULL OR BTRIM(self_employed)='')::int) AS self_employed_missing,
              SUM((family_history IS NULL OR BTRIM(family_history)='')::int) AS family_history_missing,
              SUM((treatment IS NULL OR BTRIM(treatment)='')::int) AS treatment_missing,

              COUNT(DISTINCT gender) AS gender_distinct,
              COUNT(DISTINCT country) AS country_distinct,
              COUNT(DISTINCT occupation) AS occupation_distinct
            FROM mh.survey_responses_raw
            {where_sql};
        """
        with engine.connect() as conn:
            row = conn.execute(text(quality_sql), params).mappings().one()

        n = int(row["n"]) if row["n"] is not None else 0

        def pct(missing):
            if n == 0:
                return None
            return round(100.0 * int(missing) / n, 2)

        result = {
            "filters": params,
            "n": n,
            "min_ts": row["min_ts"].isoformat() if row["min_ts"] else None,
            "max_ts": row["max_ts"].isoformat() if row["max_ts"] else None,
            "missing": [
                {"column": "gender", "missing_n": int(row["gender_missing"]), "missing_pct": pct(row["gender_missing"])},
                {"column": "country", "missing_n": int(row["country_missing"]), "missing_pct": pct(row["country_missing"])},
                {"column": "occupation", "missing_n": int(row["occupation_missing"]), "missing_pct": pct(row["occupation_missing"])},
                {"column": "self_employed", "missing_n": int(row["self_employed_missing"]), "missing_pct": pct(row["self_employed_missing"])},
                {"column": "family_history", "missing_n": int(row["family_history_missing"]), "missing_pct": pct(row["family_history_missing"])},
                {"column": "treatment", "missing_n": int(row["treatment_missing"]), "missing_pct": pct(row["treatment_missing"])},
            ],
            "distinct": [
                {"column": "gender", "distinct_n": int(row["gender_distinct"])},
                {"column": "country", "distinct_n": int(row["country_distinct"])},
                {"column": "occupation", "distinct_n": int(row["occupation_distinct"])},
            ],
        }
        return jsonify(result)

    # -------------------------
    # CSV downloads (same as before)
    # -------------------------
    @app.get("/api/download")
    def api_download():
        where_sql, params = build_filters(request.args)
        dataset = (request.args.get("dataset") or "cohort").strip()
        default_limit = 50000
        limit = request.args.get("limit")
        limit = int(limit) if limit else None
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        if dataset == "cohort":
            lim = limit if limit is not None else default_limit
            sql = f"""
                SELECT
                  response_ts, gender, country, occupation, self_employed,
                  family_history, treatment,
                  days_indoors, growing_stress, changes_habits, mental_health_history,
                  mood_swings, coping_struggles, work_interest, social_weakness,
                  mental_health_interview, care_options
                FROM mh.survey_responses_raw
                {where_sql}
                ORDER BY response_ts
                LIMIT :lim;
            """
            params2 = {**params, "lim": lim}
            with engine.connect() as conn:
                df = pd.read_sql(text(sql), conn, params=params2)
            return df_to_csv_response(df, f"mh_cohort_{ts}_limit{lim}.csv")

        elif dataset == "family_history":
            sql = f"""
                SELECT
                  family_history,
                  COUNT(*) AS n,
                  ROUND(100.0 * AVG((treatment='Yes')::int), 2) AS treatment_rate_pct
                FROM mh.survey_responses_raw
                {where_sql}
                GROUP BY 1
                ORDER BY 1;
            """
            with engine.connect() as conn:
                df = pd.read_sql(text(sql), conn, params=params)
            return df_to_csv_response(df, f"mh_family_history_{ts}.csv")

        elif dataset == "growing_stress":
            sql = f"""
                SELECT
                  growing_stress,
                  COUNT(*) AS n,
                  ROUND(100.0 * AVG((treatment='Yes')::int), 2) AS treatment_rate_pct
                FROM mh.survey_responses_raw
                {where_sql}
                GROUP BY 1
                ORDER BY 1;
            """
            with engine.connect() as conn:
                df = pd.read_sql(text(sql), conn, params=params)
            return df_to_csv_response(df, f"mh_growing_stress_{ts}.csv")

        elif dataset == "mood_swings":
            sql = f"""
                SELECT
                  mood_swings,
                  COUNT(*) AS n,
                  ROUND(100.0 * AVG((treatment='Yes')::int), 2) AS treatment_rate_pct
                FROM mh.survey_responses_raw
                {where_sql}
                GROUP BY 1
                ORDER BY 1;
            """
            with engine.connect() as conn:
                df = pd.read_sql(text(sql), conn, params=params)
            return df_to_csv_response(df, f"mh_mood_swings_{ts}.csv")

        elif dataset == "heatmap":
            sql = f"""
                SELECT
                  days_indoors,
                  growing_stress,
                  COUNT(*) AS n,
                  ROUND(100.0 * AVG((treatment='Yes')::int), 2) AS treatment_rate_pct
                FROM mh.survey_responses_raw
                {where_sql}
                GROUP BY 1,2
                ORDER BY 1,2;
            """
            with engine.connect() as conn:
                df = pd.read_sql(text(sql), conn, params=params)
            return df_to_csv_response(df, f"mh_heatmap_days_indoors_x_stress_{ts}.csv")

        else:
            return jsonify({"error": "Invalid dataset. Use cohort|family_history|growing_stress|mood_swings|heatmap"}), 400

    # -------------------------
    # Plot routes (unchanged)
    # -------------------------
    @app.get("/plot/family_history.png")
    def plot_family_history():
        where_sql, params = build_filters(request.args)
        sql = f"""
            SELECT
              family_history,
              COUNT(*) AS n,
              ROUND(100.0 * AVG((treatment='Yes')::int), 2) AS treatment_rate_pct
            FROM mh.survey_responses_raw
            {where_sql}
            GROUP BY 1;
        """
        with engine.connect() as conn:
            rows = conn.execute(text(sql), params).mappings().all()

        df = pd.DataFrame(rows)
        return bar_png_response(
            categories=df.get("family_history", pd.Series(dtype=str)).tolist(),
            values=pd.to_numeric(df.get("treatment_rate_pct", pd.Series(dtype=float)), errors="coerce").fillna(0).tolist()
            if not df.empty else [],
            ns=df.get("n", pd.Series(dtype=int)).astype(int).tolist() if not df.empty else [],
            title="Treatment Rate by Family History",
            order=["No", "Yes"],
        )

    @app.get("/plot/growing_stress.png")
    def plot_growing_stress():
        where_sql, params = build_filters(request.args)
        sql = f"""
            SELECT
              growing_stress,
              COUNT(*) AS n,
              ROUND(100.0 * AVG((treatment='Yes')::int), 2) AS treatment_rate_pct
            FROM mh.survey_responses_raw
            {where_sql}
            GROUP BY 1;
        """
        with engine.connect() as conn:
            rows = conn.execute(text(sql), params).mappings().all()

        df = pd.DataFrame(rows)
        return bar_png_response(
            categories=df.get("growing_stress", pd.Series(dtype=str)).tolist(),
            values=pd.to_numeric(df.get("treatment_rate_pct", pd.Series(dtype=float)), errors="coerce").fillna(0).tolist()
            if not df.empty else [],
            ns=df.get("n", pd.Series(dtype=int)).astype(int).tolist() if not df.empty else [],
            title="Treatment Rate by Growing Stress",
            order=["No", "Maybe", "Yes"],
        )

    @app.get("/plot/mood_swings.png")
    def plot_mood_swings():
        where_sql, params = build_filters(request.args)
        sql = f"""
            SELECT
              mood_swings,
              COUNT(*) AS n,
              ROUND(100.0 * AVG((treatment='Yes')::int), 2) AS treatment_rate_pct
            FROM mh.survey_responses_raw
            {where_sql}
            GROUP BY 1;
        """
        with engine.connect() as conn:
            rows = conn.execute(text(sql), params).mappings().all()

        df = pd.DataFrame(rows)
        return bar_png_response(
            categories=df.get("mood_swings", pd.Series(dtype=str)).tolist(),
            values=pd.to_numeric(df.get("treatment_rate_pct", pd.Series(dtype=float)), errors="coerce").fillna(0).tolist()
            if not df.empty else [],
            ns=df.get("n", pd.Series(dtype=int)).astype(int).tolist() if not df.empty else [],
            title="Treatment Rate by Mood Swings",
            order=["Low", "Medium", "High"],
        )

    @app.get("/plot/heatmap_days_indoors_x_stress.png")
    def plot_heatmap_days_indoors_x_stress():
        where_sql, params = build_filters(request.args)
        sql = f"""
            SELECT
              days_indoors,
              growing_stress,
              ROUND(100.0 * AVG((treatment='Yes')::int), 2) AS treatment_rate_pct
            FROM mh.survey_responses_raw
            {where_sql}
            GROUP BY 1,2
            ORDER BY 1,2;
        """
        with engine.connect() as conn:
            rows = conn.execute(text(sql), params).mappings().all()

        df = pd.DataFrame(rows)

        days_order = ["1-14 days", "15-30 days", "31-60 days", "More than 2 months", "Go out Every day"]
        stress_order = ["No", "Maybe", "Yes"]

        fig = Figure(figsize=(7, 4), dpi=200)
        ax = fig.subplots()

        if df.empty:
            ax.text(0.5, 0.5, "No data for selected filters", ha="center", va="center")
            ax.set_axis_off()
            fig.tight_layout()
            return _png_from_figure(fig)

        df["treatment_rate_pct"] = pd.to_numeric(df["treatment_rate_pct"], errors="coerce")
        pivot = df.pivot(index="days_indoors", columns="growing_stress", values="treatment_rate_pct")
        pivot = pivot.reindex(days_order).reindex(columns=stress_order)

        data = pivot.astype(float).to_numpy()
        im = ax.imshow(data, aspect="auto")
        ax.set_title("Treatment Rate Heatmap: Days Indoors × Growing Stress")

        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns.astype(str), rotation=25, ha="right")

        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index.astype(str))

        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("treatment_rate_pct")

        fig.tight_layout()
        return _png_from_figure(fig)

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=True)
