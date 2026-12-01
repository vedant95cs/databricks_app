"""
Gap Analysis App - compare two Unity Catalog tables side by side.

Flow:
  1. Pick a Source table and a Target table (catalog -> schema -> table pickers).
  2. Hit Compare: the app backtraces each table's source notebooks / stored
     procedures (lineage + workspace search + information_schema.routines)
     and derives test cases from both tables' schemas and lineage.
  3. Select test cases and run them to get the gap analysis report.

Auth: user-delegated when running as a Databricks App (the signed-in user's
Unity Catalog permissions apply throughout); falls back to the app service
principal when running locally.
"""

import io
import os
import re
import uuid
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
from databricks import sql as dbsql
from databricks.sdk import WorkspaceClient
from databricks.sdk.core import Config

st.set_page_config(page_title="UC Gap Analysis", page_icon="🔍", layout="wide")

cfg = Config()
HOST = cfg.host or os.getenv("DATABRICKS_HOST", "")
HOSTNAME = HOST.replace("https://", "").replace("http://", "")

# Volume where uploaded files and external-DB snapshots are staged as Parquet.
# Staging users need WRITE VOLUME here plus USE CATALOG/SCHEMA on gap_demo.staging.
STAGING_VOLUME = "gap_demo.staging.uploads"

TIMESTAMP_TYPES = {"timestamp", "timestamp_ntz", "timestamp_ltz", "date"}
NUMERIC_PREFIXES = ("int", "bigint", "smallint", "tinyint", "float", "double", "decimal", "long", "short")


# --------------------------------------------------------------------------
# Auth helpers
# --------------------------------------------------------------------------


def user_token():
    """User-delegated token forwarded by Databricks Apps, if present."""
    try:
        return st.context.headers.get("x-forwarded-access-token") or None
    except Exception:
        return None


def user_key():
    """Cache key so cached listings stay scoped to the signed-in user."""
    try:
        h = st.context.headers
        return h.get("x-forwarded-user") or h.get("x-forwarded-email") or h.get("x-forwarded-name") or "local"
    except Exception:
        return "local"


def get_ws():
    token = user_token()
    if token:
        # auth_type="pat" forces token auth and ignores the app runtime's
        # DATABRICKS_CLIENT_ID/SECRET env vars (avoids "oauth and pat" conflict).
        return WorkspaceClient(host=HOST, token=token, auth_type="pat")
    return WorkspaceClient()


# --------------------------------------------------------------------------
# Databricks access helpers
# --------------------------------------------------------------------------


@st.cache_data(ttl=300, show_spinner=False)
def list_catalogs(ukey):
    try:
        return sorted(c.name for c in get_ws().catalogs.list())
    except Exception as e:
        st.error(f"Could not list catalogs: {e}")
        return []


@st.cache_data(ttl=300, show_spinner=False)
def list_schemas(ukey, catalog):
    try:
        return sorted(s.name.split(".")[-1] for s in get_ws().schemas.list(catalog_name=catalog))
    except Exception as e:
        st.error(f"Could not list schemas in {catalog}: {e}")
        return []


@st.cache_data(ttl=300, show_spinner=False)
def list_tables(ukey, catalog, schema):
    try:
        out = []
        for t in get_ws().tables.list(catalog_name=catalog, schema_name=schema):
            out.append((t.name, t.table_type or ""))
        return sorted(out)
    except Exception as e:
        st.error(f"Could not list tables in {catalog}.{schema}: {e}")
        return []


@st.cache_data(ttl=600, show_spinner=False)
def list_warehouses(ukey):
    try:
        return sorted((w.name, w.id) for w in get_ws().warehouses.list())
    except Exception as e:
        st.error(f"Could not list SQL warehouses: {e}")
        return []


def sql_connect(warehouse_id):
    token = user_token()
    if token:
        return dbsql.connect(
            server_hostname=HOSTNAME,
            http_path=f"/sql/1.0/warehouses/{warehouse_id}",
            access_token=token,
        )
    return dbsql.connect(
        server_hostname=HOSTNAME,
        http_path=f"/sql/1.0/warehouses/{warehouse_id}",
        credentials_provider=lambda: cfg.authenticate,
        _use_arrow_native_complex_types=False,
    )


def run_query(warehouse_id, sql_text):
    with sql_connect(warehouse_id) as conn:
        with conn.cursor() as cur:
            cur.execute(sql_text)
            return cur.fetchall_arrow().to_pandas()


def q(fqn):
    """Fully backtick-quoted table reference."""
    cat, sch, tbl = fqn.split(".")
    return f"`{cat}`.`{sch}`.`{tbl}`"


def esc(s):
    return s.replace("'", "''")


def _f(v):
    try:
        if v is None or pd.isna(v):
            return 0.0
        return float(v)
    except Exception:
        return 0.0


# --------------------------------------------------------------------------
# Staging: uploaded files + external database snapshots -> volume Parquet
# --------------------------------------------------------------------------

DB_TYPES = {
    "Amazon Redshift": {"dbtype": "redshift", "port": "5439"},
    "PostgreSQL": {"dbtype": "postgres", "port": "5432"},
    "MySQL": {"dbtype": "mysql", "port": "3306"},
    "Databricks SQL warehouse": {"dbtype": "databricks"},
}
MAX_STAGED_ROWS = 2_000_000

_TYPE_ALIASES = {
    "long": "long", "bigint": "long", "int": "int", "integer": "int",
    "smallint": "smallint", "short": "smallint", "tinyint": "tinyint",
    "double": "double", "float": "float", "real": "float",
    "string": "string", "varchar": "string", "char": "string", "text": "string",
    "boolean": "boolean", "bool": "boolean",
    "date": "date", "timestamp": "timestamp", "decimal": "decimal", "numeric": "decimal",
}


def _norm_type(t):
    """Canonicalize type names (long vs bigint, varchar vs string, ...) for drift checks."""
    return _TYPE_ALIASES.get((t or "").strip().lower(), (t or "").strip().lower())


def empty_bt():
    return {"lineage": [], "notebooks": [], "procedures": [], "errors": []}


def side_ref(side):
    """SQL reference for one side of the comparison (UC table or staged Parquet)."""
    if side.get("kind") == "uc":
        return q(side["fqn"])
    return side["sql_ref"]


def pd_cols(df):
    """[(column, sql-ish type)] from a pandas DataFrame."""
    out = []
    for c, d in df.dtypes.items():
        s = str(d)
        if s.startswith("datetime64"):
            t = "timestamp"
        elif s in ("int64", "Int64", "uint64", "int32", "Int32", "uint32", "int16", "uint16", "int8", "uint8"):
            t = "bigint" if "64" in s else "int"
        elif s in ("float64", "float32", "Float64", "Float32"):
            t = "double"
        elif s in ("bool", "boolean"):
            t = "boolean"
        else:
            t = "string"
        out.append((str(c).replace("`", ""), t))
    return out


def _safe_name(s):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", (s or "").strip()) or "dataset"


def stage_dataframe(df, name):
    """Land a pandas DataFrame as Parquet in the staging volume; return a side descriptor."""
    if df is None or len(df) == 0:
        raise ValueError("Nothing to stage — the file or table is empty.")
    label = _safe_name(name)
    ukey = _safe_name(user_key() or "local")
    path = f"/Volumes/{STAGING_VOLUME}/{ukey}/{label}-{uuid.uuid4().hex[:8]}.parquet"
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    buf.seek(0)
    get_ws().files.upload(file_path=path, contents=buf, overwrite=True)
    cols = pd_cols(df)
    quoted = ", ".join(f"`{c}`" for c, _ in cols)
    sql_ref = f"(SELECT {quoted} FROM read_files('{path}', format => 'parquet')) AS _staged"
    return {"kind": "staged", "label": label, "sql_ref": sql_ref, "cols": cols, "path": path, "n_rows": int(len(df))}


def read_uploaded_file(up):
    """pandas DataFrame from a Streamlit UploadedFile (csv / tsv / txt / xlsx / xls / json / parquet)."""
    suffix = (up.name or "").rsplit(".", 1)[-1].lower()
    if suffix in ("xlsx", "xls"):
        return pd.read_excel(up)
    if suffix == "json":
        return pd.read_json(up)
    if suffix == "parquet":
        return pd.read_parquet(up)
    if suffix == "tsv":
        return pd.read_csv(up, sep="\t")
    if suffix == "txt":
        return pd.read_csv(up, sep=None, engine="python")
    return pd.read_csv(up)


def _db_connect(dbcfg):
    if dbcfg["dbtype"] in ("redshift", "postgres"):
        import psycopg2
        return psycopg2.connect(
            host=dbcfg["host"], port=int(dbcfg["port"] or 5439), dbname=dbcfg["database"],
            user=dbcfg["user"], password=dbcfg["password"],
            connect_timeout=10, sslmode="prefer",
        )
    if dbcfg["dbtype"] == "mysql":
        import pymysql
        return pymysql.connect(
            host=dbcfg["host"], port=int(dbcfg["port"] or 3306),
            user=dbcfg["user"], password=dbcfg["password"], database=dbcfg["database"],
            connect_timeout=10,
        )
    raise ValueError(f"Unsupported database type: {dbcfg['dbtype']}")


def quote_db_ident(dbcfg, schema, table):
    if dbcfg["dbtype"] == "mysql":
        return f"`{schema}`.`{table}`"
    return f'"{schema}"."{table}"'


def list_db_tables(dbcfg):
    """Connect, verify, and list user tables as [(schema, table)]."""
    if dbcfg["dbtype"] == "databricks":
        conn = dbsql.connect(
            server_hostname=dbcfg["host"].replace("https://", "").replace("http://", ""),
            http_path=dbcfg["http_path"],
            access_token=dbcfg["token"],
        )
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchall_arrow()
        finally:
            conn.close()
        return []
    conn = _db_connect(dbcfg)
    try:
        excluded = "'pg_catalog', 'information_schema'" if dbcfg["dbtype"] in ("redshift", "postgres") \
            else "'mysql', 'information_schema', 'performance_schema', 'sys'"
        sql = (
            "SELECT table_schema, table_name FROM information_schema.tables "
            "WHERE table_type = 'BASE TABLE' AND table_schema NOT IN (" + excluded + ") "
            "ORDER BY table_schema, table_name"
        )
        df = pd.read_sql(sql, conn)
        return [(str(r[0]), str(r[1])) for r in df.itertuples(index=False)]
    finally:
        conn.close()


def fetch_db_table(dbcfg, ident):
    """Fetch an external table into pandas (with a row-count guard)."""
    if dbcfg["dbtype"] == "databricks":
        conn = dbsql.connect(
            server_hostname=dbcfg["host"].replace("https://", "").replace("http://", ""),
            http_path=dbcfg["http_path"],
            access_token=dbcfg["token"],
        )
        try:
            with conn.cursor() as cur:
                cur.execute(f"SELECT COUNT(*) AS n FROM {ident}")
                n = int(cur.fetchall_arrow().to_pandas()["n"][0])
                if n > MAX_STAGED_ROWS:
                    raise ValueError(f"{n:,} rows is too large to stage (limit {MAX_STAGED_ROWS:,}).")
                cur.execute(f"SELECT * FROM {ident}")
                return cur.fetchall_arrow().to_pandas()
        finally:
            conn.close()
    conn = _db_connect(dbcfg)
    try:
        n = int(pd.read_sql(f"SELECT COUNT(*) AS n FROM {ident}", conn)["n"].iloc[0])
        if n > MAX_STAGED_ROWS:
            raise ValueError(f"{n:,} rows is too large to stage (limit {MAX_STAGED_ROWS:,}).")
        return pd.read_sql(f"SELECT * FROM {ident}", conn)
    finally:
        conn.close()


# --------------------------------------------------------------------------
# Table metadata + backtrace of source notebooks / procedures
# --------------------------------------------------------------------------


def _type_str(tn):
    """type_name may arrive as a ColumnTypeName enum or a plain string."""
    if tn is None:
        return ""
    if hasattr(tn, "value"):
        return str(tn.value).lower()
    return str(tn).lower()


def table_columns(fqn):
    ti = get_ws().tables.get(full_name=fqn)
    return [(c.name, _type_str(c.type_name)) for c in (ti.columns or [])]


def backtrace(fqn, warehouse_id):
    """Find notebooks / procedures / upstream tables feeding this table."""
    cat, sch, tbl = fqn.split(".")
    out = {"lineage": [], "notebooks": [], "procedures": [], "errors": []}

    # 1) Upstream lineage from system tables (needs read on system.access).
    try:
        sql_text = (
            "SELECT entity_type, entity_id, source_table_full_name, "
            "MAX(event_time) AS last_seen "
            "FROM system.access.table_lineage "
            f"WHERE target_table_full_name = '{esc(fqn)}' "
            "GROUP BY entity_type, entity_id, source_table_full_name "
            "ORDER BY last_seen DESC LIMIT 20"
        )
        df = run_query(warehouse_id, sql_text)
        out["lineage"] = df.to_dict("records")
    except Exception as e:
        out["errors"].append(f"table lineage unavailable: {e}")

    # 2) Workspace search: notebooks that mention this table.
    try:
        resp = get_ws().api_client.do(
            "GET",
            "/api/2.0/workspace/search",
            query={"query": fqn, "max_results": "10"},
        )
        out["notebooks"] = [
            {"path": o.get("path", ""), "object_type": o.get("object_type", "")}
            for o in resp.get("res", [])
        ]
    except Exception as e:
        out["errors"].append(f"workspace search unavailable: {e}")

    # 3) Stored procedures / functions in this catalog referencing the table.
    try:
        sql_text = (
            "SELECT routine_schema, routine_name, routine_type, created "
            f"FROM `{cat}`.information_schema.routines "
            f"WHERE routine_definition ILIKE '%{esc(tbl)}%' "
            "ORDER BY routine_name LIMIT 20"
        )
        df = run_query(warehouse_id, sql_text)
        out["procedures"] = df.to_dict("records")
    except Exception as e:
        out["errors"].append(f"routines lookup unavailable: {e}")

    return out


# --------------------------------------------------------------------------
# Test-case derivation
# --------------------------------------------------------------------------


def key_candidates(names):
    out = []
    for n in names:
        ln = n.lower()
        if ln in ("id", "key") or ln.endswith("_id") or ln.endswith("_key"):
            out.append(n)
    return out[:3]


def derive_tests(src_cols, tgt_cols, src_bt, tgt_bt):
    """Build the candidate test list from both tables' schemas + backtrace."""
    src = dict(src_cols)
    tgt = dict(tgt_cols)
    shared = [n for n in src if n in tgt]
    tests = [
        {
            "name": "Schema drift",
            "category": "Schema",
            "description": "Columns added, missing, or retyped between source and target",
            "kind": "schema",
        },
        {
            "name": "Row count",
            "category": "Volume",
            "description": "Total row count on both sides and the difference",
            "kind": "rowcount",
        },
    ]
    if shared:
        tests.append({
            "name": "Null rates (shared columns)",
            "category": "Quality",
            "description": f"NULL fraction per shared column ({min(len(shared), 25)} columns)",
            "kind": "nulls",
            "cols": shared[:25],
        })
        tests.append({
            "name": "Distinct values (shared columns)",
            "category": "Quality",
            "description": f"Distinct count per shared column ({min(len(shared), 15)} columns)",
            "kind": "distinct",
            "cols": shared[:15],
        })
    keys = key_candidates(shared)
    if keys:
        tests.append({
            "name": "Duplicate key values",
            "category": "Quality",
            "description": f"Duplicate counts for candidate key columns: {', '.join(keys)}",
            "kind": "dupes",
            "cols": keys,
        })
    ts_cols = [n for n, t in src_cols if t in TIMESTAMP_TYPES and n in tgt]
    if ts_cols:
        tests.append({
            "name": "Freshness (max timestamp)",
            "category": "Volume",
            "description": f"Most recent value of date/timestamp columns: {', '.join(ts_cols[:3])}",
            "kind": "freshness",
            "cols": ts_cols[:3],
        })
    num_cols = [n for n, t in src_cols if t.startswith(NUMERIC_PREFIXES) and n in tgt]
    if num_cols:
        tests.append({
            "name": "Value ranges (numeric)",
            "category": "Quality",
            "description": f"Min/max of shared numeric columns ({min(len(num_cols), 8)} columns)",
            "kind": "ranges",
            "cols": num_cols[:8],
        })
    tests.append({
        "name": "Upstream lineage overlap",
        "category": "Lineage",
        "description": "Whether both tables share the same upstream source tables",
        "kind": "lineage",
    })
    return tests


# --------------------------------------------------------------------------
# Test execution -> gap report rows
# --------------------------------------------------------------------------


def execute_test(test, src, tgt, src_cols, tgt_cols, warehouse_id, src_bt, tgt_bt):
    kind = test["kind"]
    cols = test.get("cols", [])
    res = {"name": test["name"], "category": test["category"], "verdict": "INFO", "detail": None, "notes": ""}

    if kind == "schema":
        srcm, tgtm = dict(src_cols), dict(tgt_cols)
        rows = []
        for n in sorted(set(srcm) | set(tgtm)):
            if n in srcm and n not in tgtm:
                rows.append({"column": n, "source_type": srcm[n], "target_type": "", "status": "MISSING_IN_TARGET"})
            elif n in tgtm and n not in srcm:
                rows.append({"column": n, "source_type": "", "target_type": tgtm[n], "status": "ADDED_IN_TARGET"})
            elif _norm_type(srcm[n]) != _norm_type(tgtm[n]):
                rows.append({"column": n, "source_type": srcm[n], "target_type": tgtm[n], "status": "TYPE_MISMATCH"})
        df = pd.DataFrame(rows, columns=["column", "source_type", "target_type", "status"])
        res.update(
            detail=df,
            metric_label="Columns",
            metric_src=f"{len(srcm)}",
            metric_tgt=f"{len(tgtm)}",
            verdict="OK" if df.empty else "GAP",
            notes="Schemas are identical." if df.empty else f"{len(df)} schema difference(s) found.",
        )
        return res

    if kind == "rowcount":
        s = int(_f(run_query(warehouse_id, f"SELECT COUNT(*) AS c FROM {side_ref(src)}")["c"][0]))
        t = int(_f(run_query(warehouse_id, f"SELECT COUNT(*) AS c FROM {side_ref(tgt)}")["c"][0]))
        diff = s - t
        if s:
            notes = f"Target has {diff:+,} rows vs source ({diff / s * 100:+.1f}%)."
        else:
            notes = f"Target has {diff:+,} rows vs source."
        res.update(
            metric_label="Rows",
            metric_src=f"{s:,}",
            metric_tgt=f"{t:,}",
            verdict="OK" if s == t else "GAP",
            notes=notes,
        )
        return res

    if kind == "nulls":
        def null_rates(side):
            exprs = ", ".join(f"AVG(CASE WHEN `{c}` IS NULL THEN 1.0 ELSE 0.0 END) AS `{c}`" for c in cols)
            df = run_query(warehouse_id, f"SELECT {exprs} FROM {side_ref(side)}")
            return df.iloc[0].to_dict()

        s, t = null_rates(src), null_rates(tgt)
        rows = []
        for c in cols:
            sv, tv = _f(s.get(c)), _f(t.get(c))
            rows.append({"column": c, "source_null_rate": round(sv, 4), "target_null_rate": round(tv, 4), "delta": round(tv - sv, 4)})
        df = pd.DataFrame(rows)
        gap_cols = [r["column"] for r in rows if abs(r["delta"]) > 0.01]
        res.update(
            detail=df,
            verdict="GAP" if gap_cols else "OK",
            notes=f"Null-rate gap >1% in: {', '.join(gap_cols)}" if gap_cols else "Null rates match within 1%.",
        )
        return res

    if kind == "distinct":
        def distinct_counts(side):
            exprs = ", ".join(f"COUNT(DISTINCT `{c}`) AS `{c}`" for c in cols)
            df = run_query(warehouse_id, f"SELECT {exprs} FROM {side_ref(side)}")
            return df.iloc[0].to_dict()

        s, t = distinct_counts(src), distinct_counts(tgt)
        rows, gap_cols = [], []
        for c in cols:
            sv, tv = int(_f(s.get(c))), int(_f(t.get(c)))
            if sv and abs(tv - sv) / sv > 0.01:
                gap_cols.append(c)
            rows.append({"column": c, "source_distinct": sv, "target_distinct": tv, "delta": tv - sv})
        df = pd.DataFrame(rows)
        res.update(
            detail=df,
            verdict="GAP" if gap_cols else "OK",
            notes=f"Distinct-value gap >1% in: {', '.join(gap_cols)}" if gap_cols else "Distinct counts match within 1%.",
        )
        return res

    if kind == "dupes":
        def dupes(side):
            exprs = ", ".join(f"(COUNT(*) - COUNT(DISTINCT `{c}`)) AS `{c}`" for c in cols)
            df = run_query(warehouse_id, f"SELECT {exprs} FROM {side_ref(side)}")
            return df.iloc[0].to_dict()

        s, t = dupes(src), dupes(tgt)
        rows = []
        for c in cols:
            rows.append({"column": c, "source_duplicate_rows": int(_f(s.get(c))), "target_duplicate_rows": int(_f(t.get(c)))})
        df = pd.DataFrame(rows)
        total = int(df[["source_duplicate_rows", "target_duplicate_rows"]].to_numpy().sum())
        res.update(
            detail=df,
            verdict="GAP" if total > 0 else "OK",
            notes=f"{total} duplicate key value(s) across both sides." if total else "No duplicate key values found.",
        )
        return res

    if kind == "freshness":
        def fresh(side):
            exprs = ", ".join(f"MAX(`{c}`) AS `{c}`" for c in cols)
            df = run_query(warehouse_id, f"SELECT {exprs} FROM {side_ref(side)}")
            return df.iloc[0].to_dict()

        s, t = fresh(src), fresh(tgt)
        rows, gap = [], False
        for c in cols:
            sv, tv = s.get(c), t.get(c)
            older = (sv is not None) and ((tv is None) or (pd.isna(tv)) or (tv < sv))
            if older:
                gap = True
            rows.append({"column": c, "source_max": str(sv), "target_max": str(tv), "target_older": "yes" if older else "no"})
        first = cols[0]
        res.update(
            detail=pd.DataFrame(rows),
            metric_label=f"max({first})",
            metric_src=str(s.get(first)),
            metric_tgt=str(t.get(first)),
            verdict="GAP" if gap else "OK",
            notes="Target lags source on at least one timestamp column." if gap else "Target is at least as fresh as source.",
        )
        return res

    if kind == "ranges":
        def ranges(side):
            exprs = ", ".join(f"MIN(`{c}`) AS `{c}__min`, MAX(`{c}`) AS `{c}__max`" for c in cols)
            df = run_query(warehouse_id, f"SELECT {exprs} FROM {side_ref(side)}")
            return df.iloc[0].to_dict()

        s, t = ranges(src), ranges(tgt)
        rows = []
        for c in cols:
            rows.append({
                "column": c,
                "source_min": str(s.get(f"{c}__min")), "source_max": str(s.get(f"{c}__max")),
                "target_min": str(t.get(f"{c}__min")), "target_max": str(t.get(f"{c}__max")),
            })
        res.update(
            detail=pd.DataFrame(rows),
            verdict="INFO",
            notes="Compare numeric value ranges between both tables.",
        )
        return res

    if kind == "lineage":
        s_up = {r.get("source_table_full_name") for r in src_bt["lineage"] if r.get("source_table_full_name")}
        t_up = {r.get("source_table_full_name") for r in tgt_bt["lineage"] if r.get("source_table_full_name")}
        shared_up = sorted(s_up & t_up)
        rows = [{"upstream_table": u, "in_source_lineage": "yes" if u in s_up else "no", "in_target_lineage": "yes" if u in t_up else "no"} for u in sorted(s_up | t_up)]
        res.update(
            detail=pd.DataFrame(rows, columns=["upstream_table", "in_source_lineage", "in_target_lineage"]) if rows else None,
            metric_label="Upstream tables",
            metric_src=f"{len(s_up)}",
            metric_tgt=f"{len(t_up)}",
            verdict="INFO",
            notes=f"Shared upstream: {', '.join(shared_up)}" if shared_up else "No shared upstream tables found in lineage (or lineage not accessible).",
        )
        return res

    return res


# --------------------------------------------------------------------------
# UI helpers
# --------------------------------------------------------------------------


def picker(prefix):
    ukey = user_key()
    catalogs = list_catalogs(ukey)
    if not catalogs:
        st.warning("No catalogs are visible to you.")
        return None
    cat = st.selectbox("Catalog", catalogs, key=f"{prefix}_cat")
    if not cat:
        return None
    schemas = list_schemas(ukey, cat)
    if not schemas:
        st.warning(f"No schemas visible in catalog '{cat}'.")
        return None
    sch = st.selectbox("Schema", schemas, key=f"{prefix}_sch")
    if not sch:
        return None
    tables = list_tables(ukey, cat, sch)
    if not tables:
        st.warning(f"No tables visible in {cat}.{sch}.")
        return None
    types = {n: t for n, t in tables}
    tbl = st.selectbox("Table", list(types.keys()), key=f"{prefix}_tbl")
    if not tbl:
        return None
    st.caption(f"Type: {types.get(tbl, 'unknown')}")
    return f"{cat}.{sch}.{tbl}"


def side_picker(prefix):
    """Choose one side of the comparison: a UC table or a staged external dataset."""
    mode = st.radio("Data source", ["Unity Catalog table", "Staged external data"], key=f"{prefix}_mode", horizontal=True)
    if mode == "Unity Catalog table":
        fqn = picker(prefix)
        if not fqn:
            return None
        return {"kind": "uc", "label": fqn, "fqn": fqn}
    staged = st.session_state.get("staged", {})
    if not staged:
        st.info("Upload a file or connect a database in the sidebar first.")
        return None
    name = st.selectbox("Staged dataset", sorted(staged), key=f"{prefix}_staged")
    if not name:
        return None
    side = dict(staged[name])
    side["label"] = name
    return side


def show_backtrace(fqn, bt):
    st.markdown(f"**`{fqn}`**")
    with st.expander("Upstream lineage (system.access.table_lineage)"):
        if bt["lineage"]:
            st.dataframe(pd.DataFrame(bt["lineage"]), hide_index=True, use_container_width=True)
            st.caption("entity_id is the notebook/job/pipeline that wrote rows into this table.")
        else:
            st.caption("No upstream lineage found (table may be new, or system.access is not accessible to you).")
    with st.expander("Notebooks referencing this table (workspace search)"):
        if bt["notebooks"]:
            for nb in bt["notebooks"]:
                st.markdown(f"* `{nb['path']}` (`{nb['object_type']}`)")
        else:
            st.caption("No notebooks found referencing this table.")
    with st.expander("Procedures / functions referencing this table"):
        if bt["procedures"]:
            st.dataframe(pd.DataFrame(bt["procedures"]), hide_index=True, use_container_width=True)
        else:
            st.caption("No stored procedures or functions found in this catalog referencing the table.")
    for err in bt["errors"]:
        st.caption(f"⚠️ {err}")


def render_results(results):
    gaps = sum(1 for r in results if r["verdict"] == "GAP")
    oks = sum(1 for r in results if r["verdict"] == "OK")
    m1, m2, m3 = st.columns(3)
    m1.metric("Gaps found", gaps)
    m2.metric("Checks passed", oks)
    m3.metric("Checks run", len(results))
    icons = {"GAP": "🔴", "OK": "🟢", "INFO": "🔵"}
    for r in results:
        st.markdown(f"### {icons[r['verdict']]} {r['name']} · `{r['category']}`")
        c1, c2, c3 = st.columns([4, 1.5, 1.5])
        c1.write(r.get("notes", ""))
        if r.get("metric_label"):
            c2.metric(f"Source · {r['metric_label']}", r.get("metric_src", ""))
            c3.metric(f"Target · {r['metric_label']}", r.get("metric_tgt", ""))
        if r.get("detail") is not None and not r["detail"].empty:
            st.dataframe(r["detail"], hide_index=True, use_container_width=True)
        st.divider()


def backtrace_md(bt):
    lines = []
    if bt["lineage"]:
        lines.append(pd.DataFrame(bt["lineage"]).to_markdown(index=False))
    else:
        lines.append("_No upstream lineage found._")
    lines.append("")
    if bt["notebooks"]:
        lines.append("**Notebooks referencing this table:**")
        lines += [f"- `{nb['path']}`" for nb in bt["notebooks"]]
        lines.append("")
    if bt["procedures"]:
        lines.append("**Procedures / functions referencing this table:**")
        lines.append(pd.DataFrame(bt["procedures"]).to_markdown(index=False))
        lines.append("")
    for err in bt["errors"]:
        lines.append(f"_Note: {err}_")
    lines.append("")
    return lines


def build_report(results, src, tgt, src_bt, tgt_bt):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    gaps = sum(1 for r in results if r["verdict"] == "GAP")
    oks = sum(1 for r in results if r["verdict"] == "OK")
    lines = [
        "# Gap Analysis Report", "",
        f"Generated: {now}", "",
        "| Side | Table |", "| --- | --- |", f"| Source | `{src['label']}` |", f"| Target | `{tgt['label']}` |", "",
        "## Summary", "",
        f"- Gaps found: **{gaps}**", f"- Checks passed: {oks}", f"- Checks run: {len(results)}", "",
        "## Source backtrace", "",
    ]
    lines += backtrace_md(src_bt)
    lines += ["## Target backtrace", ""]
    lines += backtrace_md(tgt_bt)
    lines += ["## Test results", ""]
    icons = {"GAP": "🔴", "OK": "🟢", "INFO": "🔵"}
    for r in results:
        lines += [f"### {icons[r['verdict']]} {r['name']} · `{r['category']}`", "", r.get("notes", ""), ""]
        if r.get("detail") is not None and not r["detail"].empty:
            lines.append(r["detail"].to_markdown(index=False))
            lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Main page
# --------------------------------------------------------------------------


def main():
    st.title("🔍 Unity Catalog Gap Analysis")
    st.caption("Compare two datasets side by side: Unity Catalog tables, uploaded files (CSV / Excel / JSON / Parquet), or tables pulled on the spot from an external database (Databricks SQL, Redshift, PostgreSQL, MySQL). All access uses your own permissions.")

    ukey = user_key()
    warehouses = list_warehouses(ukey)
    if not warehouses:
        st.warning("No SQL warehouse is available to run comparison queries. Ask an admin for warehouse access.")
        return
    with st.sidebar:
        st.header("Settings")
        wh_name = st.selectbox("SQL warehouse", [w[0] for w in warehouses], key="warehouse")
        warehouse_id = dict(warehouses)[wh_name]
        st.caption("All queries run as your user; you only see tables you can access.")
        if user_token():
            st.caption("Auth: user authorization (on-behalf-of you)")
        else:
            st.caption("Auth: app service principal (local mode)")

        st.divider()
        st.header("Bring your own data")
        st.session_state.setdefault("staged", {})

        with st.expander("📤 Upload a data file"):
            up = st.file_uploader(
                "CSV, TSV, TXT, Excel, JSON, or Parquet from your device",
                type=["csv", "tsv", "txt", "xlsx", "xls", "json", "parquet"],
                key="up_file",
            )
            default_name = _safe_name((up.name or "upload").rsplit(".", 1)[0]) if up else ""
            name = st.text_input("Dataset name", value=default_name, key="up_name", placeholder="e.g. orders_export")
            if st.button("Stage uploaded file", use_container_width=True, key="up_stage"):
                if up is None:
                    st.error("Choose a file first.")
                else:
                    try:
                        with st.spinner("Reading and staging file..."):
                            df = read_uploaded_file(up)
                            side = stage_dataframe(df, name or default_name or "upload")
                        st.session_state["staged"][side["label"]] = side
                        st.success(f"Staged '{side['label']}': {side['n_rows']:,} rows, {len(side['cols'])} columns.")
                    except Exception as e:
                        st.error(f"Could not stage file: {e}")

        with st.expander("🔌 Connect an external database"):
            db_label = st.selectbox("Database type", list(DB_TYPES), key="db_type")
            dinfo = DB_TYPES[db_label]
            with st.form("db_form"):
                host = st.text_input("Host", placeholder="e.g. my-cluster.xxxxx.us-east-1.redshift.amazonaws.com")
                if dinfo["dbtype"] == "databricks":
                    http_path = st.text_input("HTTP path", placeholder="/sql/1.0/warehouses/<id>")
                    token = st.text_input("Personal access token", type="password")
                    port = database = user = password = ""
                else:
                    port = st.text_input("Port", value=dinfo["port"])
                    database = st.text_input("Database")
                    user = st.text_input("User")
                    password = st.text_input("Password", type="password")
                    http_path = token = ""
                submitted = st.form_submit_button("Connect", use_container_width=True)
            if submitted:
                dbcfg = {
                    "dbtype": dinfo["dbtype"], "host": host.strip(), "port": port.strip(),
                    "database": database.strip(), "user": user.strip(), "password": password,
                    "http_path": http_path.strip(), "token": token,
                }
                try:
                    tables = list_db_tables(dbcfg)
                    dbcfg["tables"] = tables
                    st.session_state["dbconn"] = dbcfg
                    st.success("Connected.")
                except Exception as e:
                    st.session_state.pop("dbconn", None)
                    st.error(f"Connection failed: {e}")

            conn = st.session_state.get("dbconn")
            if conn:
                st.caption(f"🔗 {conn['host']}")
                if st.button("Disconnect", key="db_disconnect"):
                    st.session_state.pop("dbconn", None)
                    st.rerun()
                if conn["dbtype"] == "databricks":
                    raw = st.text_input("Table (catalog.schema.table)", key="db_fqn", placeholder="catalog.schema.table")
                    if st.button("Load table into staging", key="db_load", use_container_width=True):
                        try:
                            parts = [p.strip().strip("`") for p in raw.split(".")]
                            if len(parts) != 3 or not all(parts):
                                raise ValueError("Enter the table as catalog.schema.table")
                            ident = ".".join(f"`{p}`" for p in parts)
                            df = fetch_db_table(conn, ident)
                            side = stage_dataframe(df, f"db_{parts[1]}_{parts[2]}")
                            st.session_state["staged"][side["label"]] = side
                            st.success(f"Staged '{side['label']}': {side['n_rows']:,} rows.")
                        except Exception as e:
                            st.error(f"Could not load table: {e}")
                else:
                    options = [f"{s}.{t}" for s, t in conn.get("tables", [])]
                    pick = st.selectbox("Table", options or ["— none found —"], key="db_table")
                    if options and pick and st.button("Load table into staging", key="db_load", use_container_width=True):
                        schema, table = pick.split(".", 1)
                        try:
                            ident = quote_db_ident(conn, schema, table)
                            df = fetch_db_table(conn, ident)
                            side = stage_dataframe(df, f"db_{schema}_{table}")
                            st.session_state["staged"][side["label"]] = side
                            st.success(f"Staged '{side['label']}': {side['n_rows']:,} rows.")
                        except Exception as e:
                            st.error(f"Could not load table: {e}")

        staged = st.session_state.get("staged", {})
        if staged:
            st.caption(f"Staged datasets ({len(staged)}) — pick them as either side of the comparison:")
            for nm in sorted(staged):
                sd = staged[nm]
                r1, r2 = st.columns([4, 1])
                r1.caption(f"{nm} · {sd['n_rows']:,} rows × {len(sd['cols'])} cols")
                if r2.button("✖", key=f"rm_{nm}", help="Remove this staged dataset and delete its file"):
                    try:
                        get_ws().files.delete(sd["path"])
                    except Exception:
                        pass
                    st.session_state["staged"].pop(nm, None)
                    st.rerun()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Source")
        src = side_picker("src")
    with c2:
        st.subheader("Target")
        tgt = side_picker("tgt")

    st.divider()
    if not (src and tgt):
        st.info("Pick two sides to compare (UC tables, staged uploads, or external-DB snapshots), then hit Compare.")
        return
    if src["kind"] == "uc" and tgt["kind"] == "uc" and src["fqn"] == tgt["fqn"]:
        st.warning("Source and target are the same table — pick two different tables to compare.")
        return

    if st.button("Compare", type="primary", use_container_width=True):
        with st.spinner("Reading schemas and deriving test cases..."):
            try:
                src_cols = table_columns(src["fqn"]) if src["kind"] == "uc" else src["cols"]
            except Exception as e:
                st.error(f"Cannot read source {src['label']}: {e}")
                return
            try:
                tgt_cols = table_columns(tgt["fqn"]) if tgt["kind"] == "uc" else tgt["cols"]
            except Exception as e:
                st.error(f"Cannot read target {tgt['label']}: {e}")
                return
            src_bt = backtrace(src["fqn"], warehouse_id) if src["kind"] == "uc" else empty_bt()
            tgt_bt = backtrace(tgt["fqn"], warehouse_id) if tgt["kind"] == "uc" else empty_bt()
            tests = derive_tests(src_cols, tgt_cols, src_bt, tgt_bt)
            st.session_state["analysis"] = {
                "src": src, "tgt": tgt,
                "src_cols": src_cols, "tgt_cols": tgt_cols,
                "src_bt": src_bt, "tgt_bt": tgt_bt,
                "tests": tests,
            }
            st.session_state.pop("results", None)

    if "analysis" not in st.session_state:
        return
    a = st.session_state["analysis"]

    st.subheader("Backtrace: source notebooks & procedures")
    b1, b2 = st.columns(2)
    with b1:
        show_backtrace(a["src"]["label"], a["src_bt"])
    with b2:
        show_backtrace(a["tgt"]["label"], a["tgt_bt"])

    st.subheader("Derived test cases")
    df = pd.DataFrame([
        {"Run": False, "Test": t["name"], "Category": t["category"], "Description": t["description"]}
        for t in a["tests"]
    ])
    edited = st.data_editor(df, disabled=["Test", "Category", "Description"], hide_index=True, use_container_width=True, key="tests_editor")
    if st.button("Run selected tests", type="primary", use_container_width=True):
        sel = edited[edited["Run"]]
        if sel.empty:
            st.warning("Tick at least one test case to run.")
        else:
            results = []
            progress = st.progress(0.0, text="Running tests...")
            by_name = {t["name"]: t for t in a["tests"]}
            for i, name in enumerate(sel["Test"]):
                try:
                    results.append(execute_test(
                        by_name[name], a["src"], a["tgt"],
                        a["src_cols"], a["tgt_cols"], warehouse_id,
                        a["src_bt"], a["tgt_bt"],
                    ))
                except Exception as e:
                    results.append({"name": name, "category": "", "verdict": "GAP", "detail": None, "notes": f"Test failed to run: {e}"})
                progress.progress((i + 1) / len(sel), text=f"Running tests ({i + 1}/{len(sel)})...")
            st.session_state["results"] = results

    if "results" not in st.session_state:
        return

    st.divider()
    st.subheader("Gap analysis report")
    render_results(st.session_state["results"])
    report = build_report(st.session_state["results"], a["src"], a["tgt"], a["src_bt"], a["tgt_bt"])
    fname = f"gap_analysis_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}.md"
    st.download_button("Download report (Markdown)", report, file_name=fname, mime="text/markdown")


main()
