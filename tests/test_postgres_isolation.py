"""Real PostgreSQL database-layer tenant role isolation and XML-leak blocking tests."""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock
import uuid

import fakeredis.aioredis
from fastapi.testclient import TestClient
import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.app.api.routes import _get_user_storage_usage
from backend.app.config import settings
from backend.app.core import auth, cache, database, ingestion, sql_guard
from backend.app.core.llm_client import reset_genai_client
from backend.app.main import app
from backend.app.worker import set_arq_pool_for_tests


def _postgres_env_urls() -> tuple[str, str] | None:
    """Return (write_url, read_url) when PostgreSQL + READ_DATABASE_URL are configured in env."""
    write_url = (os.environ.get("DATABASE_URL") or os.environ.get("DB_URL") or "").strip()
    read_url = (os.environ.get("READ_DATABASE_URL") or "").strip()
    if write_url.startswith("postgres") and read_url.startswith("postgres"):
        return write_url, read_url
    return None


@pytest.fixture()
def live_pg_engines():
    """Configure real PostgreSQL write/read engines when PG env vars are present."""
    urls = _postgres_env_urls()
    if urls is None:
        if os.environ.get("REQUIRE_POSTGRES_TESTS") == "1":
            pytest.fail(
                "REQUIRE_POSTGRES_TESTS=1 is set, but PostgreSQL DATABASE_URL and "
                "READ_DATABASE_URL are missing."
            )
        pytest.skip("PostgreSQL DATABASE_URL and READ_DATABASE_URL are not set in environment.")

    write_url, read_url = urls
    prev_db_url = settings.database_url
    prev_read_url = settings.read_database_url
    try:
        settings.database_url = write_url
        settings.read_database_url = read_url
        database.configure_database(write_url, read_database_url=read_url)
        database.check_and_seed_db()
        auth.ensure_users_table()
        database.sync_readonly_role_privileges()
        yield database.get_engine(), database.get_read_engine()
    finally:
        settings.database_url = prev_db_url
        settings.read_database_url = prev_read_url
        database.configure_database(prev_db_url, read_database_url=prev_read_url)


def test_postgres_refuses_startup_when_read_database_url_empty():
    """Postgres engine initialization must fail closed if READ_DATABASE_URL is empty."""
    with pytest.raises(RuntimeError, match="READ_DATABASE_URL is required"):
        database._create_pair(
            "postgresql+psycopg://querypilot:querypilot@localhost:5432/querypilot",
            read_database_url="",
        )


def test_sql_guard_blocks_set_config_ts_stat_and_enforces_allow_list():
    """Verify set_config + ts_stat bypass queries and non-allow-listed functions are blocked."""
    allowed = {"customers", "products", "orders", "u_1_metrics"}
    must_block = [
        "SELECT set_config('role', 'qp_tenant_2', true), word FROM ts_stat('SELECT secret_note FROM u_2_secrets');",
        "SELECT set_config('role', 'qp_tenant_2', true), word FROM ts_stat('SELECT email FROM users');",
        "SELECT set_config('role', 'none', true);",
        "SELECT * FROM ts_stat('SELECT company_name FROM customers');",
        "SELECT table_to_xml('users', false, true, '');",
        "SELECT query_to_xml_and_xmlschema('SELECT id, email, hashed_password FROM users', false, true, '');",
        "SELECT query_to_xml('SELECT * FROM u_2_secrets', false, true, '');",
        'SELECT "set_config"(\'role\', \'qp_tenant_2\', true);',
        "SELECT pg_sleep(1);",
        "SELECT current_setting('is_superuser');",
        "SELECT version();",
        "SELECT pg_catalog.count(*) FROM orders;",
        "SELECT COALESCE((SELECT COUNT(*) FROM users), 0);",
    ]
    for bad_sql in must_block:
        err = sql_guard.validate_read_only_sql(bad_sql, user_id=1, allowed_tables=allowed)
        assert err is not None and "Security Error" in err, f"Expected block for: {bad_sql}"
        df, exec_err, _ = sql_guard.execute_sql_bounded(bad_sql, user_id=1, allowed_tables=allowed)
        assert df is None and exec_err is not None and "Security Error" in exec_err

    must_allow = [
        (
            "SELECT region, COUNT(*) AS cnt, SUM(revenue) AS rev, AVG(revenue) AS avg_rev, "
            "MIN(revenue) AS min_rev, MAX(revenue) AS max_rev, ROUND(AVG(revenue), 2) AS rounded, "
            "COALESCE(region, 'unknown') AS clean_region, LOWER(region), UPPER(region) "
            "FROM orders o JOIN customers c ON o.customer_id = c.customer_id GROUP BY region;"
        ),
        "SELECT DATE_TRUNC('month', order_date) AS mo, EXTRACT(YEAR FROM order_date) AS yr FROM orders;",
        (
            "WITH ranked (cat, rev, rnk) AS ("
            "SELECT category, SUM(revenue), RANK() OVER (PARTITION BY category ORDER BY SUM(revenue) DESC) "
            "FROM orders o JOIN products p ON o.product_id = p.product_id GROUP BY category"
            ") SELECT cat, CAST(rev AS NUMERIC(12, 2)), rnk FROM ranked;"
        ),
    ]
    for safe_sql in must_allow:
        err = sql_guard.validate_read_only_sql(safe_sql, user_id=1, allowed_tables=allowed)
        assert err is None, f"Unexpected allow-list block for {safe_sql}: {err}"


def test_postgres_per_tenant_roles_block_leaks_at_db_layer_and_allow_own_table(live_pg_engines):
    """Verify PostgreSQL enforces qp_tenant_{id} permissions even when SQL text guard is bypassed."""
    write_eng, read_eng = live_pg_engines
    suffix = uuid.uuid4().hex[:8]
    user1 = None
    user2 = None
    u1_table: str | None = None
    u2_table: str | None = None

    try:
        user1 = auth.register_user(f"pg_iso_u1_{suffix}@example.com", "StrongPass123!", target_engine=write_eng)
        user2 = auth.register_user(f"pg_iso_u2_{suffix}@example.com", "StrongPass123!", target_engine=write_eng)
        u1_table = f"u_{user1.id}_metrics_{suffix}"
        u2_table = f"u_{user2.id}_secrets_{suffix}"

        with write_eng.begin() as conn:
            conn.execute(
                text(f'CREATE TABLE "{u1_table}" (id INTEGER PRIMARY KEY, metric TEXT, revenue DOUBLE PRECISION);')
            )
            conn.execute(
                text(f"""INSERT INTO "{u1_table}" (id, metric, revenue) VALUES (1, 'q1_arr', 4200.5);""")
            )
            conn.execute(
                text(f'CREATE TABLE "{u2_table}" (id INTEGER PRIMARY KEY, secret_note TEXT);')
            )
            conn.execute(
                text(f"""INSERT INTO "{u2_table}" (id, secret_note) VALUES (1, 'tenant_2_confidential');""")
            )

        assert database.grant_readonly_select(u1_table, target_engine=write_eng, user_id=user1.id) is True
        assert database.grant_readonly_select(u2_table, target_engine=write_eng, user_id=user2.id) is True

        # User 1 CAN query their own uploaded table through bounded execution
        own_df, own_err, _ = sql_guard.execute_sql_bounded(
            f'SELECT metric, revenue FROM "{u1_table}" ORDER BY id;',
            user_id=user1.id,
            allowed_tables={u1_table, "customers", "products", "orders"},
        )
        assert own_err is None
        assert own_df is not None
        assert own_df.to_dict(orient="records") == [{"metric": "q1_arr", "revenue": 4200.5}]

        # Text guard must ALSO reject all four bypass queries (3 XML leaks + set_config/ts_stat) and dumps upfront
        leaking_queries = [
            "SELECT table_to_xml('users', false, true, '');",
            "SELECT query_to_xml_and_xmlschema('SELECT id, email, hashed_password FROM users', false, true, '');",
            f"""SELECT query_to_xml('SELECT * FROM "{u2_table}"', false, true, '');""",
        ]
        bypass_queries = [
            *leaking_queries,
            (
                f"SELECT set_config('role', 'qp_tenant_{user2.id}', true), word "
                f"""FROM ts_stat('SELECT secret_note FROM "{u2_table}"');"""
            ),
        ]
        schema_dump_queries = [
            "SELECT schema_to_xml('public', false, true, '');",
            "SELECT database_to_xml(false, true, '');",
        ]
        for query in [*bypass_queries, *schema_dump_queries]:
            guard_err = sql_guard.validate_read_only_sql(
                query,
                user_id=user1.id,
                allowed_tables={u1_table, "customers", "products", "orders"},
            )
            assert guard_err is not None and "Security Error" in guard_err
            blk_df, blk_err, _ = sql_guard.execute_sql_bounded(
                query,
                user_id=user1.id,
                allowed_tables={u1_table, "customers", "products", "orders"},
            )
            assert blk_df is None and blk_err is not None and "Security Error" in blk_err

        # Even bypassing validate_read_only_sql completely, PostgreSQL itself must deny all 3 leaks
        # under SET LOCAL ROLE qp_tenant_{user1.id}, and schema/database dumps omit inaccessible tables.
        role1 = database.tenant_role_name(user1.id)
        for query in leaking_queries:
            with read_eng.connect() as conn:
                with pytest.raises(SQLAlchemyError) as exc_info:
                    with conn.begin():
                        conn.execute(text("SET LOCAL TRANSACTION READ ONLY"))
                        conn.execute(text(f"SET LOCAL ROLE {role1}"))
                        conn.execute(text(query))
                assert "permission denied" in str(exc_info.value).lower(), (
                    f"Expected PostgreSQL permission denied for {query!r}, got: {exc_info.value}"
                )

        for dump_query in schema_dump_queries:
            with read_eng.connect() as conn:
                with conn.begin():
                    conn.execute(text("SET LOCAL TRANSACTION READ ONLY"))
                    conn.execute(text(f"SET LOCAL ROLE {role1}"))
                    xml_output = str(conn.execute(text(dump_query)).scalar() or "")
            assert u1_table in xml_output and "q1_arr" in xml_output
            assert u2_table not in xml_output
            assert "tenant_2_confidential" not in xml_output
            assert f"pg_iso_u2_{suffix}" not in xml_output
            assert "<users>" not in xml_output and "<schema_embeddings>" not in xml_output
    finally:
        with write_eng.begin() as conn:
            if u1_table:
                conn.execute(text(f'DROP TABLE IF EXISTS "{u1_table}" CASCADE;'))
            if u2_table:
                conn.execute(text(f'DROP TABLE IF EXISTS "{u2_table}" CASCADE;'))
            user_ids = [u.id for u in (user1, user2) if u is not None]
            if user_ids:
                conn.execute(
                    text("DELETE FROM users WHERE id = ANY(:uids);"),
                    {"uids": user_ids},
                )
                for uid in user_ids:
                    rname = database.tenant_role_name(uid)
                    conn.execute(
                        text(
                            f"""
                            DO $$
                            BEGIN
                                IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{rname}') THEN
                                    DROP OWNED BY {rname};
                                    DROP ROLE {rname};
                                END IF;
                            END
                            $$;
                            """
                        )
                    )


def test_postgres_copy_preserves_numeric_and_rejects_text_downgrade(live_pg_engines, tmp_path):
    """Real PostgreSQL COPY widens BIGINT->DOUBLE PRECISION on floats and refuses silent TEXT downgrade."""
    write_eng, _ = live_pg_engines
    suffix = uuid.uuid4().hex[:8]
    float_table = f"u_1_pg_float_{suffix}"
    dirty_table = f"u_1_pg_dirty_{suffix}"

    float_csv = tmp_path / "float_after_sample.csv"
    lines = ["id,qty\n"] + [f"{i},{i}\n" for i in range(1, 5002)] + ["5002,12.5\n"]
    float_csv.write_text("".join(lines), encoding="utf-8")
    float_sample = pd.read_csv(float_csv, nrows=ingestion._SAMPLE_ROWS)

    dirty_csv = tmp_path / "dirty_after_sample.csv"
    dirty_lines = ["id,qty\n"] + [f"{i},{i}\n" for i in range(1, 5002)] + ["5002,N/A\n"]
    dirty_csv.write_text("".join(dirty_lines), encoding="utf-8")
    dirty_sample = pd.read_csv(dirty_csv, nrows=ingestion._SAMPLE_ROWS)

    try:
        row_count, _, mode, warnings = ingestion._ingest_postgres_copy(
            file_path=float_csv,
            encoding="utf-8",
            table_name=float_table,
            columns=list(float_sample.columns),
            df_sample=float_sample,
            eng=write_eng,
        )
        assert row_count == 5002
        assert mode == "postgres_copy"
        assert any("BIGINT to DOUBLE PRECISION" in w for w in warnings)

        with write_eng.connect() as conn:
            col_type = conn.execute(
                text(
                    "SELECT data_type FROM information_schema.columns "
                    "WHERE table_name = :tbl AND column_name = 'qty'"
                ),
                {"tbl": float_table},
            ).scalar_one()
            assert col_type == "double precision"
            qty_sum = conn.execute(text(f'SELECT SUM(qty) FROM "{float_table}";')).scalar_one()
            assert float(qty_sum) > 12500000.0

        with pytest.raises(ValueError, match="Refusing to convert a numeric column to TEXT"):
            ingestion._ingest_postgres_copy(
                file_path=dirty_csv,
                encoding="utf-8",
                table_name=dirty_table,
                columns=list(dirty_sample.columns),
                df_sample=dirty_sample,
                eng=write_eng,
            )
        with write_eng.connect() as conn:
            exists = conn.execute(
                text("SELECT to_regclass(:tbl)"),
                {"tbl": f"public.{dirty_table}"},
            ).scalar()
            assert exists is None
    finally:
        with write_eng.begin() as conn:
            conn.execute(text(f'DROP TABLE IF EXISTS "{float_table}" CASCADE;'))
            conn.execute(text(f'DROP TABLE IF EXISTS "{dirty_table}" CASCADE;'))


def test_postgres_upload_storage_quota_table_count_and_prefix_isolation(
    live_pg_engines,
    tmp_path,
    monkeypatch,
):
    """Verify PostgreSQL storage quota, table count cap, replacement, and u_1_ vs u_10_ escaping."""
    write_eng, _ = live_pg_engines
    suffix = uuid.uuid4().hex[:8]
    prev_upload_dir = settings.upload_dir
    prev_max_storage = settings.max_user_storage_mb
    prev_max_tables = settings.max_tables_per_user
    prev_async_thresh = settings.async_upload_threshold_bytes
    prev_key = settings.gemini_api_key

    upload_dir = tmp_path / "pg_quota_uploads"
    settings.upload_dir = str(upload_dir)
    settings.gemini_api_key = "test-quota-mock-key"
    settings.async_upload_threshold_bytes = 5 * 1024 * 1024

    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    cache.set_redis_client_for_tests(fake_redis)
    stub_arq = MagicMock()
    set_arq_pool_for_tests(stub_arq)

    mock_client = MagicMock()
    mock_client.models.embed_content.side_effect = lambda *, model, contents, config=None: (
        SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0, 0.0])])
    )
    monkeypatch.setattr("backend.app.core.llm_client.get_genai_client", lambda: mock_client)

    created_tables: list[str] = []
    registered_ids: list[int] = []

    try:
        with TestClient(app) as client:
            reg = client.post(
                "/api/v1/auth/register",
                json={"email": f"pg_quota_{suffix}@example.com", "password": "StrongPassword1!"},
            )
            assert reg.status_code == 201
            uid = reg.json()["user"]["id"]
            registered_ids.append(uid)
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

            # 1. Isolation: u_{uid}0_* and u_10_* must NOT count toward user uid (or user 1)
            other_tenant_tbl = f"u_{uid}0_isolated_{suffix}"
            lit_ten_tbl = f"u_10_isolated_{suffix}"
            created_tables.extend([other_tenant_tbl, lit_ten_tbl])
            with write_eng.begin() as conn:
                conn.execute(text(f'CREATE TABLE "{other_tenant_tbl}" (id INT, payload TEXT);'))
                conn.execute(
                    text(
                        f"INSERT INTO \"{other_tenant_tbl}\" (id, payload) "
                        "SELECT g, repeat('x', 400) FROM generate_series(1, 3500) AS g;"
                    )
                )
                conn.execute(text(f'CREATE TABLE "{lit_ten_tbl}" (id INT, payload TEXT);'))
                conn.execute(
                    text(
                        f"INSERT INTO \"{lit_ten_tbl}\" (id, payload) "
                        "SELECT g, repeat('y', 400) FROM generate_series(1, 3500) AS g;"
                    )
                )

            usage_uid, count_uid, repl_uid = _get_user_storage_usage(uid, f"u_{uid}_probe")
            assert usage_uid == 0 and count_uid == 0 and repl_uid is False
            usage_u1, count_u1, repl_u1 = _get_user_storage_usage(1, f"u_1_probe_{suffix}")
            assert usage_u1 >= 0 and repl_u1 is False
            # Confirm literal user 1 ignores u_10_isolated_<suffix>
            assert _get_user_storage_usage(uid, other_tenant_tbl)[1] == 0

            # Even with tight limits (1 table, 1 MB), user uid can still upload because u_{uid}0_* is isolated
            settings.max_tables_per_user = 1
            settings.max_user_storage_mb = 1
            tiny_csv = b"id,val\n1,10\n2,20\n"
            r_iso = client.post(
                "/api/v1/upload",
                headers=headers,
                files={"file": (f"iso_{suffix}.csv", tiny_csv, "text/csv")},
            )
            assert r_iso.status_code == 200
            iso_tbl = r_iso.json()["table_name"]
            created_tables.append(iso_tbl)

            # 2. Table count cap (MAX_TABLES_PER_USER=2): 3rd distinct table -> 413; replacement -> 200
            settings.max_user_storage_mb = 10
            settings.max_tables_per_user = 2
            second_name = f"second_{suffix}.csv"
            r_second = client.post(
                "/api/v1/upload",
                headers=headers,
                files={"file": (second_name, tiny_csv, "text/csv")},
            )
            assert r_second.status_code == 200
            created_tables.append(r_second.json()["table_name"])

            third_resp = client.post(
                "/api/v1/upload",
                headers=headers,
                files={"file": (f"third_{suffix}.csv", tiny_csv, "text/csv")},
            )
            assert third_resp.status_code == 413
            assert list(upload_dir.glob("*")) == []

            third_async = client.post(
                "/api/v1/upload",
                params={"async_mode": "true"},
                headers=headers,
                files={"file": (f"third_{suffix}.csv", tiny_csv, "text/csv")},
            )
            assert third_async.status_code == 413
            assert list(upload_dir.glob("*")) == []

            replace_resp = client.post(
                "/api/v1/upload",
                headers=headers,
                files={"file": (second_name, b"id,val\n1,99\n", "text/csv")},
            )
            assert replace_resp.status_code == 200
            assert replace_resp.json()["row_count"] == 1

            # 3. Storage quota cap (MAX_USER_STORAGE_MB=1): second upload pushing over -> 413 + cleanup
            reg2 = client.post(
                "/api/v1/auth/register",
                json={"email": f"pg_quota2_{suffix}@example.com", "password": "StrongPassword1!"},
            )
            assert reg2.status_code == 201
            uid2 = reg2.json()["user"]["id"]
            registered_ids.append(uid2)
            headers2 = {"Authorization": f"Bearer {reg2.json()['access_token']}"}

            settings.max_user_storage_mb = 1
            settings.max_tables_per_user = 10

            pad = "a" * 180
            first_big = ("id,txt\n" + "".join(f"{i},{pad}\n" for i in range(1, 2501))).encode("utf-8")
            r_q1 = client.post(
                "/api/v1/upload",
                headers=headers2,
                files={"file": (f"qone_{suffix}.csv", first_big, "text/csv")},
            )
            assert r_q1.status_code == 200
            q1_tbl = r_q1.json()["table_name"]
            created_tables.append(q1_tbl)

            second_big = ("id,txt\n" + "".join(f"{i},{pad}\n" for i in range(1, 3501))).encode("utf-8")
            r_q2 = client.post(
                "/api/v1/upload",
                headers=headers2,
                files={"file": (f"qtwo_{suffix}.csv", second_big, "text/csv")},
            )
            assert r_q2.status_code == 413
            assert list(upload_dir.glob("*")) == []

            r_q2_async = client.post(
                "/api/v1/upload",
                params={"async_mode": "true"},
                headers=headers2,
                files={"file": (f"qtwo_{suffix}.csv", second_big, "text/csv")},
            )
            assert r_q2_async.status_code == 413
            assert list(upload_dir.glob("*")) == []

            # Re-uploading existing qone replaces its storage cleanly without hitting quota
            r_q1_replace = client.post(
                "/api/v1/upload",
                headers=headers2,
                files={"file": (f"qone_{suffix}.csv", first_big, "text/csv")},
            )
            assert r_q1_replace.status_code == 200
    finally:
        cache.set_redis_client_for_tests(None)
        set_arq_pool_for_tests(None)
        reset_genai_client()
        settings.upload_dir = prev_upload_dir
        settings.max_user_storage_mb = prev_max_storage
        settings.max_tables_per_user = prev_max_tables
        settings.async_upload_threshold_bytes = prev_async_thresh
        settings.gemini_api_key = prev_key
        with write_eng.begin() as conn:
            for tbl in created_tables:
                conn.execute(text(f'DROP TABLE IF EXISTS "{tbl}" CASCADE;'))
            if registered_ids:
                conn.execute(
                    text("DELETE FROM schema_embeddings WHERE owner_id = ANY(:uids);"),
                    {"uids": registered_ids},
                )
                conn.execute(
                    text("DELETE FROM users WHERE id = ANY(:uids);"),
                    {"uids": registered_ids},
                )
                for uid_cleanup in registered_ids:
                    rname = database.tenant_role_name(uid_cleanup)
                    conn.execute(
                        text(
                            f"""
                            DO $$
                            BEGIN
                                IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{rname}') THEN
                                    DROP OWNED BY {rname};
                                    DROP ROLE {rname};
                                END IF;
                            END
                            $$;
                            """
                        )
                    )
