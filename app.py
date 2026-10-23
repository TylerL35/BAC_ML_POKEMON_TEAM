"""Streamlit GUI — iteration 1, five screens.

    make gui          # or: .venv/bin/streamlit run app.py

Screens (masterplan §12): Sources · Target cards · Job builder · Run monitor · Data browser.
Deliberately omitted: field-mapping UI, schedules, export, team features.

Two rules the GUI obeys:
  * Dry run is on by default for every new job.
  * Nothing deletes data. There is no delete button anywhere in this file.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from ml_scraper import config
from ml_scraper.adapters import REGISTRY, describe, get
from ml_scraper.ops import Budget, Queue
from ml_scraper.store import Store
from ml_scraper.worker import make_job, run_job

st.set_page_config(page_title="Card data acquisition", layout="wide", page_icon="🃏")


# ------------------------------------------------------------------ helpers
@st.cache_resource
def store() -> Store:
    config.ensure_dirs()
    return Store()


@st.cache_data(ttl=10)
def read(entity: str, **filters) -> list[dict]:
    return list(store().read(entity, **filters))


@st.cache_data(ttl=10)
def counts() -> dict[str, int]:
    return {e: store().count(e) for e in ("cards", "listings", "images", "sales", "snapshots", "psa_queue")}


@st.cache_data(ttl=60)
def adapter_status(name: str) -> tuple[bool, str]:
    """Preflight each adapter once a minute. sold-comps' /usage check is free."""
    inst = get(name)(store())
    return inst.preflight()


def frame(rows: list[dict], columns: list[str] | None = None) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if columns:
        cols = [c for c in columns if c in df.columns]
        df = df[cols]
    return df


def presets() -> dict[str, dict]:
    config.PRESETS.mkdir(parents=True, exist_ok=True)
    out = {}
    for p in sorted(config.PRESETS.glob("*.yaml")):
        try:
            out[p.stem] = yaml.safe_load(p.read_text())
        except Exception:  # noqa: BLE001
            continue
    return out


def sidebar() -> str:
    c = counts()
    st.sidebar.title("🃏 Card data")
    st.sidebar.caption(f"store: `{config.DATA_ROOT.name}/` · no database")
    page = st.sidebar.radio(
        "Screen",
        ["Sources", "Target cards", "Job builder", "Run monitor", "Data browser"],
        label_visibility="collapsed",
    )
    st.sidebar.divider()
    for k, v in c.items():
        if v:
            st.sidebar.caption(f"{k}: **{v:,}**")
    st.sidebar.divider()
    if st.sidebar.button("Worker: process queued jobs", width="stretch"):
        processed = 0
        while (job := Queue(store()).claim()) is not None:
            run_job(store(), job)
            processed += 1
        st.sidebar.success(f"processed {processed} job(s)")
        st.cache_data.clear()
    return page


# ------------------------------------------------------------------ screens
def screen_sources() -> None:
    st.header("Sources")
    st.caption("Each adapter declares its own config, auth and limits. Adding a source is one file.")

    rows = [];
    for row in describe():
        name = row["adapter"]
        ok, msg = adapter_status(name)
        inst = get(name)(store())
        budget = inst.budget
        used = budget.used()
        limit = budget.limit.per_period
        rows.append(
            {
                "": "🟢" if ok else "🔴",
                "adapter": name,
                "capabilities": ", ".join(row["capabilities"]),
                "auth": ", ".join(row["auth_keys"]) or "none",
                "quota": f"{used}/{limit}" if limit else f"{used} (unmetered)",
                "resets": str(budget.limit.next_reset().date()) if limit else "—",
                "status": msg,
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.subheader("Quota meters")
    for row in describe():
        name = row["adapter"]
        inst = get(name)(store())
        limit = inst.budget.limit.per_period
        if not limit:
            continue
        used = inst.budget.used()
        col1, col2 = st.columns([3, 1])
        with col1:
            st.progress(min(used / limit, 1.0), text=f"{name}: {used} of {limit} this {inst.budget.limit.period}")
        with col2:
            st.caption(f"resets {inst.budget.limit.next_reset().date()}")

    st.divider()
    st.subheader("Test connection")
    st.caption("Runs preflight only — no data fetched.")
    cols = st.columns(len(REGISTRY))
    for col, name in zip(cols, REGISTRY):
        with col:
            if st.button(f"Test {name}", width="stretch"):
                st.cache_data.clear()
                ok, msg = adapter_status(name)
                (st.success if ok else st.error)(msg)


def screen_targets() -> None:
    st.header("Target cards")
    st.caption("The catalog holds every card; scope is a saved query, so changing it is never a re-scrape.")

    cards = read("cards")
    if not cards:
        st.warning("No catalog yet. Run `make catalog` (or the Job builder with the tcgdex adapter).")
        return

    df = frame(cards, ["card_id", "set_name", "local_id", "name", "rarity_norm", "in_scope"])
    sets = sorted(df["set_name"].dropna().unique())
    rarities = sorted(df["rarity_norm"].dropna().unique())

    c1, c2, c3 = st.columns([2, 2, 1])
    chosen_sets = c1.multiselect("Set", sets, default=sets)
    chosen_r = c2.multiselect("Rarity", rarities, default=[r for r in rarities if "rare" in r])
    c3.metric("in scope now", int(df["in_scope"].sum()))

    sel = df[df["set_name"].isin(chosen_sets) & df["rarity_norm"].isin(chosen_r)]
    st.metric("matches this filter", len(sel))
    st.dataframe(sel, width="stretch", hide_index=True, height=380)

    st.divider()
    st.subheader("Save as preset")
    st.caption("Presets are plain YAML in config/presets/, version-control friendly.")
    name = st.text_input("Preset name", value="sv01-hyper")
    if st.button("Save preset"):
        config.PRESETS.mkdir(parents=True, exist_ok=True)
        payload = {
            "adapter": "soldcomps",
            "config": {"mode": "active", "card_ids": sel["card_id"].tolist()},
        }
        path = config.PRESETS / f"{name}.yaml"
        path.write_text(yaml.safe_dump(payload, sort_keys=False))
        st.success(f"wrote {path} — {len(sel)} cards")

    existing = presets()
    if existing:
        st.subheader("Saved presets")
        st.dataframe(
            pd.DataFrame(
                [{"preset": k, "adapter": v.get("adapter"), "cards": len(v.get("config", {}).get("card_ids") or [])}
                 for k, v in existing.items()]
            ),
            width="stretch",
            hide_index=True,
        )


def render_form(cls) -> dict:
    cfg: dict = {}
    for f in cls.config_schema:
        key = f"{cls.name}.{f.name}"
        if f.type == "bool":
            cfg[f.name] = st.checkbox(f.name, value=bool(f.default), help=f.help, key=key)
        elif f.type == "int":
            cfg[f.name] = st.number_input(f.name, value=int(f.default or 0), step=1, help=f.help, key=key)
        elif f.type == "list":
            raw = st.text_input(f.name, value=", ".join(f.default or []), help=f.help + " (comma separated)", key=key)
            cfg[f.name] = [x.strip() for x in raw.split(",") if x.strip()]
        elif f.choices:
            idx = f.choices.index(f.default) if f.default in f.choices else 0
            cfg[f.name] = st.selectbox(f.name, f.choices, index=idx, help=f.help, key=key)
        else:
            cfg[f.name] = st.text_input(f.name, value=str(f.default or ""), help=f.help, key=key)
    return cfg


def screen_job() -> None:
    st.header("Job builder")
    st.caption("The form is generated from the adapter's declarations — no GUI code per source.")

    saved = presets()
    preset_choice = st.selectbox("Load preset", ["—"] + list(saved))
    names = list(REGISTRY)
    default = next((i for i, n in enumerate(names) if n != "fake"), 0)
    adapter = st.selectbox("Adapter", names, index=default)
    cls = get(adapter)
    default_cfg = {}
    if preset_choice != "—":
        p = saved[preset_choice]
        adapter = p.get("adapter", adapter)
        cls = get(adapter)
        default_cfg = p.get("config") or {}

    with st.form(f"job-{adapter}"):
        cfg = render_form(cls)
        cfg.update({k: v for k, v in default_cfg.items() if k not in cfg or cfg[k] in (None, [], "")})
        dry = st.checkbox("Dry run (no data fetched)", value=True)
        submitted = st.form_submit_button("Run", type="primary")

    job = make_job(adapter, cfg, store=store())
    inst = cls(store(), job)
    ok, msg = inst.preflight()
    est = job.estimated_calls
    remaining = inst.budget.remaining

    c1, c2, c3 = st.columns(3)
    c1.metric("estimated calls", est)
    c2.metric("remaining budget", remaining if remaining is not None else "unmetered")
    c3.metric("preflight", "ok" if ok else "blocked")
    st.caption(msg)

    over = remaining is not None and est > remaining
    if over:
        st.error(f"This job would need {est} calls but only {remaining} remain — blocked.")
    elif not ok:
        st.warning("Preflight failed; the job cannot run.")

    if submitted:
        if over or not ok:
            st.stop()
        if dry:
            st.info(f"Dry run: would issue up to {est} calls. Nothing fetched.")
        else:
            Queue(store()).enqueue(job)
            with st.spinner(f"running {job.job_id}…"):
                stats = run_job(store(), job)
            st.cache_data.clear()
            (st.success if stats.get("ok") else st.error)(f"{job.job_id}: {stats.get('error', 'done')}")
            st.json(stats, expanded=False)


def screen_monitor() -> None:
    st.header("Run monitor")
    if st.button("Refresh"):
        st.cache_data.clear()

    jobs = list(Queue(store()).all().values())
    if not jobs:
        st.info("No jobs yet.")
        return
    df = pd.DataFrame([j.to_record() for j in jobs])
    df = df[["job_id", "state", "adapter", "estimated_calls", "started_at", "finished_at", "error"]]
    st.dataframe(df.iloc[::-1], width="stretch", hide_index=True)

    st.subheader("Runs")
    runs = read("runs")
    st.dataframe(
        frame(runs, ["run_id", "job_id", "adapter", "duration_s", "added", "skipped", "calls", "finished_at"]).iloc[::-1],
        width="stretch",
        hide_index=True,
    )

    st.subheader("Calls by endpoint")
    calls = read("api_calls")
    if calls:
        by = (
            pd.DataFrame(calls)
            .groupby(["adapter", "endpoint"])
            .size()
            .reset_index(name="calls")
            .sort_values("calls", ascending=False)
        )
        st.dataframe(by, width="stretch", hide_index=True)


def screen_data() -> None:
    st.header("Data browser")
    entity = st.selectbox(
        "Entity", ["listings", "sales", "snapshots", "images", "cards", "psa_queue", "comps"]
    )
    rows = read(entity)
    if not rows:
        st.info(f"No {entity} rows yet.")
        return

    df = pd.DataFrame(rows)
    c1, c2, c3 = st.columns(3)
    if "card_id" in df:
        opts = ["—"] + sorted(df["card_id"].dropna().unique().tolist())
        pick = c1.selectbox("card_id", opts)
        if pick != "—":
            df = df[df["card_id"] == pick]
    if "grade_bucket" in df:
        gb = ["—"] + sorted(df["grade_bucket"].dropna().unique().tolist())
        pick = c2.selectbox("grade_bucket", gb)
        if pick != "—":
            df = df[df["grade_bucket"] == pick]
    if "match_confidence" in df:
        mc = ["—"] + sorted(df["match_confidence"].dropna().unique().tolist())
        pick = c3.selectbox("match_confidence", mc)
        if pick != "—":
            df = df[df["match_confidence"] == pick]

    st.caption(f"{len(df):,} rows")
    show = [c for c in df.columns if c not in ("source", "job_id")]
    st.dataframe(df[show].iloc[::-1], width="stretch", hide_index=True, height=460)

    st.download_button("Download filtered CSV", df.to_csv(index=False), file_name=f"{entity}.csv")

    with st.expander("Raw JSON for a row"):
        idx = st.number_input("row index", min_value=0, max_value=max(len(df) - 1, 0), value=0)
        if len(df):
            st.json(json.loads(df.iloc[idx].to_json()))


# ------------------------------------------------------------------ router
def main() -> None:
    page = sidebar()
    {
        "Sources": screen_sources,
        "Target cards": screen_targets,
        "Job builder": screen_job,
        "Run monitor": screen_monitor,
        "Data browser": screen_data,
    }[page]()


main()
