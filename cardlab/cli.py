import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import typer

from cardlab import centering_check as _centering_check
from cardlab import centering_holders as _centering_holders
from cardlab import pipeline
from cardlab.centering import canon_warp
from cardlab.centering_refs import (
    CenteringRefs,
    build_back_reference,
    load_centering_refs,
    nominal_frame,
    save_centering_refs,
)
from cardlab.embed import _join_registration
from cardlab.collect import (
    LEDGER_NAME,
    SMOKE_DIR,
    CallLedger,
    DailyCapReached,
    EbayClient,
    collect_galleries,
    collect_scope,
    read_ebay_raw,
)
from cardlab.collect import smoke as smoke_run
from cardlab.config import Settings, get_settings
from cardlab.centering_audit import run_centering_audit
from cardlab.dataset import physical_groups
from cardlab.dataset import run as dataset_run
from cardlab.fetch import candidate_urls, fetch_pristine, fetch_urls
from cardlab.grader import GRADES, GraderBundle
from cardlab.ingest import run as ingest_run
from cardlab.pristine import load_pristine
from cardlab.qc import write_qc
from cardlab.recenter import run as recenter_run
from cardlab.register import from_row
from cardlab.regcheck import registration_check, write_registration_audit
from cardlab.score_listing import parse_listing_ref, score_listing, score_photos
from cardlab.scorer import ScorerBundle, train as train_scorer
from cardlab.service.runtime import export_runtime as _export_runtime
from cardlab.slabbench import run_slab_bench
from cardlab.sources import read_cards

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """cardlab: condition corpus factory."""


@app.command()
def env_check() -> None:
    """Report which .env files exist and whether the eBay key names are set (never the values)."""
    settings = get_settings()
    for entry in settings.model_config.get("env_file", ()):
        path = Path(entry)
        typer.echo(f"{path} exists: {path.exists()}")
    typer.echo(f"EBAY_CLIENT_ID set: {settings.ebay_client_id != ''}")
    typer.echo(f"EBAY_CLIENT_SECRET set: {settings.ebay_client_secret != ''}")


def _require_ebay(settings: Settings) -> None:
    """Stop before any request when a key name is unset; never prints a value."""
    missing = [
        name
        for name, value in (
            ("EBAY_CLIENT_ID", settings.ebay_client_id),
            ("EBAY_CLIENT_SECRET", settings.ebay_client_secret),
        )
        if not value
    ]
    if missing:
        typer.echo(f"{' and '.join(missing)} not set (see `cardlab env-check`).")
        raise typer.Exit(1)


def _ebay_client(settings: Settings) -> tuple[EbayClient, CallLedger]:
    ledger = CallLedger(settings.raw_ebay_dir / LEDGER_NAME, settings.ebay_daily_call_cap)
    client = EbayClient(settings.ebay_client_id, settings.ebay_client_secret, ledger)
    return client, ledger


def _scope(settings: Settings) -> pd.DataFrame:
    from cardlab.tcgdex import read_scope_cards

    cards = read_scope_cards(settings)
    if cards.empty:
        typer.echo(f"no in-scope cards in {settings.silver_dir} or {settings.cards_extra_path}")
        raise typer.Exit(1)
    return cards


def _fetch_scope(settings: Settings) -> pd.DataFrame:
    """Scope cards for `fetch`, tolerating an empty frame: pristine is not required."""
    from cardlab.tcgdex import read_scope_cards

    return read_scope_cards(settings)


def _file_count(directory: Path, suffix: str = "") -> int:
    """Files under `directory`, recursively, optionally narrowed to one suffix."""
    if not directory.exists():
        return 0
    return sum(1 for path in directory.rglob(f"*{suffix}") if path.is_file())


def _print_statuses(label: str, statuses, new_files: int) -> None:
    typer.echo(f"{label}: {len(statuses)} rows, {new_files} new files")
    for status, count in sorted(statuses.value_counts().items()):
        typer.echo(f"  {status}: {count}")


@app.command()
def fetch(
    limit_per_card: int | None = typer.Option(
        None, "--limit-per-card", help="Fetch at most N distinct Browse listings per card."
    ),
    graded_first: bool = typer.Option(
        True,
        "--graded-first/--no-graded-first",
        help="Fetch every PSA-graded listing in the graded grades regardless of --limit-per-card.",
    ),
) -> None:
    """Stage 0: download every candidate image and the pristine card assets."""
    settings: Settings = get_settings()
    photos_before = _file_count(settings.photos_dir)
    pristine_before = _file_count(settings.pristine_dir, ".webp")

    urls = candidate_urls(settings, limit_per_card, graded_first)
    log = fetch_urls(urls, settings)
    _print_statuses("photos", log["status"], _file_count(settings.photos_dir) - photos_before)

    cards = _fetch_scope(settings)
    pristine = fetch_pristine(cards, settings)
    _print_statuses("pristine", pristine["status"], _file_count(settings.pristine_dir, ".webp") - pristine_before)


@app.command()
def smoke() -> None:
    """Stage 0: three Browse calls confirming the live API shape; responses kept for review."""
    settings: Settings = get_settings()
    _require_ebay(settings)
    card = _scope(settings).iloc[0].to_dict()
    client, ledger = _ebay_client(settings)
    out_dir = settings.raw_ebay_dir / SMOKE_DIR
    answers = smoke_run(client, card, out_dir)
    for key, value in answers.items():
        typer.echo(f"{key}: {value}")
    typer.echo(f"raw responses: {out_dir}")
    typer.echo(f"eBay calls used today: {ledger.used_today()} of {settings.ebay_daily_call_cap}")


@app.command()
def collect(
    pages: int | None = typer.Option(
        None, "--pages", help="Pages per card; defaults to the collect_max_pages setting."
    ),
    graded: bool = typer.Option(
        False, "--graded", help="Sweep only PSA-graded listings (the graded_search_filter)."
    ),
    refresh: bool = typer.Option(
        False, "--refresh", help="Request pages sweeps.jsonl already records, adding new listings."
    ),
    grade: float | None = typer.Option(
        None, "--grade", help="Narrow the graded sweep to one PSA grade (e.g. 8)."
    ),
    sets: str | None = typer.Option(
        None, "--sets", help="Comma-separated set ids overriding collect_sets for this run."
    ),
) -> None:
    """Stage 0: search eBay Browse for every in-scope card and append rows for ingest."""
    settings: Settings = get_settings()
    if sets:
        chosen = tuple(part.strip() for part in sets.split(",") if part.strip())
        settings.collect_sets = chosen
    _require_ebay(settings)
    cards = _scope(settings)
    client, ledger = _ebay_client(settings)
    try:
        written = collect_scope(
            client, cards, settings, pages=pages, graded=graded, refresh=refresh, grade=grade
        )
        typer.echo(f"browse rows written: {written}")
    except DailyCapReached as error:
        typer.echo(f"stopped early: {error}")
        typer.echo(f"browse rows in the raw log: {len(read_ebay_raw(settings.raw_ebay_dir))}")
    budget = settings.collect_max_pages if pages is None else pages
    if grade is not None:
        sweep = f"graded{int(grade)}"
    else:
        sweep = "graded" if graded else "general"
    typer.echo(f"cards searched: {len(cards)} x {budget} pages ({sweep} sweep{', refreshed' if refresh else ''})")
    typer.echo(f"eBay calls used today: {ledger.used_today()} of {settings.ebay_daily_call_cap}")


@app.command()
def galleries(
    max_calls: int | None = typer.Option(
        None,
        "--max-calls",
        help=(
            "Stop after N listings (a listing may retry, so item calls can exceed N); "
            "the daily call cap bounds the total spend either way."
        ),
    ),
) -> None:
    """Stage 0: fetch the full photo gallery of every graded Browse listing (backs included)."""
    settings: Settings = get_settings()
    _require_ebay(settings)
    client, ledger = _ebay_client(settings)
    summary: dict = {}
    calls = collect_galleries(client, settings, max_calls=max_calls, summary=summary)
    if summary.get("rate_limited"):
        typer.echo("stopped early: eBay rate limit reached, resume after 00:00 UTC")
        typer.echo(
            f"listings completed before stopping: {summary.get('completed', 0)}"
        )
    typer.echo(f"gallery listings attempted: {calls}")
    typer.echo(f"gallery request attempts (retries included): {summary.get('attempts', 0)}")
    typer.echo(f"listings skipped (4xx): {summary.get('skipped', 0)}")
    typer.echo(f"eBay calls used today: {ledger.used_today()} of {settings.ebay_daily_call_cap}")


@app.command()
def cards_sync(
    sets: list[str] = typer.Option(
        None, "--set", help="set id to sync (repeatable); defaults to collect_sets"
    ),
) -> None:
    """Step 2: fetch card lists and pristine URLs for the collected sets from tcgdex."""
    from cardlab.sets import SETS
    from cardlab.tcgdex import sync_cards

    settings: Settings = get_settings()
    wanted = list(sets) if sets else list(settings.collect_sets)
    unknown = [set_id for set_id in wanted if set_id not in SETS]
    if unknown:
        typer.echo(f"unknown set id(s): {', '.join(unknown)}; known: {', '.join(SETS)}")
        raise typer.Exit(2)
    path = sync_cards(settings, wanted)
    frame = pd.read_json(path, lines=True) if path.exists() else pd.DataFrame()
    typer.echo(f"cards extra: {len(frame)} rows -> {path}")
    for set_id, group in frame.groupby("set_id", sort=False):
        typer.echo(f"  {set_id}: {len(group)} cards")


@app.command()
def ingest() -> None:
    """Stage 1: join the candidates to the fetch log and write corpus.parquet."""
    settings: Settings = get_settings()
    path = ingest_run(settings)
    corpus = pd.read_parquet(path)
    typer.echo(f"corpus: {len(corpus)} rows -> {path}")
    typer.echo(f"  ingest_ok: {int(corpus['ingest_ok'].sum())}")
    for reason, count in sorted(corpus["ingest_reason"].dropna().value_counts().items()):
        typer.echo(f"  ingest_reason {reason}: {count}")
    typer.echo(f"  duplicate_of set: {int(corpus['duplicate_of'].notna().sum())}")


@app.command()
def process(
    rules: str | None = typer.Option(
        None, "--rules", help="registration rules: v1 or v2 (default from Settings)"
    ),
    segment: bool | None = typer.Option(
        None, "--segment/--no-segment", help="run the segmentation fallback (default from Settings)"
    ),
    corner_net: str | None = typer.Option(
        None, "--corner-net", help="corner network mode: off, fallback or first"
    ),
    corner_checkpoint: Path | None = typer.Option(
        None, "--corner-checkpoint", help="corner-train bundle directory"
    ),
) -> None:
    """Stages 2-5: register, measure, tile, grade and score every fetched photo."""
    settings: Settings = get_settings()
    if rules is not None:
        if rules not in ("v1", "v2"):
            typer.echo(f"--rules must be v1 or v2, got {rules!r}")
            raise typer.Exit(2)
        settings.registration_rules = rules
    if segment is not None:
        settings.segment_fallback = segment
    if corner_net is not None:
        if corner_net not in ("off", "fallback", "first"):
            typer.echo(f"--corner-net must be off, fallback or first, got {corner_net!r}")
            raise typer.Exit(2)
        settings.corner_net = corner_net
    if corner_checkpoint is not None:
        settings.corner_checkpoint = str(corner_checkpoint)
    segmenter = None
    if settings.segment_fallback:
        from cardlab.segment import Sam2Segmenter

        segmenter = Sam2Segmenter(settings.sam_checkpoint)
    corner_finder = None
    if settings.corner_net != "off" and settings.corner_checkpoint:
        from cardlab.cornerfind import NetCornerFinder

        corner_finder = NetCornerFinder(Path(settings.corner_checkpoint))
    out = pipeline.run(settings, segmenter=segmenter, corner_finder=corner_finder)
    measured = pd.read_parquet(out["measured"])

    fetched = measured["ingest_ok"].fillna(False).astype(bool)
    duplicate = (
        pd.isna(measured["duplicate_of"])
        if "duplicate_of" in measured.columns
        else pd.Series([True] * len(measured), index=measured.index)
    )
    single = fetched & duplicate
    n_single = int(single.sum())

    def share(mask) -> float:
        return float(mask.sum()) / n_single if n_single else 0.0

    registered_share = share(single & (measured["register_quality"] >= settings.register_quality_min))
    centering_share = share(single & measured["centering_measurable"].fillna(False).astype(bool))
    gradable_share = share(single & measured["gradable"].fillna(False).astype(bool))

    typer.echo(f"fetched single photos: {n_single}")
    typer.echo(f"registered (register_quality >= {settings.register_quality_min}): {registered_share:.1%}")
    typer.echo(f"measurable centering: {centering_share:.1%}")
    typer.echo(f"gradable: {gradable_share:.1%}")
    typer.echo("holder counts:")
    for holder, count in measured.loc[single, "holder"].value_counts(dropna=False).items():
        typer.echo(f"  {holder}: {count}")
    typer.echo("register_reason counts:")
    for reason, count in measured.loc[single, "register_reason"].value_counts(dropna=False).items():
        typer.echo(f"  {'(ok)' if pd.isna(reason) else reason}: {count}")


@app.command()
def embed(
    model: str = typer.Option(
        "dinov3", "--model", help="encoder: dinov3 or siglip"
    ),
    model_path: Path | None = typer.Option(
        None, "--model-path", help="a saved DINOv3 backbone directory (e.g. a ssl-train bundle)"
    ),
    limit: int | None = typer.Option(
        None, "--limit", help="Embed at most N photos (a smoke run)."
    ),
) -> None:
    """Stage 9: embed each gradable region with a frozen encoder into embeddings/."""
    settings: Settings = get_settings()
    from cardlab.embed import DinoV3Encoder, ModelAccessError, SiglipEncoder
    from cardlab.embed import run as embed_run

    if model_path is not None:
        if model != "dinov3":
            typer.echo("--model and --model-path are mutually exclusive")
            raise typer.Exit(2)
        encoder = DinoV3Encoder(str(model_path))
    elif model == "dinov3":
        encoder = DinoV3Encoder(settings.embed_model)
    elif model == "siglip":
        encoder = SiglipEncoder(settings.embed_compare_model)
    else:
        typer.echo(f"--model must be dinov3 or siglip, got {model!r}")
        raise typer.Exit(2)
    try:
        path, n_photos, n_vectors = embed_run(settings, encoder, limit=limit)
    except ModelAccessError as error:
        typer.echo(str(error))
        raise typer.Exit(2)
    if not path.exists():
        typer.echo(
            f"cardlab embed: {n_photos} photos selected, 0 vectors written — "
            "nothing gradable to embed (no gradable tiles in scope, no joined "
            "registration rows, or every tile already cached)."
        )
        raise typer.Exit(0)
    index = pd.read_parquet(path)
    typer.echo(f"cardlab embed: {n_photos} photos, {n_vectors} vectors cached")
    typer.echo(f"model: {encoder.model_name} on {encoder.device or 'auto'}")
    typer.echo(f"region vectors: {len(index)} -> {path}")


def _pseudo_rows(settings: Settings) -> pd.DataFrame:
    """Pseudo-labelled real rows with the registration geometry joined in.

    ``measured.parquet`` carries the quality columns but not the quad; the geometry lives
    in ``registered.parquet`` and is joined here on ``photo_id``.
    """
    from cardlab.cornerdata import pseudo_label_rows

    columns = ["photo_id", "local_path", "quad", "holder"]
    if not settings.measured_path.exists():
        return pd.DataFrame(columns=columns)
    measured = pd.read_parquet(settings.measured_path)
    if settings.registered_path.exists() and "quad_xy" not in measured.columns:
        registered = pd.read_parquet(settings.registered_path)
        if "quad_xy" in registered.columns and "photo_id" in registered.columns:
            measured = measured.merge(
                registered[["photo_id", "quad_xy"]].drop_duplicates("photo_id"),
                on="photo_id",
                how="left",
            )
            measured["quad"] = measured["quad_xy"]
    bench_ids: set[str] = set()
    sample_path = settings.corner_dir / "bench_sample.parquet"
    if sample_path.exists():
        bench_ids = set(pd.read_parquet(sample_path)["photo_id"].astype(str))
    return pseudo_label_rows(measured, bench_ids, settings.corner_pseudo_quality_min)


@app.command()
def corner_label(seed: int = typer.Option(0, "--seed", help="sampling seed")) -> None:
    """Step 1: sample the real-photo corner benchmark and write the click page."""
    from cardlab.cornerbench import sample_benchmark, write_label_page

    settings: Settings = get_settings()
    if not settings.measured_path.exists():
        typer.echo(f"no measured.parquet at {settings.measured_path}; run `cardlab process` first")
        raise typer.Exit(1)
    measured = pd.read_parquet(settings.measured_path)
    sample = sample_benchmark(measured, seed=seed)
    sample_path = settings.guard_write(settings.corner_dir / "bench_sample.parquet")
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(sample_path, index=False)
    page = write_label_page(sample, settings.guard_write(settings.corner_dir / "label.html"))
    typer.echo(f"benchmark sample: {len(sample)} photos -> {sample_path}")
    for holder, count in sample["holder"].value_counts().sort_index().items():
        typer.echo(f"  {holder}: {count}")
    typer.echo(f"label page: {page}")


@app.command()
def corner_import(
    file: Path = typer.Argument(..., help="labels.json exported by the click page"),
) -> None:
    """Step 1: import the click page's labels as the benchmark truth."""
    from cardlab.cornerbench import import_labels

    settings: Settings = get_settings()
    sample_path = settings.corner_dir / "bench_sample.parquet"
    if not sample_path.exists():
        typer.echo(f"no benchmark sample at {sample_path}; run `cardlab corner-label` first")
        raise typer.Exit(1)
    try:
        bench = import_labels(file, pd.read_parquet(sample_path))
    except ValueError as error:
        typer.echo(f"corner-import: {error}")
        raise typer.Exit(2)
    out = settings.guard_write(settings.corner_bench_path)
    bench.to_parquet(out, index=False)
    typer.echo(f"benchmark: {len(bench)} labelled photos -> {out}")
    for holder, count in bench["holder"].value_counts().sort_index().items():
        typer.echo(f"  {holder}: {count}")


@app.command()
def corner_synth(
    n: int = typer.Option(50000, "--n", help="number of synthetic scenes"),
    seed: int = typer.Option(0, "--seed", help="shard seed"),
    shard_size: int = typer.Option(500, "--shard-size", help="scenes per shard"),
) -> None:
    """Step 1: render synthetic corner scenes from real art and write shards."""
    from cardlab.cornerdata import backgrounds_from_pseudo, make_pool, write_shards

    settings: Settings = get_settings()
    pool = make_pool(settings)
    pseudo = _pseudo_rows(settings)
    rng = np.random.default_rng(seed)
    backgrounds = backgrounds_from_pseudo(pseudo, settings, rng)
    paths = write_shards(
        settings.guard_write(settings.corner_dir / "synth"),
        n, seed, pool, backgrounds, shard_size=shard_size,
    )
    typer.echo(f"synthetic scenes: {n} in {len(paths)} shards -> {settings.corner_dir / 'synth'}")
    typer.echo(f"pseudo-labelled photos: {len(pseudo)}, background crops: {len(backgrounds)}")


@app.command()
def corner_train(
    epochs: int = typer.Option(30, "--epochs", help="training epochs"),
    batch_size: int = typer.Option(32, "--batch-size", help="batch size"),
    input_px: int | None = typer.Option(None, "--input-px", help="letterbox size (default from Settings)"),
    lr: float = typer.Option(3e-4, "--lr", help="AdamW learning rate"),
    pseudo_weight: float = typer.Option(0.5, "--pseudo-weight", help="loss weight for pseudo rows"),
    tiny: bool = typer.Option(False, "--tiny", help="use TinyBackbone (smoke run, no downloads)"),
    seed: int = typer.Option(0, "--seed", help="training seed"),
    backbone_lr_mult: float = typer.Option(
        0.1, "--backbone-lr-mult", help="backbone learning rate, as a multiple of --lr"
    ),
    warmup_epochs: int = typer.Option(
        1, "--warmup-epochs", help="epochs the backbone stays frozen before fine-tuning"
    ),
    freeze_backbone: bool = typer.Option(
        False, "--freeze-backbone", help="keep the backbone frozen for the whole run (ablation)"
    ),
) -> None:
    """Step 1: train the corner network from the synthetic shards and pseudo rows."""
    from datetime import datetime, timezone

    from cardlab.cornernet import TinyBackbone, hf_backbone
    from cardlab.cornertrain import train_corner

    settings: Settings = get_settings()
    shards = sorted((settings.corner_dir / "synth").glob("*.npz"))
    if not shards:
        typer.echo(f"no corner shards under {settings.corner_dir / 'synth'}; run `cardlab corner-synth` first")
        raise typer.Exit(1)
    pseudo = _pseudo_rows(settings)
    if tiny:
        factory = TinyBackbone
        backbone_name = "tiny"
    else:
        factory = lambda: hf_backbone(settings.embed_model, trainable=not freeze_backbone)  # noqa: E731
        backbone_name = settings.embed_model
    name = "cornernet-" + datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if freeze_backbone:
        name += "-frozen"
    out = settings.guard_write(settings.models_dir / name)
    train_corner(
        shards,
        pseudo,
        out,
        input_px=input_px or settings.corner_input_px,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        pseudo_weight=pseudo_weight,
        backbone_factory=factory,
        seed=seed,
        backbone_name=backbone_name,
        backbone_lr_mult=backbone_lr_mult,
        warmup_epochs=warmup_epochs,
        freeze_backbone=freeze_backbone,
    )
    typer.echo(f"corner network: {out}")
    typer.echo(f"shards: {len(shards)}, pseudo rows: {len(pseudo)}, epochs: {epochs}")
    if freeze_backbone:
        typer.echo("backbone: frozen for the whole run (ablation)")
    else:
        typer.echo(f"backbone: fine-tuned at lr x {backbone_lr_mult}, warmup {warmup_epochs} epoch(s)")


@app.command()
def corner_bench(
    mode: str = typer.Option("rules", "--mode", help="rules, fallback or first"),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", help="corner-train bundle directory"),
) -> None:
    """Step 1: score the corner benchmark in rules, fallback or first mode."""
    from cardlab.cornerbench import format_report, run_bench

    settings: Settings = get_settings()
    if not settings.corner_bench_path.exists():
        typer.echo(f"no benchmark at {settings.corner_bench_path}; run `cardlab corner-import` first")
        raise typer.Exit(1)
    if mode not in ("rules", "fallback", "first"):
        typer.echo(f"--mode must be rules, fallback or first, got {mode!r}")
        raise typer.Exit(2)
    finder = None
    if mode != "rules":
        if checkpoint is None and settings.corner_checkpoint:
            checkpoint = Path(settings.corner_checkpoint)
        if checkpoint is None:
            typer.echo("--checkpoint is required for fallback/first")
            raise typer.Exit(2)
        from cardlab.cornerfind import NetCornerFinder

        finder = NetCornerFinder(Path(checkpoint))
    result = run_bench(settings, finder, mode)
    typer.echo(format_report(result))
    typer.echo(f"rescued rules failures: {result['rescued']}")
    for holder, parity in sorted(result["parity"].items()):
        typer.echo(
            f"identity parity {holder}: rules={parity['rules']} net={parity['net']} "
            f"delta={parity['delta']}"
        )


@app.command()
def ssl_train(
    steps: int = typer.Option(20000, "--steps", help="self-distillation steps"),
    batch_size: int = typer.Option(32, "--batch-size", help="crops per step"),
    lr: float = typer.Option(5e-5, "--lr", help="AdamW learning rate"),
    tiny: bool = typer.Option(
        False, "--tiny", help="unsupported: TinyBackbone cannot be saved for ssl-gate"
    ),
    seed: int = typer.Option(0, "--seed", help="training seed"),
) -> None:
    """Step 2: self-supervised DINO adaptation on non-sv01 region crops."""
    from datetime import datetime, timezone

    from cardlab.cornernet import hf_backbone
    from cardlab.ssl import ssl_crop_table, ssl_train as _ssl_train

    settings: Settings = get_settings()
    if tiny:
        typer.echo(
            "--tiny cannot produce a loadable SSL bundle: TinyBackbone has no "
            "save_pretrained, and ssl-gate must be able to load the result"
        )
        raise typer.Exit(2)
    manifest_path = settings.dataset_dir / "manifest.parquet"
    if not manifest_path.exists():
        typer.echo(f"no manifest at {manifest_path}; run `cardlab dataset` first")
        raise typer.Exit(1)
    crops = ssl_crop_table(pd.read_parquet(manifest_path), settings.test_set_id)
    if crops.empty:
        typer.echo("no non-sv01 gradable crops; collection must accumulate first")
        raise typer.Exit(1)

    def factory():
        return hf_backbone(settings.embed_model, trainable=True)

    name = "ssl-dinov3-"
    out = settings.guard_write(
        settings.models_dir / (name + datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    )
    _ssl_train(
        crops, out, steps=steps, batch_size=batch_size, lr=lr,
        backbone_factory=factory, settings=settings, seed=seed,
    )
    typer.echo(f"ssl model: {out}")
    typer.echo(f"non-sv01 crops: {len(crops)}")


@app.command()
def ssl_gate(
    model_path: Path = typer.Option(..., "--model-path", help="adapted DINOv3 directory"),
) -> None:
    """Step 2: ADOPT the adapted backbone only if the probes improve and it has not collapsed."""
    from cardlab.embed import DinoV3Encoder, _load_index, _load_vectors, _model_dir
    from cardlab.embed import run as embed_run
    from cardlab.probe import training_table
    from cardlab.ssl import heldout_probe_metrics

    settings: Settings = get_settings()
    metrics_path = Path(model_path) / "ssl_metrics.json"
    logged: object = []
    if metrics_path.exists():
        try:
            logged = json.loads(metrics_path.read_text())
        except (OSError, ValueError):  # a run killed mid-write leaves truncated JSON
            typer.echo(f"ssl metrics unreadable: {metrics_path}")
    entries = [e for e in logged if isinstance(e, dict)] if isinstance(logged, list) else []
    teacher_std = entries[-1].get("teacher_std") if entries else None
    typer.echo(f"teacher_std: {teacher_std}")
    # Fail closed: ADOPT needs a present, finite teacher_std strictly above the floor.
    # A NaN teacher_std (a diverged run) compares False on <=, so test it positively.
    healthy = (
        isinstance(teacher_std, (int, float))
        and not isinstance(teacher_std, bool)
        and math.isfinite(teacher_std)
        and teacher_std > 1e-4
    )
    manifest = pd.read_parquet(settings.dataset_dir / "manifest.parquet")
    results = {}
    for label, encoder in (
        ("frozen", DinoV3Encoder(settings.embed_model)),
        ("adapted", DinoV3Encoder(str(model_path))),
    ):
        embed_run(settings, encoder)
        directory = _model_dir(settings, encoder.model_name)
        index = _load_index(directory / "index.parquet")
        vectors = _load_vectors(directory / "vectors.npy")
        table = training_table(index, manifest)
        results[label] = heldout_probe_metrics(table, vectors, settings)
        typer.echo(
            f"{label}: balanced={results[label]['balanced']} "
            f"log_loss={results[label]['log_loss']} n={results[label]['n']}"
        )
    frozen, adapted = results["frozen"], results["adapted"]
    collapsed = not healthy
    adopt = (
        not collapsed
        and adapted["balanced"] is not None
        and frozen["balanced"] is not None
        and adapted["log_loss"] is not None
        and frozen["log_loss"] is not None
        and adapted["balanced"] > frozen["balanced"]
        and adapted["log_loss"] < frozen["log_loss"]
    )
    if collapsed:
        typer.echo("COLLAPSED")
    else:
        typer.echo("ADOPT" if adopt else "DO NOT ADOPT")


@app.command()
def dataset(
    drop_cross_set_duplicates: bool = typer.Option(
        False,
        "--drop-cross-set-duplicates",
        help="drop the train-only photos of a physical group that also holds a test photo",
    ),
    drop_fold_leak_rows: bool = typer.Option(
        False,
        "--drop-fold-leak-rows",
        help="drop the rows of a group or phash cluster whose near-duplicates sit in another fold",
    ),
) -> None:
    """Stage 6: physical groups, by_card split, labels and the training manifest."""
    settings: Settings = get_settings()
    out = dataset_run(
        settings,
        drop_cross_set_duplicates=drop_cross_set_duplicates,
        drop_fold_leak_rows=drop_fold_leak_rows,
    )
    manifest = pd.read_parquet(out["manifest"])
    labels = pd.read_parquet(out["labels"])
    by_card = json.loads(out["splits"].read_text())["by_card"]
    measured = pd.read_parquet(settings.measured_path)
    groups = physical_groups(measured, settings.phash_max_hamming)

    typer.echo(
        f"manifest: {len(manifest)} rows, {manifest['photo_id'].nunique()} photos"
        f" -> {out['manifest']}"
    )
    typer.echo(f"labels: {len(labels)} rows -> {out['labels']}")
    typer.echo(
        f"groups: {groups.nunique()} physical, {manifest['group'].nunique()} in the manifest"
    )

    sizes = pd.Series(list(by_card.values())).value_counts().sort_index()
    typer.echo(
        "by_card folds: " + ", ".join(f"{fold}: {count}" for fold, count in sizes.items())
    )
    typer.echo("labels by label_type:")
    for label_type, count in labels["label_type"].value_counts().items():
        typer.echo(f"  {label_type}: {count}")
    typer.echo("labels by label_source_rank:")
    for rank, count in labels["label_source_rank"].value_counts().sort_index().items():
        typer.echo(f"  {rank}: {count}")

    gradable = manifest.loc[manifest["gradable"].fillna(False).astype(bool)]
    per_card = gradable.groupby("card_id")["photo_id"].nunique()
    typer.echo(f"cards with >= 30 gradable photos: {int((per_card >= 30).sum())}")
    typer.echo("leak check: PASS")


@app.command()
def gn_cache(
    workers: int = typer.Option(4, "--workers", help="threads that read photos"),
) -> None:
    """GraderNet: cache every bag's photo/reference token images under cardlab/gn_cache."""
    from cardlab.gn_data import build_bags, unlabelled_raw_bags
    from cardlab.gn_tiles import build_cache
    from cardlab.regions import SharpnessRefs, build_sharpness_refs

    settings: Settings = get_settings()
    manifest_path = settings.dataset_dir / "manifest.parquet"
    if not manifest_path.exists():
        typer.echo(f"no manifest at {manifest_path}; run `cardlab dataset` first")
        raise typer.Exit(1)
    manifest = pd.read_parquet(manifest_path)
    refs = (
        SharpnessRefs.from_json(settings.sharpness_refs_path.read_text())
        if settings.sharpness_refs_path.exists()
        else build_sharpness_refs(manifest, "manifest")
    )
    bags, bag_counts = build_bags(manifest, refs)
    pool = unlabelled_raw_bags(manifest, refs, settings.test_set_id)
    root = settings.guard_write(settings.cardlab_dir / "gn_cache")
    counts = build_cache([*bags, *pool], settings, root, workers=workers)

    typer.echo(f"bags: {bag_counts['bags']} labelled, {len(pool)} unlabelled")
    for name in ("photos", "tokens", "missing_photo", "uncuttable", "no_reference"):
        typer.echo(f"{name}: {counts[name]}")
    typer.echo(f"cache: {root}")


@app.command()
def train_grader_net(
    variant: str = typer.Option("A", "--variant", help="ablation variant A-F"),
    seeds: str = typer.Option("0,1,2", "--seeds", help="comma-separated training seeds"),
    folds: str = typer.Option(
        "0,1,2,3,4", "--folds", help="comma-separated outer folds to run (a subset with --shard)"
    ),
    shard: bool = typer.Option(
        False, "--shard", help="write a partial run dir for `grader-net-merge` (no oof/refit)"
    ),
    refit_only: bool = typer.Option(
        False,
        "--refit-only",
        help="train the shipped refit only: no CV, no folds, no inner validation or early stopping",
    ),
    epochs: int | None = typer.Option(
        None, "--epochs", help="--refit-only: train on every graded bag for exactly this many epochs"
    ),
    seed: int = typer.Option(0, "--seed", help="--refit-only: the refit's training seed"),
    beta_from: Path | None = typer.Option(
        None,
        "--beta-from",
        help="--refit-only: a CV run dir (with cv/history.json) or a history.json to take β from",
    ),
    amp: bool = typer.Option(
        False, "--amp", help="mixed precision training (CUDA only; CPU stays unchanged)"
    ),
    load_workers: int = typer.Option(
        0,
        "--load-workers",
        help="DataLoader workers that read and decode each step's cached token images "
        "(0 = in-process, today's behaviour)",
    ),
    checkpoint_every_epoch: bool = typer.Option(
        False,
        "--checkpoint-every-epoch",
        help="write folds/f{fold}_s{seed}.epoch.pt after every epoch, so a stopped fold "
        "can resume (overwritten each epoch)",
    ),
    resume_from: Path | None = typer.Option(
        None,
        "--resume-from",
        help="run dir or checkpoint file to continue: a run dir resolves "
        "folds/f{fold}_s{seed}.pt per fold/seed, preferring a .epoch.pt",
    ),
    resume_epoch: int = typer.Option(
        4,
        "--resume-epoch",
        help="epochs the checkpoint's run already completed; only with --resume-from, and "
        "only when the file carries no metadata",
    ),
    tiny: bool = typer.Option(False, "--tiny", help="use TinyBackbone (smoke run, no downloads)"),
    max_epochs: int = typer.Option(40, "--max-epochs", help="epoch cap per fold and seed"),
    ssl_model: Path | None = typer.Option(
        None, "--ssl-model", help="self-supervised encoder directory (default: settings.embed_model)"
    ),
) -> None:
    """GraderNet: run the sv01 folds with inner validation, then refit on everything.

    ``--refit-only`` is the other path: it skips the CV entirely and calls ``refit_final``
    directly -- every graded bag (``train_only`` included) for exactly ``--epochs``, with
    no inner fold and no early stopping -- into a run dir of its own. β comes from a CV run
    (``--beta-from``) or from next to the refit's dir; a refit has no held-out fold, so it
    never tunes β on its own data.
    """
    from datetime import datetime, timezone

    from cardlab.cornernet import TinyBackbone, hf_backbone
    from cardlab.gn_data import build_bags, unlabelled_raw_bags
    from cardlab.gn_model import VARIANTS
    from cardlab.gn_tiles import TokenCache
    from cardlab.gn_train import _betas_from_history, refit_final, run_cv
    from cardlab.regions import SharpnessRefs, build_sharpness_refs

    settings: Settings = get_settings()
    seed_values = tuple(int(value) for value in seeds.split(",") if value.strip())
    if not seed_values:
        raise typer.BadParameter("--seeds needs at least one integer")
    fold_values = tuple(int(value) for value in folds.split(",") if value.strip())
    if not fold_values or any(fold not in range(5) for fold in fold_values):
        raise typer.BadParameter("--folds needs integers in 0-4")
    if int(load_workers) < 0:
        raise typer.BadParameter("--load-workers must be >= 0")
    if refit_only:
        if shard:
            raise typer.BadParameter("--refit-only and --shard cannot be combined")
        if epochs is None:
            raise typer.BadParameter("--refit-only needs --epochs N (an integer > 0)")
        if int(epochs) < 1:
            raise typer.BadParameter(f"--refit-only needs --epochs > 0, got {epochs}")
        if fold_values != (0, 1, 2, 3, 4):
            raise typer.BadParameter("--refit-only runs no CV folds; drop --folds")
    if not shard and fold_values != (0, 1, 2, 3, 4):
        raise typer.BadParameter("--folds other than 0,1,2,3,4 needs --shard")

    manifest_path = settings.dataset_dir / "manifest.parquet"
    if not manifest_path.exists():
        typer.echo(f"no manifest at {manifest_path}; run `cardlab dataset` first")
        raise typer.Exit(1)
    if variant not in VARIANTS:
        raise typer.BadParameter(f"unknown variant {variant!r}; pick one of {sorted(VARIANTS)}")
    cache_root = settings.cardlab_dir / "gn_cache"
    if not cache_root.exists():
        typer.echo(f"no token cache at {cache_root}; run `cardlab gn-cache` first")
        raise typer.Exit(1)

    if int(resume_epoch) < 0:
        raise typer.BadParameter("--resume-epoch must be >= 0")
    if resume_from is not None and not Path(resume_from).exists():
        raise typer.BadParameter(f"--resume-from {resume_from} does not exist")
    manifest = pd.read_parquet(manifest_path)
    refs = (
        SharpnessRefs.from_json(settings.sharpness_refs_path.read_text())
        if settings.sharpness_refs_path.exists()
        else build_sharpness_refs(manifest, "manifest")
    )
    bags, _ = build_bags(manifest, refs)
    pool = unlabelled_raw_bags(manifest, refs, settings.test_set_id)
    if tiny:
        factory = TinyBackbone
        backbone_name = "tiny"
    else:
        model_name = str(ssl_model) if ssl_model is not None else settings.embed_model
        factory = lambda: hf_backbone(model_name, trainable=True)  # noqa: E731
        backbone_name = model_name

    cfg = VARIANTS[variant]
    name = f"grader-net-{variant}-{datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
    if refit_only:
        name += f"-refit-only-e{int(epochs)}-s{int(seed)}"
    elif shard:
        fold_tag = ",".join(str(fold) for fold in fold_values)
        seed_tag = ",".join(str(seed_value) for seed_value in seed_values)
        name += f"-shard-f{fold_tag}-s{seed_tag}"
    out = settings.guard_write(settings.models_dir / name)
    if resume_from is not None:
        # A resumed run always gets a directory that does not exist yet and is never the
        # source's, so restarting a resume cannot overwrite the run it resumed from:
        # `-resume`, `-resume2`, `-resume3`, ... (guard_write checks every candidate).
        source_run = Path(resume_from)
        source_dir = (source_run if source_run.is_dir() else source_run.parent).resolve()
        counter = 1
        while out.exists() or out == source_dir:
            suffix = "-resume" if counter == 1 else f"-resume{counter}"
            out = settings.guard_write(settings.models_dir / f"{name}{suffix}")
            counter += 1
    if refit_only:
        beta = None
        if beta_from is not None:
            source = Path(beta_from)
            candidates = (
                (source / "cv" / "history.json", source / "history.json")
                if source.is_dir()
                else (source,)
            )
            for candidate in candidates:
                beta = _betas_from_history(candidate)
                if beta is not None:
                    break
            if beta is None:
                raise typer.BadParameter(
                    f"--beta-from {source} has no history.json with per-fold betas"
                )
        refit_final(
            bags, pool, TokenCache(cache_root), cfg, factory, int(epochs), int(seed), out,
            beta=beta, backbone_name=backbone_name, amp=amp,
            load_workers=int(load_workers), refit_only=True,
            checkpoint_every_epoch=bool(checkpoint_every_epoch),
        )
        typer.echo(f"bags: {len(bags)} labelled, {len(pool)} unlabelled, seed: {int(seed)}")
        typer.echo(f"refit epochs: {int(epochs)} (--refit-only: no CV, no early stopping)")
        typer.echo(f"grader net: {out}")
        return
    if shard:
        # A partial run dir is self-contained at its root: shard.json + folds/f{f}_s{s}.pt
        # and .npz, which `grader-net-merge` reads back verbatim.
        run_cv(
            bags, pool, TokenCache(cache_root), cfg, factory, seed_values, out,
            folds=fold_values, shard=True, amp=amp, max_epochs=max_epochs,
            load_workers=int(load_workers), checkpoint_every_epoch=bool(checkpoint_every_epoch),
            resume_from=resume_from, resume_epoch=int(resume_epoch),
        )
        typer.echo(f"bags: {len(bags)} labelled, {len(pool)} unlabelled")
        typer.echo(f"folds: {list(fold_values)}, seeds: {list(seed_values)}")
        typer.echo(f"partial shard run: {out}")
        return

    cv_dir = out / "cv"
    oof = run_cv(
        bags, pool, TokenCache(cache_root), cfg, factory, seed_values, cv_dir,
        amp=amp, max_epochs=max_epochs, load_workers=int(load_workers),
        checkpoint_every_epoch=bool(checkpoint_every_epoch),
        resume_from=resume_from, resume_epoch=int(resume_epoch),
    )
    history = json.loads((cv_dir / "history.json").read_text())
    best = [entry["best_epoch"] for entry in history["folds"].values()]
    epochs = max(1, int(round(float(np.median(best))))) if best else 1
    refit_final(
        bags, pool, TokenCache(cache_root), cfg, factory, epochs, seed_values[0], out,
        seeds=seed_values, backbone_name=backbone_name, amp=amp,
        load_workers=int(load_workers), checkpoint_every_epoch=bool(checkpoint_every_epoch),
    )

    skipped = sum(
        len(groups) for fold in history.get("skipped", {}).values() for groups in fold.values()
    )
    typer.echo(f"bags: {len(bags)} labelled, {len(pool)} unlabelled, seeds: {list(seed_values)}")
    typer.echo(f"oof rows: {len(oof)} ({(oof['split'] == 'test').sum()} test)")
    if skipped:
        typer.echo(f"skipped (no cached token, no oof row): {skipped} bag/fold scorings")
    typer.echo(f"refit epochs: {epochs} (median CV best epoch)")
    typer.echo(f"grader net: {out}")


@app.command()
def grader_net_merge(
    shards: list[Path] = typer.Option(
        ..., "--shards", help="partial run dir written by `train-grader-net --shard` (repeatable)"
    ),
    out: Path = typer.Option(
        ..., "--out", help="directory to write the merged CV into (the run's cv/ dir: oof.parquet, history.json)"
    ),
) -> None:
    """GraderNet: merge `--shard` partial run dirs into one full `run_cv` output."""
    from cardlab.gn_data import build_bags
    from cardlab.gn_train import merge_shards
    from cardlab.regions import SharpnessRefs, build_sharpness_refs

    settings: Settings = get_settings()
    manifest_path = settings.dataset_dir / "manifest.parquet"
    if not manifest_path.exists():
        typer.echo(f"no manifest at {manifest_path}; run `cardlab dataset` first")
        raise typer.Exit(1)
    manifest = pd.read_parquet(manifest_path)
    refs = (
        SharpnessRefs.from_json(settings.sharpness_refs_path.read_text())
        if settings.sharpness_refs_path.exists()
        else build_sharpness_refs(manifest, "manifest")
    )
    bags, _ = build_bags(manifest, refs)
    out_dir = settings.guard_write(Path(out))
    oof = merge_shards(shards, out_dir, bags)
    typer.echo(f"merged oof rows: {len(oof)} ({(oof['split'] == 'test').sum()} test)")
    typer.echo(f"merged run: {out_dir}")


@app.command()
def gn_export(
    run_dir: Path = typer.Option(..., "--run-dir", help="a train-grader-net run directory"),
    out: Path = typer.Option(..., "--out", help="directory to write the bundle into"),
    refit: bool = typer.Option(
        False, "--refit", help="export the refit's final.pt (the shipped model)"
    ),
    fold: int = typer.Option(None, "--fold", help="with --fold/--seed: a CV fold to export"),
    seed: int = typer.Option(None, "--seed", help="with --fold/--seed: that fold's seed"),
    report: Path = typer.Option(
        None, "--report", help="JSON file of held-out metrics to record in the bundle"
    ),
    variant: str = typer.Option(
        None, "--variant", help="variant letter, for a CV run dir with no config.json"
    ),
    backbone: str = typer.Option(
        None, "--backbone", help="encoder name, for a CV run dir with no config.json"
    ),
) -> None:
    """GraderNet: export one trained model as the offline bundle the service loads."""
    from cardlab.gn_bundle import export_gradernet

    if not refit and (fold is None or seed is None):
        typer.echo("pass --refit, or --fold F --seed S to export one fold's checkpoint", err=True)
        raise typer.Exit(1)
    if refit and (fold is not None or seed is not None):
        typer.echo("--refit exports the whole refit; drop --fold/--seed", err=True)
        raise typer.Exit(1)
    try:
        bundle = export_gradernet(
            Path(run_dir), Path(out), refit=refit, fold=fold, seed=seed,
            report=report, variant=variant, backbone=backbone,
        )
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1)
    config = json.loads((bundle / "config.json").read_text())
    typer.echo(f"variant: {config['variant']}, backbone: {config['backbone']}")
    typer.echo(f"source: {config['source']['kind']} ({config['source']['state']})")
    typer.echo(f"beta: {config['beta']}")
    typer.echo(f"bundle: {bundle}")


@app.command()
def train() -> None:
    """Stage 7: train the condition scorer and save the bundle under models/."""
    settings: Settings = get_settings()
    manifest = pd.read_parquet(settings.dataset_dir / "manifest.parquet")
    bundle = train_scorer(manifest, settings)
    out_dir = settings.guard_write(settings.models_dir / f"scorer-{bundle.version}")
    bundle.save(out_dir)
    typer.echo(f"scorer: {out_dir}")
    typer.echo(json.dumps(bundle.metrics, indent=2, default=str))


def _align_nested(nested: dict, table: pd.DataFrame, manifest: pd.DataFrame) -> dict:
    """Reindex ``nested_outputs`` frames onto the manifest rows (NaN where no embedding)."""
    keys = table[["photo_id", "tile_name"]].astype(str).reset_index(drop=True)
    manifest_key = manifest[["photo_id", "tile_name"]].astype(str).reset_index(drop=True)
    aligned: dict = {}
    for fold, frame in nested.items():
        joined = pd.concat([keys, frame.reset_index(drop=True)], axis=1)
        merged = manifest_key.merge(joined, on=["photo_id", "tile_name"], how="left")
        if len(merged) != len(manifest):
            raise ValueError(
                f"cardlab.cli._align_nested: {len(merged)} aligned rows for "
                f"{len(manifest)} manifest rows; the embedding index contains "
                "duplicate (photo_id, tile_name) rows, so the merge fans out and "
                "the probe frames would misalign against the manifest"
            )
        aligned[fold] = merged[list(frame.columns)]
    return aligned


def _grader_nn(settings: Settings, manifest: pd.DataFrame) -> tuple[dict, dict]:
    """The per-encoder nested outputs and probe sets ``train_grader`` consumes."""
    from cardlab.embed import _load_index, _load_vectors, _model_dir
    from cardlab.probe import fit_all, nested_outputs, training_table

    nn: dict[str, dict] = {}
    probes: dict = {}
    for name, model_name in (
        ("dinov3", settings.embed_model),
        ("siglip", settings.embed_compare_model),
    ):
        model_dir = _model_dir(settings, model_name)
        index = _load_index(model_dir / "index.parquet")
        if len(index) == 0:
            typer.echo(f"skipping measure+{name}: no cached embeddings")
            continue
        vectors = _load_vectors(model_dir / "vectors.npy")
        table = training_table(index, manifest)
        nn[name] = _align_nested(nested_outputs(table, vectors, settings), table, manifest)
        probes[name] = fit_all(table, vectors, settings)
    return nn, probes


@app.command()
def train_grader(
    centering: str = typer.Option(
        "align", "--centering", help="centering features: 'align' (artwork alignment) or 'edge' (borders)"
    ),
    tag: str = typer.Option(
        "", "--tag", help="suffix for the output directory: grader-{version}-{tag}"
    ),
) -> None:
    """Stage 11: train the 8/9/10 grader with network variants and save the bundle."""
    if centering not in ("edge", "align"):
        typer.echo(f"unsupported --centering {centering!r}: use 'edge' or 'align'", err=True)
        raise typer.Exit(2)
    settings: Settings = get_settings()
    from cardlab.grader import train_grader as _train_grader

    manifest = pd.read_parquet(settings.dataset_dir / "manifest.parquet")
    nn, probes = _grader_nn(settings, manifest)

    if not nn:
        typer.echo("no cached embeddings; training the measure-only grader")

    bundle = _train_grader(manifest, settings, nn=nn, probes=probes, centering=centering)
    name = f"grader-{bundle.version}" + (f"-{tag}" if tag else "")
    out_dir = settings.guard_write(settings.models_dir / name)
    bundle.save(out_dir)
    typer.echo(f"grader: {out_dir}")
    typer.echo(json.dumps(bundle.metrics, indent=2, default=str))


def _run_variant(directory: Path) -> str:
    """The ablation letter of a grader-net run: ``config.json``'s ``variant`` first."""
    config = directory / "config.json"
    if config.exists():
        try:
            variant = json.loads(config.read_text()).get("variant")
            if variant:
                return str(variant)
        except (OSError, ValueError):
            pass
    for part in directory.name.split("-"):
        if len(part) == 1 and part.upper() in "ABCDEF":
            return part.upper()
    return directory.name


def _raw_view_metrics(raw: pd.DataFrame) -> dict:
    """The raw-card number of an ``oof_raw.parquet`` frame, with its n and 95 % CI."""
    from cardlab.gn_eval import wilson

    if raw.empty:
        return {"n": 0, "exact": None, "exact_ci": None}
    grades = raw["grade"].to_numpy(dtype=np.float64)
    preds = raw["pred"].to_numpy(dtype=np.float64)
    exact = float(np.mean(preds == grades))
    lo, hi = wilson(int(round(exact * len(raw))), len(raw))
    return {"n": int(len(raw)), "exact": exact, "exact_ci": [lo, hi]}


def _pictures_per_kind(n: int) -> int:
    """Correct (and wrong) sheets per grade for a total budget of ``n`` pictures.

    ``--pictures`` is a total: it is split over the three grades, then over correct and
    wrong predictions, so 12 pictures give two of each per grade and 24 give four.
    """
    return max(1, int(n) // (2 * len(GRADES)))


def _grader_net_pictures(
    settings: Settings, run_dir: Path, oof: pd.DataFrame, n: int
) -> int:
    """Write ``<group>.png`` attention sheets for a run's test predictions.

    The ``oof`` frame supplies the true grades and the P(8/9/10); the run's fold
    checkpoints supply the per-token attention (``gn_viz.fold_attention``), since those
    weights are not stored in the oof. Returns the number of sheets written; a missing
    token cache or ``config.json`` means zero, not a crash.
    """
    from cardlab.cornernet import TinyBackbone, hf_backbone
    from cardlab.gn_data import build_bags
    from cardlab.gn_model import GraderNetConfig
    from cardlab.gn_tiles import TokenCache
    from cardlab.gn_viz import fold_attention, select_pictures, write_pictures
    from cardlab.regions import SharpnessRefs, build_sharpness_refs

    cache_root = settings.cardlab_dir / "gn_cache"
    config_path = Path(run_dir) / "config.json"
    if not cache_root.exists() or not config_path.exists():
        typer.echo(
            f"pictures skipped: no token cache at {cache_root} or no {config_path}", err=True
        )
        return 0
    config = json.loads(config_path.read_text())
    cfg = GraderNetConfig(**config["cfg"])
    backbone = str(config.get("backbone", "tiny"))
    if backbone == "tiny":
        factory = TinyBackbone
    else:
        factory = lambda: hf_backbone(backbone, trainable=False)  # noqa: E731

    manifest = pd.read_parquet(settings.dataset_dir / "manifest.parquet")
    refs = (
        SharpnessRefs.from_json(settings.sharpness_refs_path.read_text())
        if settings.sharpness_refs_path.exists()
        else build_sharpness_refs(manifest, "manifest")
    )
    bags, _ = build_bags(manifest, refs)
    cache = TokenCache(cache_root)
    attention = fold_attention(run_dir, bags, cache, cfg, factory)
    rows = select_pictures(oof, per_grade=_pictures_per_kind(n))
    out_dir = settings.guard_write(settings.dataset_dir / "grader_net_pictures")
    written = write_pictures(rows, {bag.group: bag for bag in bags}, attention, cache, out_dir)
    return len(written)


def _grader_net_html(report: dict, table: pd.DataFrame) -> str:
    """A single-file report: ablation table, adoption verdict and confusion tables."""
    verdict = report.get("adoption") or {}
    failed = ", ".join(verdict.get("failed") or []) or "no verdict"
    if verdict.get("inconclusive"):
        verdict_line = f"INCONCLUSIVE ({failed})"
    else:
        verdict_line = "ADOPT" if verdict.get("adopt") else failed
    shipped_line = (
        f"shipped grader: {report.get('shipped_source')}"
        + (f" (centering {report.get('shipped_centering')})" if report.get("shipped_centering") else "")
        + (f" -- {report.get('shipped_model')}" if report.get("shipped_model") else "")
    )
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>grader-net report</title>",
        "<style>body{font-family:sans-serif;margin:2em}table{border-collapse:collapse;margin:1em 0}",
        "th,td{border:1px solid #ccc;padding:.4em .6em;text-align:right}th{background:#f4f4f4}",
        "</style></head><body>",
        f"<h1>grader-net report</h1><p>adoption: <strong>{verdict_line}</strong></p>",
        f"<p>{shipped_line}</p>",
        "<h2>ablation</h2>",
        table.to_html(),
    ]
    headline = report.get("headline")
    run = report.get("runs", {}).get(headline, {})
    if run.get("confusion"):
        confusion = pd.DataFrame(
            sorted(run["confusion"].items()), columns=["transition", "count"]
        )
        parts.extend(["<h2>confusion</h2>", confusion.to_html(index=False)])
    parts.append("</body></html>")
    return "\n".join(parts)


@app.command()
def grader_net_report(
    runs: list[Path] = typer.Option(
        ..., "--runs", help="grader-net run directory (each holds cv/oof.parquet); repeatable"
    ),
    shipped_model: Path | None = typer.Option(
        None,
        "--shipped-model",
        help=(
            "the shipped grader bundle to compare against (default: the newest "
            "models/grader-* that is a plain bundle, never a models/grader-net-* run)"
        ),
    ),
    pictures: int = typer.Option(
        0,
        "--pictures",
        help=(
            "write N attention sheets in total (0 = none), split over grades and then "
            "over correct/wrong test predictions of the headline run; N=12 gives two of "
            "each per grade"
        ),
    ),
) -> None:
    """GraderNet: score every run, build the ablation table and the adoption verdict."""
    from cardlab.gn_eval import ablation_table, adopt, compare_shipped, score
    from cardlab.grader import train_grader as _train_grader

    settings: Settings = get_settings()
    manifest_path = settings.dataset_dir / "manifest.parquet"
    if not manifest_path.exists():
        typer.echo(f"no manifest at {manifest_path}; run `cardlab dataset` first")
        raise typer.Exit(1)

    run_scores: dict[str, dict] = {}
    run_oofs: dict[str, pd.DataFrame] = {}
    run_dirs: dict[str, Path] = {}
    raw_cards: dict[str, dict] = {}
    for directory in runs:
        directory = Path(directory)
        oof_path = directory / "cv" / "oof.parquet"
        if not oof_path.exists():
            typer.echo(f"no oof.parquet under {directory}/cv", err=True)
            raise typer.Exit(2)
        oof = pd.read_parquet(oof_path)
        variant = _run_variant(directory)
        run_scores[variant] = score(oof)
        run_oofs[variant] = oof
        run_dirs[variant] = directory
        raw_path = directory / "cv" / "oof_raw.parquet"
        if raw_path.exists():
            raw_cards[variant] = _raw_view_metrics(pd.read_parquet(raw_path))

    headline = "A" if "A" in run_scores else next(iter(run_scores))

    comparison = None
    verdict = None
    note = None
    shipped_source = "none"
    shipped_centering: str | None = None
    shipped_dir = _shipped_grader_dir(settings, shipped_model)
    try:
        manifest = pd.read_parquet(manifest_path)
        if shipped_dir is None:
            raise LookupError(
                "no shipped grader bundle on disk (pass --shipped-model DIR)"
            )
        shipped = GraderBundle.load(shipped_dir)
        if shipped.heldout is not None and len(shipped.heldout):
            heldout = shipped.heldout
            shipped_source = "bundle"
            shipped_centering = shipped.centering
            typer.echo(f"shipped: {shipped_dir} (its own per-group held-out predictions)")
        else:
            # The bundle predates GraderBundle.heldout (the 2026-11-18 bundles do), so
            # re-train it -- but with ITS OWN centering, never train_grader's default,
            # or shipped_exact would describe a different grader than the shipped one.
            shipped_centering = _shipped_bundle_centering(shipped_dir)
            typer.echo(
                f"shipped: {shipped_dir} has no per-group held-out predictions; re-training "
                f"it with its own centering={shipped_centering!r} "
                "(the bundle predates GraderBundle.heldout)"
            )
            nn, probes = _grader_nn(settings, manifest)
            retrained = _train_grader(
                manifest, settings, nn=nn, probes=probes, centering=shipped_centering
            )
            if retrained.heldout is None or not len(retrained.heldout):
                raise LookupError("the re-trained shipped grader exposed no held-out predictions")
            heldout = retrained.heldout
            shipped_source = "retrained"

        heldout = heldout[["group", "pred"]].copy()
        oof_dtype = run_oofs[headline]["group"].dtype
        if str(heldout["group"].dtype) != str(oof_dtype):
            heldout["group"] = heldout["group"].astype(oof_dtype)
        comparison = compare_shipped(run_oofs[headline], heldout)
        ok, failed = adopt(run_scores[headline], comparison)
        verdict = {"adopt": ok, "failed": failed, "headline": headline}
        typer.echo("ADOPT" if ok else (", ".join(failed) or "DO NOT ADOPT"))
    except Exception as error:  # noqa: BLE001 - the report must survive a missing encoder cache
        # Never invent shipped_exact: with no trusted shipped grader the adoption rule
        # is unknown, so the verdict is explicitly inconclusive and the rule failed.
        reason = f"shipped grader unavailable: {error}"
        _, failed = adopt(
            run_scores[headline], {"net_exact": float("nan"), "shipped_exact": float("nan")}
        )
        verdict = {
            "adopt": False,
            "failed": failed,
            "headline": headline,
            "inconclusive": True,
            "reason": reason,
        }
        comparison = None
        shipped_source = "none"
        shipped_centering = None
        note = f"compare_shipped skipped: {error}"
        typer.echo(
            f"INCONCLUSIVE: {reason}; failed rule(s): {', '.join(failed)}", err=True
        )

    table = ablation_table(run_scores)
    report = {
        "headline": headline,
        "runs": run_scores,
        "ablation": table.reset_index().rename(columns={"index": "run"}).to_dict("records"),
        "compare_shipped": comparison,
        "adoption": verdict,
        "raw_cards": raw_cards,
        "shipped_source": shipped_source,
        "shipped_model": str(shipped_dir) if shipped_dir is not None else None,
        "shipped_centering": shipped_centering,
    }
    if note:
        report["note"] = note

    out_json = settings.guard_write(settings.dataset_dir / "grader_net_report.json")
    out_html = settings.guard_write(settings.dataset_dir / "grader_net_report.html")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, default=str))
    out_html.write_text(_grader_net_html(report, table))
    typer.echo(f"report: {out_json}")
    typer.echo(f"report: {out_html}")
    if pictures > 0:
        try:
            written = _grader_net_pictures(
                settings, run_dirs[headline], run_oofs[headline], pictures
            )
        except Exception as error:  # noqa: BLE001 - pictures must not sink the report
            typer.echo(f"pictures skipped: {error}", err=True)
        else:
            typer.echo(f"pictures: {written} -> {settings.dataset_dir / 'grader_net_pictures'}")


def _shipped_grader_dir(settings: Settings, override: Path | None = None) -> Path | None:
    """The shipped grader bundle to compare against, or None when there is none.

    ``--shipped-model`` (``override``) wins when given. Otherwise this is the newest
    ``models/grader-*`` directory that is a plain :class:`GraderBundle` -- it carries a
    ``refs.json`` -- and is **not** a GraderNet run: those are saved as
    ``models/grader-net-<variant>-<date>`` and hold ``cv/`` plus ``config.json``, so they
    are skipped by name. Directory names end in an ISO date, so a name sort is a date
    sort and the last entry is the newest.
    """
    if override is not None:
        return Path(override)
    models_dir = settings.models_dir
    if not models_dir.is_dir():
        return None
    candidates = sorted(
        path
        for path in models_dir.glob("grader-*")
        if path.is_dir()
        and not path.name.startswith("grader-net-")
        and (path / "refs.json").is_file()
    )
    return candidates[-1] if candidates else None


def _shipped_bundle_centering(directory: Path) -> str:
    """The centering a shipped bundle was trained with, from its own ``refs.json``.

    Read exactly like :meth:`GraderBundle.load` reads it (``"edge"`` when the key is
    absent, for bundles saved before the field existed) and report it, so a re-trained
    comparison is never silently trained with a different centering.
    """
    refs = json.loads((directory / "refs.json").read_text())
    return str(refs.get("centering", "edge"))


def _read_photo(path: str) -> np.ndarray | None:
    """A photo file as a BGR array, or None when it cannot be read."""
    if not Path(path).exists():
        return None
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _load_newest_bundle(settings: Settings) -> ScorerBundle | GraderBundle:
    """The newest saved ``models/grader-*`` directory, else the newest ``models/scorer-*``.

    A grader wins: stage 2's answer is a better one than slice 1's scorer's.
    """
    models_dir = settings.models_dir
    graders = sorted(models_dir.glob("grader-*")) if models_dir.exists() else []
    if graders:
        return GraderBundle.load(graders[-1])
    candidates = sorted(models_dir.glob("scorer-*")) if models_dir.exists() else []
    if not candidates:
        typer.echo(
            f"no saved grader or scorer under {models_dir}; "
            "run `cardlab train-grader` or `cardlab train` first."
        )
        raise typer.Exit(1)
    return ScorerBundle.load(candidates[-1])


@app.command()
def score(
    targets: list[str] = typer.Argument(None, help="listing reference (digits, v1|<id>|0, or an ebay.com/itm URL), or photo files when --photos is set"),
    photos: bool = typer.Option(False, "--photos", help="score the positional photo files instead of fetching eBay"),
    title: str = typer.Option(None, "--title", help="listing title for card resolution (used with --photos)"),
    strict_set: bool = typer.Option(
        False, "--strict-set/--no-strict-set", help="refuse other-set titles instead of warning"
    ),
) -> None:
    """Score one listing: the spec section 11a.4 answer as indented JSON."""
    settings: Settings = get_settings()
    bundle = _load_newest_bundle(settings)
    segmenter = None
    if settings.segment_fallback:
        from cardlab.segment import Sam2Segmenter

        segmenter = Sam2Segmenter(settings.sam_checkpoint)
    if photos:
        if not targets:
            typer.echo("--photos needs at least one photo file.")
            raise typer.Exit(1)
        images = []
        for path in targets:
            image = _read_photo(path)
            if image is None:
                typer.echo(f"cannot read photo file: {path}")
                raise typer.Exit(1)
            images.append(image)
        cards = read_cards(settings.silver_dir)
        out = score_photos(images, title, bundle, settings, cards, segmenter=segmenter, strict_set=strict_set)
    else:
        if not targets:
            typer.echo("provide a listing reference or --photos.")
            raise typer.Exit(1)
        if len(targets) > 1:
            typer.echo(
                f"unexpected extra argument(s) after the listing reference: "
                f"{' '.join(targets[1:])}; pass a single reference, or use --photos to score local files."
            )
            raise typer.Exit(1)
        _require_ebay(settings)
        client, _ = _ebay_client(settings)
        out = score_listing(
            parse_listing_ref(targets[0]), bundle, settings, client,
            segmenter=segmenter, strict_set=strict_set,
        )
    typer.echo(json.dumps(out, indent=2))


@app.command()
def export_runtime(
    out: Path = typer.Option(..., "--out", help="directory to write the bundle into"),
    grader: Path = typer.Option(
        None, "--grader", help="grader bundle directory (default: the newest models/grader-*)"
    ),
    sam: bool = typer.Option(
        True, "--sam/--no-sam", help="include the SAM 2.1 Hugging Face cache (~180 MB)"
    ),
    gradernet: Path = typer.Option(
        None,
        "--gradernet-dir",
        "--gradernet",
        help="GraderNet bundle directory (or a refit run dir) to serve instead of the old grader",
    ),
    tar: bool = typer.Option(False, "--tar", help="also write DIR.tar.gz next to DIR"),
) -> None:
    """Build the runtime bundle the Docker service mounts at /data."""
    settings: Settings = get_settings()
    try:
        bundle_dir = _export_runtime(
            settings, out, grader_dir=grader, include_sam=sam, gradernet_dir=gradernet
        )
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1)
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    total = sum(entry["bytes"] for entry in manifest["files"])
    typer.echo(f"bundle: {manifest['bundle_id']}")
    typer.echo(
        f"grader: {manifest['grader']}, cards: {manifest['card_count']}, sam: {manifest['sam']}"
    )
    typer.echo(f"gradernet: {manifest.get('gradernet') or 'none (old grader)'}")
    typer.echo(f"size: {total / 2**20:.1f} MiB ({total} bytes)")
    typer.echo(f"path: {bundle_dir}")
    if tar:
        archive = shutil.make_archive(
            str(bundle_dir), "gztar", root_dir=bundle_dir.parent, base_dir=bundle_dir.name
        )
        typer.echo(f"archive: {archive}")


@app.command()
def serve(
    data_root: Path = typer.Option(..., "--data-root", help="runtime bundle directory to serve"),
    jobs: Path = typer.Option(..., "--jobs", help="directory the job store lives in"),
    host: str = typer.Option("0.0.0.0", "--host", help="interface to bind"),
    port: int = typer.Option(8000, "--port", help="port to bind"),
) -> None:
    """Run the local grading service: FastAPI API plus the background job worker."""
    import uvicorn

    from cardlab.service.app import create_app
    from cardlab.service.jobs import JobStore
    from cardlab.service.runtime import load_runtime

    ctx = load_runtime(data_root)
    store = JobStore(jobs)
    app = create_app(ctx, store)
    uvicorn.run(app, host=host, port=port)


@app.command()
def slab_bench(
    baseline: str = typer.Argument(..., help="measured parquet with the rules-v1 baseline"),
    n: int = typer.Option(200, "--n", help="sample size"),
    seed: int = typer.Option(0, "--seed", help="sampling seed"),
) -> None:
    """Task 5b: benchmark the direct slab search on photos that fail rules v1."""
    settings = get_settings()
    out = run_slab_bench(settings, Path(baseline), n=n, seed=seed)
    typer.echo(json.dumps(out, indent=2, default=str))


@app.command()
def regcheck(
    baseline: str = typer.Argument(..., help="measured parquet with the existing-success baseline"),
    candidate: str = typer.Argument(..., help="measured parquet with the candidate run"),
) -> None:
    """The registration correctness check: compare two measured parquet files."""
    settings: Settings = get_settings()
    base = pd.read_parquet(Path(baseline))
    cand = pd.read_parquet(Path(candidate))
    out = registration_check(base, cand)
    path = write_registration_audit(settings, base, cand)
    typer.echo(json.dumps(out, indent=2, default=str))
    typer.echo(f"audit: {path}")


@app.command()
def centering_audit(
    n: int = typer.Option(50, "--n", help="sample size"),
    seed: int = typer.Option(0, "--seed", help="sampling seed"),
) -> None:
    """Task 8: audit the centering edge search on registered plain-border photos."""
    settings: Settings = get_settings()
    path, summary = run_centering_audit(settings, n=n, seed=seed)
    typer.echo(f"audit: {path}")
    typer.echo(f"photos rendered: {summary['photos_rendered']}")
    typer.echo("per-side table (inside / at_inner / at_outer / none / glare):")
    for side, counts in summary["by_side"].items():
        cells = " ".join(f"{cls}:{counts[cls]}" for cls in ("inside", "at_inner", "at_outer", "none", "glare"))
        typer.echo(f"  {side}: {cells}")
    typer.echo(
        "totals: "
        + " ".join(f"{cls}:{summary['totals'][cls]}" for cls in ("inside", "at_inner", "at_outer", "none", "glare"))
    )


def _mm(frame) -> str:
    """A (L, R, T, B) millimetre frame for printing."""
    return " ".join(f"{float(value):.2f}" for value in frame) + " mm"


def _back_canons(
    settings: Settings,
    n_backs: int,
    stats: dict | None = None,
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """The eligible back rows (highest px_per_mm first) and their canon warps.

    ``measured.parquet`` carries the row filters but not the registration geometry
    (``pipeline.MEASURED_CARRY`` keeps it out), so ``quad_xy`` and friends are joined
    from ``registered.parquet`` on ``photo_id`` before ``from_row`` rebuilds the quad
    -- the same tolerant join ``embed._join_registration`` performs. A row without
    joined geometry rebuilds as ``quad=None`` and is skipped; both that and a photo
    file whose path no longer exists are counted in ``stats`` so the command reports
    them instead of succeeding silently.
    """
    stats = stats if stats is not None else {}
    stats.setdefault("n_backs_missing_files", 0)
    stats.setdefault("n_backs_no_geometry", 0)

    path = settings.measured_path
    if not path.exists() or n_backs <= 0:
        return pd.DataFrame(), []
    measured = pd.read_parquet(path)
    if "is_back" not in measured.columns:
        return pd.DataFrame(), []

    joined = _join_registration(measured, settings)
    stats["no_registration_geometry"] = "quad_xy" not in joined.columns

    mask = joined["is_back"].fillna(False).astype(bool)
    if "ingest_ok" in joined.columns:
        mask &= joined["ingest_ok"].fillna(False).astype(bool)
    if "duplicate_of" in joined.columns:
        mask &= joined["duplicate_of"].isna()
    if "register_quality" in joined.columns:
        mask &= joined["register_quality"].fillna(0.0) >= settings.register_quality_min
    if "px_per_mm" in joined.columns:
        mask &= joined["px_per_mm"].fillna(0.0) >= settings.px_per_mm_min
    if "match_confidence" in joined.columns:
        mask &= joined["match_confidence"].fillna("") != "mismatch"

    selected = joined[mask]
    if "px_per_mm" in selected.columns:
        selected = selected.sort_values("px_per_mm", ascending=False)
    selected = selected.head(n_backs)
    canons: list[np.ndarray] = []
    for _, row in selected.iterrows():
        local_path = row.get("local_path")
        if not isinstance(local_path, str) or not local_path or not Path(local_path).exists():
            stats["n_backs_missing_files"] += 1
            continue
        img = _read_photo(local_path)
        if img is None:
            stats["n_backs_missing_files"] += 1
            continue
        registration = from_row(row)
        if registration.quad is None:
            stats["n_backs_no_geometry"] += 1
            continue
        canons.append(canon_warp(img, registration.quad))
    return selected, canons


@app.command()
def centering_refs(
    n_backs: int = typer.Option(300, "--n-backs", help="back photos to build the back reference from"),
) -> None:
    """Stage 3: the set-wide nominal front frame and the back reference image."""
    settings = get_settings()

    front_canons = []
    for path in sorted(settings.pristine_dir.glob("*/*.webp")):
        try:
            front_canons.append(load_pristine(path).canon_bgr)
        except ValueError as exc:
            typer.echo(f"skipped {path}: {exc}", err=True)
    if not front_canons:
        typer.echo(f"no pristine references under {settings.pristine_dir}", err=True)
        raise typer.Exit(1)
    typer.echo(f"front references: {len(front_canons)}")

    raw, symmetric, per_reference = nominal_frame(front_canons)
    typer.echo(f"front frame raw (L R T B): {_mm(raw)}")
    outside = [(side, raw[i]) for i, side in enumerate("lrtb") if not 1.8 <= raw[i] <= 3.0]
    if outside:
        typer.echo(
            "stop: raw front frame outside 1.8-3.0 mm (spec 8): "
            + ", ".join(f"{side}={value:.2f} mm" for side, value in outside)
        )
        raise typer.Exit(3)
    typer.echo(f"front frame symmetric (L R T B): {_mm(symmetric)}")

    back_stats: dict = {}
    selected, back_canons = _back_canons(settings, n_backs, stats=back_stats)
    typer.echo(f"back photos selected: {len(selected)} (of the top {n_backs} by px_per_mm)")
    back_canon = back_symmetric = back_raw = None
    stats: dict = {}
    if back_canons:
        back_canon, back_symmetric, back_raw = build_back_reference(back_canons, stats=stats)
        typer.echo(f"back frame raw (L R T B): {_mm(back_raw)}")
        typer.echo(f"back frame symmetric (L R T B): {_mm(back_symmetric)}")
    elif back_stats.get("no_registration_geometry"):
        typer.echo(
            "back reference: none (registered.parquet is missing or carries no "
            "registration geometry to rebuild the back canons)"
        )
    else:
        typer.echo("back reference: none (no eligible back photos)")
    typer.echo(
        f"backs rotated: {stats.get('n_rotated', 0)}, dropped: {stats.get('n_dropped', 0)}, "
        f"used: {stats.get('n_used', 0)}"
    )
    typer.echo(
        f"back photos skipped: {back_stats.get('n_backs_missing_files', 0)} missing/unreadable, "
        f"{back_stats.get('n_backs_no_geometry', 0)} without registration geometry"
    )

    report = {
        "n_references": len(front_canons),
        "per_reference": per_reference,
        "front_frame_raw_mm": list(raw),
        "front_frame_mm": list(symmetric),
        "n_backs": len(back_canons),
        "n_backs_requested": n_backs,
        "n_backs_selected": len(selected),
        "n_backs_missing_files": back_stats.get("n_backs_missing_files", 0),
        "n_backs_no_geometry": back_stats.get("n_backs_no_geometry", 0),
        "no_registration_geometry": bool(back_stats.get("no_registration_geometry", False)),
        "n_backs_rotated": stats.get("n_rotated", 0),
        "n_backs_dropped": stats.get("n_dropped", 0),
        "n_backs_used": stats.get("n_used", 0),
        "back_frame_raw_mm": None if back_raw is None else list(back_raw),
        "back_frame_mm": None if back_symmetric is None else list(back_symmetric),
    }
    save_centering_refs(
        CenteringRefs(symmetric, raw, back_canon, back_symmetric, back_raw, report), settings
    )
    typer.echo(f"refs: {settings.centering_refs_path}")
    typer.echo(f"back image: {settings.back_reference_path}")


@app.command()
def recenter(
    workers: int | None = typer.Option(
        None, "--workers", help="worker processes (1 runs in this process)"
    ),
) -> None:
    """Stage 3: refill the ctr_* centering columns from the stored registrations."""
    settings = get_settings()
    try:
        path = recenter_run(settings, workers=workers)
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1)
    measured = pd.read_parquet(path)

    measured_ok = measured["ctr_reason"].isna()

    def share(mask) -> float:
        total = int(mask.sum())
        return float((mask & measured_ok).sum()) / total if total else 0.0

    front = measured["ctr_side"] == "front"
    back = measured["ctr_side"] == "back"
    typer.echo(f"recentered: {path}")
    typer.echo(f"photos: {len(measured)}")
    typer.echo(
        f"front measured: {share(front):.1%} "
        f"({int((front & measured_ok).sum())}/{int(front.sum())})"
    )
    typer.echo(
        f"back measured: {share(back):.1%} "
        f"({int((back & measured_ok).sum())}/{int(back.sum())})"
    )
    typer.echo("ctr_reason counts:")
    for reason, count in measured.loc[~measured_ok, "ctr_reason"].value_counts().items():
        typer.echo(f"  {reason}: {count}")


@app.command()
def centering_check(
    n: int = typer.Option(50, "--n", help="overlays per side in the report"),
    seed: int = typer.Option(0, "--seed", help="sampling seed"),
    calibrate: bool = typer.Option(
        False, "--calibrate", help="print wrong/right-card confidence percentiles and exit"
    ),
    by_holder: bool = typer.Option(
        False, "--by-holder", help="with --calibrate: sample and suggest per holder"
    ),
) -> None:
    """Stage 3: the centering validation report and wrong-card calibration."""
    settings = get_settings()
    if calibrate:
        measured = pd.read_parquet(settings.measured_path)
        refs = load_centering_refs(settings)
        if refs is None:
            typer.echo("no centering references: run `cardlab centering-refs` first", err=True)
            raise typer.Exit(1)
        card_refs = pipeline._load_pristine_refs(measured, settings)

        def _percentile(values: np.ndarray, q: float) -> float:
            return float(np.percentile(values, q)) if values.size else float("nan")

        def _line(label: str, values: np.ndarray) -> str:
            return (
                f"{label}: n={len(values)} p50={_percentile(values, 50):.4f} "
                f"p90={_percentile(values, 90):.4f} p99={_percentile(values, 99):.4f} "
                f"max={_percentile(values, 100):.4f}"
            )

        scopes: list[str | None] = (
            _centering_check.eligible_holders(measured, settings) if by_holder else [None]
        )
        per_holder: dict[str, np.ndarray] = {}
        for scope in scopes:
            wrong, right = _centering_check._sample_confidences(
                measured, card_refs, refs, settings, n=300, seed=seed, holder=scope
            )
            prefix = "" if scope is None else f"[{scope}] "
            typer.echo(prefix + _line("wrong-card", wrong))
            typer.echo(prefix + _line("right-card", right))
            if scope is None:
                typer.echo(f"suggest_align_min: {_centering_check.suggest_align_min(wrong):.2f}")
            else:
                per_holder[scope] = wrong
        if by_holder:
            for holder, value in _centering_holders.suggest_align_min_by_holder(per_holder).items():
                typer.echo(f"suggest_align_min[{holder}]: {value:.2f}")
        return

    try:
        path, summary = _centering_check.run(settings, n=n, seed=seed)
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1)
    typer.echo(f"centering check: {path}")
    typer.echo(f"json: {path.parent / 'centering_check.json'}")
    for name, target in summary["targets"].items():
        mark = "PASS" if target["pass"] else "FAIL"
        typer.echo(f"  {name}: {mark}")


@app.command()
def qc(sample: int = 100, seed: int = 0) -> None:
    """Slice-1 QC report: funnel, centering, duplicates, sample grid and leak check."""
    settings: Settings = get_settings()
    path = write_qc(settings, sample=sample, seed=seed)
    page = path.read_text()
    assets = settings.dataset_dir / "qc_assets"
    typer.echo(f"qc: {path}")
    for section in ("funnel", "centering", "duplicates", "sample", "leaks"):
        marker = "present" if f'id="{section}"' in page else "MISSING"
        typer.echo(f"  section #{section}: {marker}")
    images = len(list(assets.glob("*.jpg"))) if assets.exists() else 0
    typer.echo(f"  sample thumbnails: {images} -> {assets}")


if __name__ == "__main__":
    app()
