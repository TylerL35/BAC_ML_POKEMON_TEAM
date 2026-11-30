from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT.parent / ".env", REPO_ROOT / ".env"),
        env_prefix="CARDLAB_",
        extra="ignore",
    )

    data_root: Path = REPO_ROOT.parent / "data"

    # eBay keys keep their unprefixed names so they are shared with the rest of the repo.
    ebay_client_id: str = Field("", validation_alias="EBAY_CLIENT_ID")
    ebay_client_secret: str = Field("", validation_alias="EBAY_CLIENT_SECRET")
    ebay_daily_call_cap: int = 4800

    # corpus scope
    scope_min_rarity_rank: int = 2
    download_concurrency: int = 8

    # constants, verbatim from the spec
    card_aspect: float = 0.715882  # 63 x 88 mm
    canon_w: int = 1024
    canon_h: int = 1430
    min_region_px: int = 48
    glare_max: float = 0.35
    register_quality_min: float = 0.6
    px_per_mm_min: float = 8.0
    aspect_tol: float = 0.08
    angle_tol_deg: float = 8.0
    area_ratio_min: float = 0.15
    area_ratio_max: float = 0.95
    sharpness_min_rel: float = 0.5
    phash_max_hamming: int = 6

    # stage 2: registration rules, collection and the grader
    registration_rules: str = "v2"
    raw_angle_tol_deg: float = 25.0
    area_ratio_max_v2: float = 0.995
    edge_margin_px: int = 2
    focal_range: tuple[float, float] = (0.6, 2.0)
    slab_aspect: float = 0.60
    toploader_aspect: float = 0.7525
    slab_inner: dict[str, dict] = {
        g: {
            "width_ratio": (0.70, 0.86),
            "side_inset": (0.03, 0.20),
            "top_inset": (0.10, 0.45),
            "bottom_inset": (0.03, 0.20),
        }
        for g in ("PSA", "CGC", "BGS", "default")
    }
    segment_fallback: bool = True
    sam_checkpoint: str = "facebook/sam2.1-hiera-small"
    embed_model: str = "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"
    embed_compare_model: str = "google/siglip2-base-patch16-384"
    collect_max_pages: int = 5
    graded_search_filter: str = "conditionIds:{2750}"
    graded_grades: tuple[float, ...] = (8.0, 9.0, 10.0)
    probe_components: int = 32
    grader_min_per_grade: int = 100
    grader_keep_margin: float = 0.03

    # step 1: the corner network
    corner_pseudo_quality_min: float = 0.9
    corner_input_px: int = 512
    corner_net: str = "off"
    corner_checkpoint: str | None = None

    # step 2: multi-set collection, frozen folds and self-supervised adaptation
    collect_sets: tuple[str, ...] = ("sv01",)
    test_set_id: str = "sv01"
    free_space_min_gib: float = 5.0

    @property
    def cardlab_dir(self) -> Path:
        return self.data_root / "cardlab"

    @property
    def silver_dir(self) -> Path:
        return self.data_root / "silver"

    @property
    def raw_ebay_dir(self) -> Path:
        return self.cardlab_dir / "raw_ebay"

    @property
    def photos_dir(self) -> Path:
        return self.cardlab_dir / "photos"

    @property
    def pristine_dir(self) -> Path:
        return self.cardlab_dir / "pristine"

    @property
    def dataset_dir(self) -> Path:
        return self.cardlab_dir / "dataset"

    @property
    def frozen_splits_path(self) -> Path:
        return self.dataset_dir / "splits_frozen.json"

    @property
    def corner_dir(self) -> Path:
        return self.cardlab_dir / "corner"

    @property
    def corner_bench_path(self) -> Path:
        return self.corner_dir / "bench.parquet"

    @property
    def cards_extra_path(self) -> Path:
        return self.cardlab_dir / "cards_extra.jsonl"

    @property
    def models_dir(self) -> Path:
        return self.cardlab_dir / "models"

    @property
    def embeddings_dir(self) -> Path:
        return self.cardlab_dir / "embeddings"

    @property
    def fetch_log_path(self) -> Path:
        return self.cardlab_dir / "fetch_log.parquet"

    @property
    def corpus_path(self) -> Path:
        return self.cardlab_dir / "corpus.parquet"

    @property
    def registered_path(self) -> Path:
        return self.cardlab_dir / "registered.parquet"

    @property
    def measured_path(self) -> Path:
        return self.cardlab_dir / "measured.parquet"

    @property
    def tiles_path(self) -> Path:
        return self.cardlab_dir / "tiles.parquet"

    @property
    def scores_path(self) -> Path:
        return self.cardlab_dir / "scores.parquet"

    @property
    def sharpness_refs_path(self) -> Path:
        return self.cardlab_dir / "sharpness_refs.json"

    @property
    def centering_refs_path(self) -> Path:
        return self.pristine_dir / "centering_refs.json"

    @property
    def back_reference_path(self) -> Path:
        return self.pristine_dir / "back_reference.png"

    # stage 3: centering measurement
    centering_align_min: float = 0.5
    centering_align_min_by_holder: dict[str, float] = {}
    centering_max_shift_mm: float = 3.0
    centering_max_scale_dev: float = 0.04
    centering_fallback: bool = True

    def guard_write(self, path: Path) -> Path:
        """Return `path` resolved, refusing anything outside <data_root>/cardlab/."""
        resolved = Path(path).resolve()
        root = self.cardlab_dir.resolve()
        if resolved != root and root not in resolved.parents:
            raise ValueError(f"cardlab refuses to write outside {root}: {resolved}")
        return resolved


def get_settings() -> Settings:
    return Settings()
