from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    soldcomps_api_key: str = ""
    soldcomps_base_url: str = "https://api.sold-comps.com"
    category_id: str = "183454"  # eBay CCG Individual Cards
    requests_per_minute: int = 60
    max_retries: int = 5

    data_dir: Path = Path("data")
    download_concurrency: int = 8

    # crop
    border_frac: float = 0.03       # edge strip used to estimate background color
    color_tol: int = 18             # LAB flood-fill tolerance from each border seed
    min_component_frac: float = 0.01
    crop_margin_frac: float = 0.02
    full_frame_area: float = 0.95   # crop box this big -> keep whole image ("full_frame")
    fallback_min_area: float = 0.02

    # center
    canvas_size: int = 1024
    pad_with_background: bool = True  # False -> neutral gray

    # blur
    blur_long_side: int = 800
    blur_lap_var_threshold: float = 100.0  # placeholder; calibrate on hand-tagged images

    # stage 2: single-card filter
    embed_model: str = "google/siglip2-base-patch16-384"
    embed_batch_size: int = 16
    pass_precision_target: float = 0.97
    single_threshold: float = 0.5  # overwritten by the value saved with the trained model

    @property
    def listings_dir(self) -> Path:
        return self.data_dir / "listings"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def manifests_dir(self) -> Path:
        return self.data_dir / "manifests"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def embeddings_dir(self) -> Path:
        return self.data_dir / "embeddings"

    @property
    def labels_dir(self) -> Path:
        return self.data_dir / "labels"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"


def get_settings() -> Settings:
    return Settings()
