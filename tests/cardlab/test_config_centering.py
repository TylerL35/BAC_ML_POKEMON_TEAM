from cardlab.config import Settings


def test_centering_settings_defaults():
    s = Settings(_env_file=None)
    assert s.centering_align_min == 0.5
    assert s.centering_max_shift_mm == 3.0
    assert s.centering_max_scale_dev == 0.04
    assert s.centering_fallback is True


def test_centering_paths():
    s = Settings(_env_file=None)
    assert s.centering_refs_path == s.pristine_dir / "centering_refs.json"
    assert s.back_reference_path == s.pristine_dir / "back_reference.png"
