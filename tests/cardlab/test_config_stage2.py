from cardlab.config import Settings


def test_stage2_defaults_reflect_the_adopted_rules_and_fallback():
    # Task 7 Step 7 adopted both after the correctness check; before adoption these
    # defaults were "v1" / False (see the results file's adoption ruling).
    s = Settings(_env_file=None)
    assert (s.registration_rules, s.segment_fallback) == ("v2", True)
    assert (s.raw_angle_tol_deg, s.area_ratio_max_v2, s.edge_margin_px) == (25.0, 0.995, 2)
    assert s.focal_range == (0.6, 2.0) and (s.slab_aspect, s.toploader_aspect) == (0.60, 0.7525)
    assert s.embed_model == "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"
    assert s.embed_compare_model == "google/siglip2-base-patch16-384"
    assert s.graded_grades == (8.0, 9.0, 10.0) and s.collect_max_pages == 5
    assert (s.probe_components, s.grader_min_per_grade, s.grader_keep_margin) == (32, 100, 0.03)
    assert s.embeddings_dir == s.cardlab_dir / "embeddings"
