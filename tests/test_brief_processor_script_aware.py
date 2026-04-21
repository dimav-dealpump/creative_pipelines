from src.pipeline.brief_processor import CreativeBrief


def test_creative_brief_script_aware_defaults_false():
    brief = CreativeBrief(
        hook_text="h", body_text="b", cta_text="c",
        duration_target=15.0,
    )
    assert brief.script_aware_rewrite is False


def test_creative_brief_script_aware_opt_in():
    brief = CreativeBrief(
        hook_text="h", body_text="b", cta_text="c",
        duration_target=15.0,
        script_aware_rewrite=True,
    )
    assert brief.script_aware_rewrite is True
