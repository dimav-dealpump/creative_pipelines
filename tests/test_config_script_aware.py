from src.config import Settings


def test_script_aware_settings_default_off():
    s = Settings()
    assert s.enable_script_aware_rewrite is False
    assert s.script_aware_content_threshold == 0.18
    assert s.script_aware_max_rewrites == 5
    assert s.script_aware_judge_model == "gemini-2.5-flash"
    assert s.script_aware_judge_band == 0.04
    assert s.enable_script_aware_judge is False


def test_script_aware_threshold_accepts_override():
    s = Settings(script_aware_content_threshold=0.7)
    assert s.script_aware_content_threshold == 0.7
