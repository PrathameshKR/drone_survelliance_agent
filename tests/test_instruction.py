from app.schemas import MonitoringConfig
from app.services.gemini_service import parse_instruction

def test_fallback_parser_extracts_blue_sedan(monkeypatch):
    from app import config
    monkeypatch.setattr(config.settings, "gemini_api_key", "")
    cfg = parse_instruction("Track a blue sedan")
    assert cfg.action == "track"
    assert cfg.target_object == "sedan"
    assert "blue" in cfg.attributes
    assert cfg.clip_descriptions

def test_monitoring_schema():
    cfg = MonitoringConfig(
        instruction="Track a red car", target_object="car",
        detector_labels=["car"], clip_descriptions=["a red car"]
    )
    assert cfg.target_object == "car"
