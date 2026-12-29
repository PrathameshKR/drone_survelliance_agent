from pydantic import BaseModel, Field
from typing import Literal

class AlertRule(BaseModel):
    kind: Literal["repeat_appearances", "night_presence", "restricted_zone", "loitering"] = "repeat_appearances"
    threshold: int = 2
    description: str = "Alert after repeated appearances"

class MonitoringConfig(BaseModel):
    instruction: str
    action: Literal["track", "detect", "alert"] = "track"
    target_object: str
    detector_labels: list[str] = Field(default_factory=list)
    clip_descriptions: list[str] = Field(default_factory=list)
    attributes: list[str] = Field(default_factory=list)
    alert_rules: list[AlertRule] = Field(default_factory=list)

class ConfigureRequest(BaseModel):
    instruction: str

class SearchRequest(BaseModel):
    query: str
    limit: int = Field(default=10, ge=1, le=100)

class AskRequest(BaseModel):
    question: str
