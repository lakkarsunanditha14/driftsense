"""P8.2: request and response models (Pydantic v2) - they also drive the /docs page."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ScoreRequest(BaseModel):
    lines: list[str] = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Log lines of ONE session, in time order. Raw HDFS lines "
        "(`081109 203518 143 INFO dfs.DataNode$DataXceiver: ...`) or message text only.",
        examples=[
            [
                "081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for "
                "block blk_38865049064139660 terminating",
                "081109 203807 222 INFO dfs.DataNode$PacketResponder: Received block "
                "blk_-6952295868487656571 of size 67108864 from /10.251.39.64",
            ]
        ],
    )
    gaps_s: list[float] | None = Field(
        None,
        description="Seconds since the previous line, one per line (first = 0). If omitted, "
        "taken from the HDFS timestamps, or 0 when lines have none.",
    )
    top_k: int = Field(3, ge=1, le=20, description="How many lines to return as the explanation.")


class LineResult(BaseModel):
    position: int
    text: str
    template_id: int = Field(description="-1 = unknown; >= 1,000,000 = learned while serving")
    template: str
    is_new_template: bool
    attention: float = Field(description="Share of the model's attention (explanation, C4)")


class ScoreResponse(BaseModel):
    score: float = Field(description="Anomaly score (logit); higher = more anomalous")
    probability: float
    alert: bool
    threshold: float
    p_value: float = Field(description="Conformal p-value vs normal calibration sessions (C2)")
    n_lines: int
    n_new_templates: int
    truncated: bool = Field(description="True if the session is longer than the model reads")
    top_lines: list[LineResult]
    lines: list[LineResult]


class HealthResponse(BaseModel):
    status: str
    version: str
    model: dict


class TemplateItem(BaseModel):
    template_id: int
    template: str
    learned_online: bool
