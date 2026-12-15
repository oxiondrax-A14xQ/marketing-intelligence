from __future__ import annotations

from pydantic import BaseModel, Field


class SummaryResponse(BaseModel):
    revenue: float
    marketing_spend: float
    roas: float
    incremental_revenue: float
    best_channel: str
    weeks: int
    start_week: str
    end_week: str


class ChannelSummary(BaseModel):
    channel: str
    channel_label: str
    total_spend: float
    total_contribution: float
    contribution_pct: float
    roas: float
    mroas: float


class SimulateRequest(BaseModel):
    weekly_spend: dict[str, float] = Field(
        ..., description="channel code -> proposed weekly spend, e.g. {'sem': 15000, 'so': 8000}"
    )


class SimulateResponse(BaseModel):
    current_weekly_revenue: float
    simulated_weekly_revenue: float
    pct_change: float
    per_channel_expected_revenue: dict[str, float]


class OptimizeRequest(BaseModel):
    total_budget: float
    min_pct: float = Field(0.3, description="lower bound as fraction of current spend")
    max_pct: float = Field(2.0, description="upper bound as fraction of current spend")


class OptimizeAllocation(BaseModel):
    channel: str
    channel_label: str
    current_budget: float
    recommended_budget: float
    expected_incremental_revenue: float
    expected_roas: float


class OptimizeResponse(BaseModel):
    total_budget: float
    allocations: list[OptimizeAllocation]
    expected_total_incremental_revenue: float
