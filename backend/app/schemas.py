"""Pydantic request/response models for the Facet API."""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Cut(str, Enum):
    fair = "Fair"
    good = "Good"
    very_good = "Very Good"
    premium = "Premium"
    ideal = "Ideal"


class Color(str, Enum):
    D = "D"; E = "E"; F = "F"; G = "G"; H = "H"; I = "I"; J = "J"


class Clarity(str, Enum):
    IF = "IF"; VVS1 = "VVS1"; VVS2 = "VVS2"; VS1 = "VS1"
    VS2 = "VS2"; SI1 = "SI1"; SI2 = "SI2"; I1 = "I1"


class Diamond(BaseModel):
    carat: float = Field(..., gt=0, le=6, examples=[0.9])
    cut: Cut = Cut.ideal
    color: Color = Color.G
    clarity: Clarity = Clarity.VS2
    depth: float = Field(61.5, ge=40, le=80)
    table: float = Field(57.0, ge=40, le=80)
    x: float = Field(0, ge=0, le=15, description="length mm (0 = estimate from carat)")
    y: float = Field(0, ge=0, le=15, description="width mm (0 = estimate from carat)")
    z: float = Field(0, ge=0, le=15, description="depth mm (0 = estimate from carat)")


class Prediction(BaseModel):
    price: int
    low: int
    high: int
    currency: str = "USD"


class Contribution(BaseModel):
    feature: str
    value: float
    impact_usd: float


class Explanation(Prediction):
    base_value: int
    contributions: list[Contribution]


class Stone(BaseModel):
    carat: float
    cut: str
    color: str
    clarity: str
    price: int
    predicted: int
    delta: int
    ratio: float


class DealResponse(BaseModel):
    count: int
    stones: list[Stone]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=200, examples=["1 carat ideal under 6000"])
    limit: int = Field(12, ge=1, le=60)


class SearchResponse(BaseModel):
    query: str
    parsed: dict
    count: int
    stones: list[Stone]


class ChatTurn(BaseModel):
    role: str
    text: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    history: list[ChatTurn] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str
    source: str  # "gemini" or "offline"
