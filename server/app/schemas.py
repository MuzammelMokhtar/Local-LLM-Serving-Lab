from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]
    system: str | None = None
    max_new_tokens: int = Field(320, ge=1, le=4096)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, gt=0.0, le=1.0)
    kv_mode: Literal["fp16", "int8"] = "fp16"
    speculative: int = Field(0, ge=0, le=20)


class RagChatRequest(ChatRequest):
    top_k: int = Field(4, ge=1, le=12)


class QueryRequest(BaseModel):
    query: str
    top_k: int = Field(5, ge=1, le=20)


class IngestTextRequest(BaseModel):
    text: str
    source: str = "pasted.txt"


class AgentRequest(BaseModel):
    question: str
    max_steps: int = Field(5, ge=1, le=8)


class LoadRequest(BaseModel):
    model_id: str | None = None
    precision: Literal["fp16", "int8", "int4"] = "fp16"


class AdapterRequest(BaseModel):
    name: str | None = None


class BenchmarkRequest(BaseModel):
    model_id: str | None = None
    max_new_tokens: int = Field(96, ge=8, le=512)
    prompt: str | None = None
    matrix: list[dict] | None = None


class ClassifyRequest(BaseModel):
    labels: list[str] = Field(default_factory=lambda: ["a laptop", "a person", "a cat", "a chart"])
