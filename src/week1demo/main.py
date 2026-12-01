"""FastAPI 入口：它是服务端，接收 /runs 请求并跑一轮 Agent Loop。

环境变量：
- W1_MODEL_BACKEND   fake（默认）| http
- MODEL_API_BASE_URL http 后端的 base_url，例如 https://api.openai.com/v1
- MODEL_API_KEY      http 后端的 Bearer token
- MODEL_NAME         http 后端的模型名
"""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from typing import Any, Self

import httpx
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from week1demo.agent.loop import (
    RunTimeout,
    StepLimitExceeded,
    ToolErrorBudgetExceeded,
    run_agent,
)
from week1demo.agent.protocol import Message
from week1demo.gateways.model_fake import RuleBasedModel
from week1demo.gateways.model_http import (
    HTTPXModelClient,
    ModelProtocolError,
    build_client,
)
from week1demo.tools import build_default_registry


@dataclass(frozen=True)
class Settings:
    model_backend: str
    model_base_url: str
    model_api_key: str | None
    model_name: str

    @classmethod
    def from_env(cls) -> Self:
        return cls(
            model_backend=os.environ.get("W1_MODEL_BACKEND", "fake").lower(),
            model_base_url=os.environ.get("MODEL_API_BASE_URL", "http://127.0.0.1:8001"),
            model_api_key=os.environ.get("MODEL_API_KEY") or None,
            model_name=os.environ.get("MODEL_NAME", "demo"),
        )


class RunRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class RunResponse(BaseModel):
    answer: str
    steps: int
    tool_calls: list[dict[str, Any]]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = Settings.from_env()
    app.state.settings = settings
    app.state.registry = build_default_registry()

    client = None
    if settings.model_backend == "http":
        client = build_client(base_url=settings.model_base_url, api_key=settings.model_api_key)
        app.state.model = HTTPXModelClient(client, model=settings.model_name)
    else:
        app.state.model = RuleBasedModel()

    try:
        yield
    finally:
        # HTTPX Client 在应用生命周期内只创建一次，关闭时释放
        if client is not None:
            await client.aclose()


def create_app() -> FastAPI:
    app = FastAPI(title="W1 Agent Loop Demo", lifespan=lifespan)

    @app.post("/runs")
    async def create_run(request: Request, body: RunRequest) -> RunResponse:
        messages: list[Message] = [{"role": "user", "content": body.question}]
        try:
            result = await run_agent(
                request.app.state.model,
                messages,
                request.app.state.registry.schemas(),
                registry=request.app.state.registry,
            )
        except RunTimeout as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except (StepLimitExceeded, ToolErrorBudgetExceeded) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except (httpx.HTTPError, ModelProtocolError) as exc:
            # 上游模型服务不可达 / 返回错误状态 / 响应结构不对：是网关问题，不是客户端的问题
            raise HTTPException(status_code=502, detail=f"model upstream error: {exc}") from exc
        return RunResponse(
            answer=result.answer,
            steps=result.steps,
            tool_calls=[asdict(record) for record in result.tool_calls],
        )

    return app


app = create_app()
