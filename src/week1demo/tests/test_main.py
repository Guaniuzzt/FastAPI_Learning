"""FastAPI 入口测试：ASGITransport 直接调应用，不监听端口。"""

import json

import httpx
import pytest
from fastapi import FastAPI

from week1demo.main import Settings, create_app


def make_app() -> FastAPI:
    return create_app()


async def test_runs_endpoint_calls_tool_with_fake_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("W1_MODEL_BACKEND", raising=False)
    app = make_app()

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/runs", json={"question": "上海天气怎么样？"})

    assert response.status_code == 200
    data = response.json()
    assert data["steps"] == 2
    assert [c["name"] for c in data["tool_calls"]] == ["get_weather"]
    assert data["tool_calls"][0]["status"] == "ok"
    assert "上海" in data["answer"]


async def test_runs_endpoint_answers_without_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("W1_MODEL_BACKEND", raising=False)
    app = make_app()

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/runs", json={"question": "你好"})

    assert response.status_code == 200
    assert response.json()["steps"] == 1
    assert response.json()["tool_calls"] == []


async def test_runs_endpoint_rejects_empty_question() -> None:
    app = make_app()
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/runs", json={"question": ""})

    assert response.status_code == 422


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("W1_MODEL_BACKEND", "HTTP")
    monkeypatch.setenv("MODEL_API_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("MODEL_API_KEY", "sk-test")
    monkeypatch.setenv("MODEL_NAME", "gpt-demo")

    settings = Settings.from_env()

    assert settings.model_backend == "http"
    assert settings.model_base_url == "https://api.example.com/v1"
    assert settings.model_api_key == "sk-test"
    assert settings.model_name == "gpt-demo"


# http 后端：lifespan 负责创建 / 关闭 HTTPX Client，上游错误映射成 502 --------------------------


def _openai_stub(calls: list[dict[str, object]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append({"auth": request.headers.get("authorization"), "model": body["model"]})
        last = body["messages"][-1]
        if last["role"] != "tool":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": '{"city": "北京"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "北京 21℃"}}]},
        )

    return httpx.MockTransport(handler)


async def test_http_backend_uses_shared_client_and_closes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("W1_MODEL_BACKEND", "http")
    monkeypatch.setenv("MODEL_API_KEY", "sk-test")
    monkeypatch.setenv("MODEL_NAME", "gpt-demo")
    calls: list[dict[str, object]] = []
    clients: list[httpx.AsyncClient] = []

    def fake_build_client(*, base_url: str, api_key: str | None = None) -> httpx.AsyncClient:
        client = httpx.AsyncClient(
            transport=_openai_stub(calls),
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )
        clients.append(client)
        return client

    monkeypatch.setattr("week1demo.main.build_client", fake_build_client)
    app = make_app()

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for _ in range(2):
                response = await client.post("/runs", json={"question": "北京天气"})

        assert response.status_code == 200
        assert response.json()["answer"] == "北京 21℃"

    assert len(clients) == 1  # 多次请求复用同一个 Client
    assert len(calls) == 4 and all(
        c == {"auth": "Bearer sk-test", "model": "gpt-demo"} for c in calls
    )
    assert clients[0].is_closed  # 关闭时释放


async def test_upstream_connection_failure_maps_to_502(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("W1_MODEL_BACKEND", "http")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(
        "week1demo.main.build_client",
        lambda **_: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    app = make_app()

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/runs", json={"question": "hi"})

    assert response.status_code == 502
    assert "model upstream error" in response.json()["detail"]
