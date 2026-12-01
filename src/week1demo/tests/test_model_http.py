"""HTTPX 网络层测试：MockTransport 拦截请求并返回预设响应，不依赖真实模型服务。

注意：httpx 的超时由真实 transport 实现，MockTransport 不会执行它，
所以“延迟五秒”的场景用整体 deadline 验证，超时配置本身另行断言。
"""

import asyncio
import json
from collections.abc import Callable, Coroutine
from typing import Any

import httpx
import pytest

from week1demo.gateways.model_http import (
    CLIENT_LIMITS,
    CLIENT_TIMEOUT,
    HTTPXModelClient,
    ModelProtocolError,
    build_client,
)

MESSAGES = [{"role": "user", "content": "hi"}]
TOOLS = [{"type": "function", "function": {"name": "get_weather"}}]
OK_BODY = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

Handler = (
    Callable[[httpx.Request], httpx.Response]
    | Callable[[httpx.Request], Coroutine[Any, Any, httpx.Response]]
)


def make_client(handler: Handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://model.test",
        headers={"Authorization": "Bearer test-token"},
    )


# 正常响应 -----------------------------------------------------------------------


async def test_complete_posts_chat_completion_payload() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json=OK_BODY)

    async with make_client(handler) as client:
        message = await HTTPXModelClient(client, model="demo").complete(MESSAGES, TOOLS)

    assert message == {"role": "assistant", "content": "ok"}
    assert seen["url"] == "http://model.test/v1/chat/completions"
    assert seen["body"] == {"model": "demo", "messages": MESSAGES, "tools": TOOLS}
    assert seen["auth"] == "Bearer test-token"


# 429 / 503：有限重试，遵守 Retry-After ---------------------------------------------------


async def test_rate_limit_then_success_is_retried() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json=OK_BODY)

    async with make_client(handler) as client:
        model = HTTPXModelClient(client, max_retries=2, retry_backoff=0)
        message = await model.complete(MESSAGES, TOOLS)

    assert message["content"] == "ok"
    assert calls == 2


async def test_rate_limit_raises_after_retries_are_exhausted() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "rate limited"})

    async with make_client(handler) as client:
        model = HTTPXModelClient(client, max_retries=2, retry_backoff=0)
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await model.complete(MESSAGES, TOOLS)

    assert exc_info.value.response.status_code == 429
    assert calls == 3  # 1 次原始请求 + 2 次重试


async def test_server_error_503_is_retried_then_raised() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "overloaded"})

    async with make_client(handler) as client:
        model = HTTPXModelClient(client, max_retries=1, retry_backoff=0)
        with pytest.raises(httpx.HTTPStatusError):
            await model.complete(MESSAGES, TOOLS)


async def test_client_error_400_is_not_retried() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, json={"error": "bad request"})

    async with make_client(handler) as client:
        model = HTTPXModelClient(client, max_retries=2, retry_backoff=0)
        with pytest.raises(httpx.HTTPStatusError):
            await model.complete(MESSAGES, TOOLS)

    assert calls == 1


# 连接失败 -------------------------------------------------------------------------


async def test_connection_failure_raises_request_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with make_client(handler) as client:
        model = HTTPXModelClient(client, max_retries=0)
        with pytest.raises(httpx.RequestError):
            await model.complete(MESSAGES, TOOLS)


# 延迟五秒 -------------------------------------------------------------------------


async def test_slow_response_hits_overall_deadline() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200, json=OK_BODY)

    async with make_client(handler) as client:
        model = HTTPXModelClient(client, max_retries=0)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(model.complete(MESSAGES, TOOLS), timeout=0.05)


def test_build_client_uses_staged_timeouts_and_bounded_pool() -> None:
    client = build_client(base_url="http://model.test", api_key="secret")

    assert client.timeout == httpx.Timeout(30.0, connect=5.0, write=10.0, pool=5.0)
    assert CLIENT_TIMEOUT.read == 30.0 and CLIENT_TIMEOUT.connect == 5.0
    assert CLIENT_LIMITS.max_connections == 20
    assert CLIENT_LIMITS.max_keepalive_connections == 10
    assert client.headers["authorization"] == "Bearer secret"


# 非法 JSON / 结构不对 ------------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        "<html>not json</html>",
        json.dumps({}),
        json.dumps({"choices": []}),
        json.dumps({"choices": [{"text": "no message"}]}),
    ],
)
async def test_unexpected_payload_raises_protocol_error(body: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body, headers={"x-request-id": "req-123"})

    async with make_client(handler) as client:
        model = HTTPXModelClient(client, max_retries=0)
        with pytest.raises(ModelProtocolError) as exc_info:
            await model.complete(MESSAGES, TOOLS)

    assert "req-123" in str(exc_info.value)  # 记录请求 ID，而不是整个响应体
