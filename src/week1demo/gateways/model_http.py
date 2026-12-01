"""HTTPX 实现 ModelClient：只负责把一次模型调用送出去，并把响应解析成 message。

错误分类（三类互不替代）：
- httpx.RequestError / httpx.TimeoutException：连接失败、超时等传输层问题，由 HTTPX 抛出
- httpx.HTTPStatusError：4xx/5xx，重试耗尽后由 raise_for_status 抛出
- ModelProtocolError：HTTP 成功但响应体不是预期的 chat completion 结构
"""

import asyncio
from typing import Any

import httpx

from week1demo.agent.protocol import Message, ToolSpec

RETRYABLE_STATUS = frozenset({429, 503})
MAX_RETRY_AFTER_SECONDS = 5.0
# 分阶段超时：connect / read / write / pool 各自独立，不等于“整个请求最多 30 秒”
CLIENT_TIMEOUT = httpx.Timeout(30.0, connect=5.0, write=10.0, pool=5.0)
# 连接池略大于并发上限，避免连接池本身成为瓶颈
CLIENT_LIMITS = httpx.Limits(max_connections=20, max_keepalive_connections=10)


class ModelProtocolError(Exception):
    """响应不是预期的 chat completion 结构。"""


def build_client(*, base_url: str, api_key: str | None = None) -> httpx.AsyncClient:
    """创建可复用的 AsyncClient：分阶段超时 + 有界连接池。由调用方在关闭时 aclose()。"""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    return httpx.AsyncClient(
        base_url=base_url,
        headers=headers,
        timeout=CLIENT_TIMEOUT,
        limits=CLIENT_LIMITS,
    )


def _retry_delay(response: httpx.Response, attempt: int, backoff: float) -> float:
    retry_after: str | None = response.headers.get("Retry-After")
    if retry_after is not None:
        try:
            return min(MAX_RETRY_AFTER_SECONDS, float(retry_after))
        except ValueError:
            pass
    return backoff * 2.0 ** (attempt - 1)


class HTTPXModelClient:
    """模型调用是只读且无副作用，所以对 429/503 做有限重试是安全的；工具调用不能照搬这个策略。"""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        model: str = "demo",
        max_retries: int = 2,
        retry_backoff: float = 0.5,
    ) -> None:
        self._client = client
        self._model = model
        self._max_retries = max_retries
        self._retry_backoff = retry_backoff

    async def complete(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        payload = {"model": self._model, "messages": messages, "tools": tools}
        response = await self._post_with_retry(payload)
        response.raise_for_status()
        try:
            message: Message = response.json()["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            request_id = response.headers.get("x-request-id", "n/a")
            raise ModelProtocolError(
                f"unexpected chat completion payload: status={response.status_code}, "
                f"request_id={request_id}"
            ) from exc
        return message

    async def _post_with_retry(self, payload: dict[str, Any]) -> httpx.Response:
        attempts = self._max_retries + 1
        for attempt in range(1, attempts + 1):
            response = await self._client.post("/v1/chat/completions", json=payload)
            if response.status_code not in RETRYABLE_STATUS or attempt == attempts:
                return response
            await asyncio.sleep(_retry_delay(response, attempt, self._retry_backoff))
        raise AssertionError("unreachable")
