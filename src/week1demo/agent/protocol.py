"""模型调用的协议边界。

Loop 只依赖这个接口，不关心背后是 HTTPX 还是测试用的 Fake。
"""

from typing import Any, Protocol

type Message = dict[str, Any]
type ToolSpec = dict[str, Any]


class ModelClient(Protocol):
    async def complete(self, messages: list[Message], tools: list[ToolSpec]) -> Message: ...
