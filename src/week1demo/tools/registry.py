"""工具注册与分发：每个工具自带声明（JSON Schema）和执行函数，Loop 只通过 registry 取用。"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel


@dataclass(frozen=True, kw_only=True)
class Tool[ArgsT: BaseModel]:
    """一个可被模型调用的工具：声明来自 Args 模型，执行权始终在 fn 手里。"""

    name: str
    description: str
    args_model: type[ArgsT]
    fn: Callable[[ArgsT], Awaitable[dict[str, Any]]]
    timeout: float = 5.0


def _strip_key(node: Any, key: str) -> None:
    if isinstance(node, dict):
        node.pop(key, None)
        for value in node.values():
            _strip_key(value, key)
    elif isinstance(node, list):
        for item in node:
            _strip_key(item, key)


def _parameters_schema(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    _strip_key(schema, "title")
    return schema


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool[Any]] = {}

    def register(self, tool: Tool[Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool[Any] | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        """转成 chat completions 请求里的 tools 字段。"""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": _parameters_schema(tool.args_model),
                },
            }
            for tool in self._tools.values()
        ]
