"""W1 八类确定性测试：FakeModel 按顺序吐出预设回复，不访问网络，没有随机性。"""

import asyncio
import json
from collections.abc import Iterable
from typing import Any

import pytest
from pydantic import BaseModel

from week1demo.agent.loop import (
    MAX_RESULT_CHARS,
    STATUS_INVALID_JSON,
    STATUS_OK,
    STATUS_TOOL_TIMEOUT,
    STATUS_UNKNOWN_TOOL,
    STATUS_VALIDATION_FAILED,
    RunTimeout,
    StepLimitExceeded,
    ToolErrorBudgetExceeded,
    run_agent,
)
from week1demo.agent.protocol import Message, ToolSpec
from week1demo.tools import build_default_registry
from week1demo.tools.registry import Tool, ToolRegistry

USER: list[Message] = [{"role": "user", "content": "上海天气怎么样？"}]


class FakeModel:
    def __init__(self, replies: Iterable[Message]) -> None:
        self.replies = list(replies)
        self.requests: list[tuple[int, int]] = []

    async def complete(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        self.requests.append((len(messages), len(tools)))
        return self.replies.pop(0)


class HangingModel:
    """模拟模型调用挂起；记录自己是否被取消，用来验证资源清理。"""

    def __init__(self) -> None:
        self.cancelled = False

    async def complete(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return {"role": "assistant", "content": "never"}


def tool_call(call_id: str, name: str, arguments: str | dict[str, Any]) -> Message:
    args = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}
        ],
    }


def final(text: str) -> Message:
    return {"role": "assistant", "content": text}


def tool_messages(messages: list[Message]) -> list[Message]:
    return [m for m in messages if m["role"] == "tool"]


@pytest.fixture
def registry() -> ToolRegistry:
    return build_default_registry()


# 1. 正常回答 -------------------------------------------------------------------


async def test_final_answer_without_tool(registry: ToolRegistry) -> None:
    model = FakeModel([final("你好，我是测试模型。")])

    result = await run_agent(model, list(USER), [], registry=registry)

    assert result.answer == "你好，我是测试模型。"
    assert result.steps == 1
    assert result.tool_calls == []
    assert result.messages == [*USER, final("你好，我是测试模型。")]


# 2. 单次工具调用 -----------------------------------------------------------------


async def test_single_tool_call(registry: ToolRegistry) -> None:
    model = FakeModel(
        [
            tool_call("call_1", "get_weather", {"city": "上海"}),
            final("上海当前多云，气温 18℃。\n"),
        ]
    )

    result = await run_agent(model, list(USER), registry.schemas(), registry=registry)

    assert result.answer == "上海当前多云，气温 18℃。\n"
    assert result.steps == 2
    assert [(r.name, r.status) for r in result.tool_calls] == [("get_weather", STATUS_OK)]
    assert result.tool_calls[0].idempotency_key.endswith(":call_1")

    [tool_message] = tool_messages(result.messages)
    assert tool_message["tool_call_id"] == "call_1"
    assert json.loads(tool_message["content"])["city"] == "上海"
    # 第二轮模型请求能看到工具结果：消息数 1 -> 3，tools 声明每次都带上（默认注册 2 个工具）
    assert model.requests == [(1, 2), (3, 2)]


# 3. 连续工具调用 -----------------------------------------------------------------


async def test_two_sequential_tool_calls(registry: ToolRegistry) -> None:
    model = FakeModel(
        [
            tool_call("c1", "get_weather", {"city": "上海"}),
            tool_call("c2", "celsius_to_fahrenheit", {"celsius": 18}),
            final("上海 18℃，约 64.4℉。"),
        ]
    )

    result = await run_agent(model, list(USER), registry.schemas(), registry=registry)

    assert [r.name for r in result.tool_calls] == ["get_weather", "celsius_to_fahrenheit"]
    assert result.steps == 3
    assert [m["role"] for m in result.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert [m["tool_call_id"] for m in tool_messages(result.messages)] == ["c1", "c2"]


async def test_parallel_tool_calls_in_one_message(registry: ToolRegistry) -> None:
    calls = [
        {
            "id": "c1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "上海"}'},
        },
        {
            "id": "c2",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "北京"}'},
        },
    ]
    model = FakeModel([{"role": "assistant", "content": None, "tool_calls": calls}, final("done")])

    result = await run_agent(model, list(USER), registry.schemas(), registry=registry)

    assert result.steps == 2
    assert [m["tool_call_id"] for m in tool_messages(result.messages)] == ["c1", "c2"]


# 4. 未知工具 ---------------------------------------------------------------------


async def test_unknown_tool_returns_structured_error(registry: ToolRegistry) -> None:
    model = FakeModel([tool_call("c1", "delete_database", {}), final("抱歉，我没有这个工具。")])

    result = await run_agent(model, list(USER), registry.schemas(), registry=registry)

    assert result.answer == "抱歉，我没有这个工具。"
    assert result.tool_calls[0].status == STATUS_UNKNOWN_TOOL
    payload = json.loads(tool_messages(result.messages)[0]["content"])
    assert payload["error"]["type"] == "unknown_tool"
    assert "get_weather" in payload["error"]["message"]


# 5. 非法 JSON ---------------------------------------------------------------------


async def test_invalid_json_arguments(registry: ToolRegistry) -> None:
    model = FakeModel([tool_call("c1", "get_weather", "{not json"), final("参数格式有误。")])

    result = await run_agent(model, list(USER), registry.schemas(), registry=registry)

    assert result.tool_calls[0].status == STATUS_INVALID_JSON
    payload = json.loads(tool_messages(result.messages)[0]["content"])
    assert payload["error"]["type"] == "invalid_json"


# 6. 参数校验失败 -------------------------------------------------------------------


async def test_validation_failure_missing_required_field() -> None:
    executed: list[str] = []

    class EchoArgs(BaseModel):
        text: str

    async def echo(args: EchoArgs) -> dict[str, Any]:
        executed.append(args.text)
        return {"text": args.text}

    registry = ToolRegistry()
    registry.register(Tool(name="echo", description="回显文本", args_model=EchoArgs, fn=echo))
    model = FakeModel([tool_call("c1", "echo", {}), final("缺少参数。")])

    result = await run_agent(model, list(USER), registry.schemas(), registry=registry)

    assert executed == []  # 校验失败时工具根本不会执行
    assert result.tool_calls[0].status == STATUS_VALIDATION_FAILED
    payload = json.loads(tool_messages(result.messages)[0]["content"])
    assert payload["error"]["type"] == "validation_failed"
    assert "text" in payload["error"]["message"]


async def test_validation_failure_extra_field_is_rejected(registry: ToolRegistry) -> None:
    model = FakeModel([tool_call("c1", "get_weather", {"city": "上海", "units": "f"}), final("ok")])

    result = await run_agent(model, list(USER), registry.schemas(), registry=registry)

    assert result.tool_calls[0].status == STATUS_VALIDATION_FAILED


# 7. 超过步数 -----------------------------------------------------------------------


async def test_step_limit_exceeded(registry: ToolRegistry) -> None:
    model = FakeModel(tool_call("c", "get_weather", {"city": "上海"}) for _ in range(100))

    with pytest.raises(StepLimitExceeded):
        await run_agent(model, list(USER), registry.schemas(), registry=registry, max_steps=3)

    assert len(model.requests) == 3  # 到达上限就停，不会无限循环


# 8. 超时或取消 -----------------------------------------------------------------------


async def test_model_timeout_enters_terminal_state(registry: ToolRegistry) -> None:
    model = HangingModel()

    with pytest.raises(RunTimeout):
        await run_agent(model, list(USER), [], registry=registry, timeout=0.05)

    assert model.cancelled  # 挂起的模型调用被取消，不会遗留任务


async def test_external_cancellation_propagates_and_cleans_up(
    registry: ToolRegistry,
) -> None:
    model = HangingModel()
    task = asyncio.create_task(run_agent(model, list(USER), [], registry=registry, timeout=60))
    await asyncio.sleep(0.01)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert model.cancelled


# 其他保护措施 -------------------------------------------------------------------------


async def test_tool_timeout_is_reported_to_model() -> None:
    class NoArgs(BaseModel):
        pass

    async def slow(args: NoArgs) -> dict[str, Any]:
        await asyncio.sleep(60)
        return {}

    registry = ToolRegistry()
    registry.register(Tool(name="slow", description="", args_model=NoArgs, fn=slow, timeout=0.01))
    model = FakeModel([tool_call("c1", "slow", {}), final("工具超时。")])

    result = await run_agent(model, list(USER), registry.schemas(), registry=registry)

    assert result.tool_calls[0].status == STATUS_TOOL_TIMEOUT
    payload = json.loads(tool_messages(result.messages)[0]["content"])
    assert payload["error"]["type"] == "tool_timeout"


async def test_oversized_tool_result_is_truncated() -> None:
    class NoArgs(BaseModel):
        pass

    async def huge(args: NoArgs) -> dict[str, Any]:
        return {"blob": "x" * (MAX_RESULT_CHARS * 2)}

    registry = ToolRegistry()
    registry.register(Tool(name="huge", description="", args_model=NoArgs, fn=huge))
    model = FakeModel([tool_call("c1", "huge", {}), final("ok")])

    result = await run_agent(model, list(USER), registry.schemas(), registry=registry)

    content = tool_messages(result.messages)[0]["content"]
    assert len(content) < MAX_RESULT_CHARS * 2
    assert json.loads(content)["error"]["type"] == "result_truncated"


async def test_tool_error_budget_exhausted(registry: ToolRegistry) -> None:
    model = FakeModel(tool_call("c", "nope", "{}") for _ in range(100))

    with pytest.raises(ToolErrorBudgetExceeded):
        await run_agent(
            model,
            list(USER),
            registry.schemas(),
            registry=registry,
            max_tool_errors=2,
        )


async def test_deterministic_across_three_runs(registry: ToolRegistry) -> None:
    snapshots: list[tuple[Any, ...]] = []

    for _ in range(3):
        model = FakeModel(
            [
                tool_call("c1", "get_weather", {"city": "北京"}),
                tool_call("c2", "celsius_to_fahrenheit", {"celsius": 21}),
                final("北京 21℃，约 69.8℉。"),
            ]
        )
        result = await run_agent(model, list(USER), registry.schemas(), registry=registry)
        assert result.answer == "北京 21℃，约 69.8℉。"
        snapshots.append(
            (
                *((r.tool_call_id, r.name, r.args_summary, r.status) for r in result.tool_calls),
                *[json.dumps(m, sort_keys=True) for m in result.messages],
            )
        )

    assert snapshots[0] == snapshots[1] == snapshots[2]


async def test_registry_declares_openai_style_tools(registry: ToolRegistry) -> None:
    weather = next(t for t in registry.schemas() if t["function"]["name"] == "get_weather")

    assert weather["type"] == "function"
    assert weather["function"]["parameters"]["required"] == ["city"]
    assert weather["function"]["parameters"]["additionalProperties"] is False
