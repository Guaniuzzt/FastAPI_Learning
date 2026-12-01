"""Agent Loop：模型只提出“想调用什么”，校验、执行、回传和停止条件都在这里。

停止条件有四个：
1. 模型不再请求工具 —— 成功，返回最终回答
2. 步数用尽（max_steps）            -> StepLimitExceeded
3. 整体截止时间到（timeout）        -> RunTimeout
4. 工具错误太多（max_tool_errors）  -> ToolErrorBudgetExceeded
"""

import asyncio
import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from week1demo.agent.protocol import Message, ModelClient, ToolSpec
from week1demo.tools.registry import ToolRegistry

MAX_RESULT_CHARS = 4000
MAX_ARGS_SUMMARY_CHARS = 200

STATUS_OK = "ok"
STATUS_UNKNOWN_TOOL = "unknown_tool"
STATUS_INVALID_JSON = "invalid_json"
STATUS_VALIDATION_FAILED = "validation_failed"
STATUS_TOOL_TIMEOUT = "tool_timeout"
STATUS_TOOL_ERROR = "tool_error"


class AgentError(Exception):
    """Loop 进入失败终态。"""


class StepLimitExceeded(AgentError):
    pass


class RunTimeout(AgentError):
    pass


class ToolErrorBudgetExceeded(AgentError):
    pass


@dataclass(frozen=True)
class ToolCallRecord:
    """一次工具调用的审计记录：调了什么、参数摘要、耗时、结果状态。"""

    tool_call_id: str
    name: str
    idempotency_key: str
    args_summary: str
    status: str
    duration_ms: float
    detail: str | None = None


@dataclass
class RunResult:
    answer: str
    steps: int
    messages: list[Message]
    tool_calls: list[ToolCallRecord]


def _error(kind: str, message: str) -> dict[str, Any]:
    return {"error": {"type": kind, "message": message}}


def _serialize(result: dict[str, Any]) -> str:
    """限制回传给模型的工具结果大小，避免把大对象塞回上下文。"""
    text = json.dumps(result, ensure_ascii=False)
    if len(text) <= MAX_RESULT_CHARS:
        return text
    return json.dumps(
        {
            "error": {
                "type": "result_truncated",
                "message": f"结果过大，仅保留前 {MAX_RESULT_CHARS} 个字符",
            },
            "preview": text[:MAX_RESULT_CHARS],
        },
        ensure_ascii=False,
    )


async def _execute_call(
    call: dict[str, Any],
    registry: ToolRegistry,
    run_id: str,
) -> tuple[ToolCallRecord, dict[str, Any]]:
    """执行一次工具调用。模型给的 name/arguments 都是不可信输入，出错时返回结构化错误。"""
    function = call.get("function") or {}
    call_id = str(call.get("id") or uuid.uuid4().hex)
    name = str(function.get("name") or "")
    raw_args = function.get("arguments")
    raw_args_text = (
        raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
    )
    started = time.perf_counter()

    def finish(
        status: str, result: dict[str, Any], detail: str | None = None
    ) -> tuple[ToolCallRecord, dict[str, Any]]:
        record = ToolCallRecord(
            tool_call_id=call_id,
            name=name,
            idempotency_key=f"{run_id}:{call_id}",
            args_summary=raw_args_text[:MAX_ARGS_SUMMARY_CHARS],
            status=status,
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
            detail=detail,
        )
        return record, result

    tool = registry.get(name)
    if tool is None:
        return finish(
            STATUS_UNKNOWN_TOOL,
            _error("unknown_tool", f"工具 {name!r} 不存在，可用工具：{registry.names()}"),
            "tool not registered",
        )

    try:
        args = json.loads(raw_args_text)
    except json.JSONDecodeError as exc:
        return finish(
            STATUS_INVALID_JSON,
            _error("invalid_json", f"arguments 不是合法 JSON：{exc.msg}"),
            exc.msg,
        )
    if not isinstance(args, dict):
        return finish(
            STATUS_INVALID_JSON,
            _error("invalid_json", "arguments 必须是 JSON 对象"),
            "arguments is not an object",
        )

    try:
        parsed = tool.args_model.model_validate(args)
    except ValidationError as exc:
        detail = "; ".join(
            f"{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}"
            for err in exc.errors(include_url=False, include_context=False)
        )
        return finish(STATUS_VALIDATION_FAILED, _error("validation_failed", detail), detail)

    try:
        result = await asyncio.wait_for(tool.fn(parsed), timeout=tool.timeout)
    except TimeoutError:
        return finish(
            STATUS_TOOL_TIMEOUT,
            _error("tool_timeout", f"工具 {name} 超过 {tool.timeout}s 未返回"),
            "timeout",
        )
    except Exception as exc:
        return finish(
            STATUS_TOOL_ERROR,
            _error("tool_error", f"{type(exc).__name__}: {exc}"),
            type(exc).__name__,
        )
    return finish(STATUS_OK, result)


async def run_agent(
    model: ModelClient,
    messages: list[Message],
    tools: list[ToolSpec],
    *,
    registry: ToolRegistry,
    max_steps: int = 8,
    timeout: float = 30.0,
    max_tool_errors: int = 4,
    run_id: str | None = None,
) -> RunResult:
    """跑一轮 Agent Loop。messages 会被原地追加，同时也通过 RunResult.messages 返回。"""
    run_id = run_id or uuid.uuid4().hex
    records: list[ToolCallRecord] = []
    tool_errors = 0
    steps = 0

    try:
        async with asyncio.timeout(timeout):
            for _ in range(max_steps):
                steps += 1
                message = await model.complete(messages, tools)
                messages.append(message)

                calls = message.get("tool_calls") or []
                if not calls:
                    return RunResult(
                        answer=str(message.get("content") or ""),
                        steps=steps,
                        messages=messages,
                        tool_calls=records,
                    )

                # 串行执行：工具之间可能有顺序依赖，写操作也不应并发
                for call in calls:
                    record, result = await _execute_call(call, registry, run_id)
                    records.append(record)
                    if record.status != STATUS_OK:
                        tool_errors += 1
                        if tool_errors > max_tool_errors:
                            raise ToolErrorBudgetExceeded(
                                f"run {run_id}: more than {max_tool_errors} tool errors"
                            )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": record.tool_call_id,
                            "content": _serialize(result),
                        }
                    )
    except TimeoutError as exc:
        raise RunTimeout(f"run {run_id}: exceeded {timeout}s deadline") from exc

    raise StepLimitExceeded(f"run {run_id}: exceeded max_steps={max_steps}")
