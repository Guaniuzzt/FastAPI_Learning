"""没有模型 API key 时的演示后端：按关键词决定是否调用工具，让 /runs 开箱即可跑通。

真实项目里不要用这种方式替代模型，它只是为了让 Loop 和 HTTPX 的部分可以独立演示。
"""

import json

from week1demo.agent.protocol import Message, ToolSpec
from week1demo.tools.weather import SUPPORTED_CITIES


class RuleBasedModel:
    async def complete(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        last = messages[-1]
        if last.get("role") == "tool":
            return {"role": "assistant", "content": self._summarize(str(last.get("content")))}

        question = " ".join(
            str(m.get("content") or "") for m in messages if m.get("role") == "user"
        )
        for city in SUPPORTED_CITIES:
            if city in question and "天气" in question:
                return {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_weather",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": json.dumps({"city": city}, ensure_ascii=False),
                            },
                        }
                    ],
                }
        return {
            "role": "assistant",
            "content": "我是演示用的规则模型，只会查天气。试试：上海天气怎么样？",
        }

    @staticmethod
    def _summarize(content: str) -> str:
        try:
            data = json.loads(content)
        except ValueError:
            return "工具返回了无法解析的结果。"
        if "error" in data:
            return f"查询失败：{data['error'].get('message', data['error'].get('type'))}"
        humidity = int(data["humidity"] * 100)
        return (
            f"{data['city']}当前{data['condition']}，"
            f"气温 {data['temperature_c']}℃，湿度 {humidity}%。"
        )
