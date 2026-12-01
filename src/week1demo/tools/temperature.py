"""摄氏度转华氏度：第二个工具，用来演示连续调用不同工具。"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from week1demo.tools.registry import Tool


class ConvertArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    celsius: float = Field(description="摄氏温度数值")


async def celsius_to_fahrenheit(args: ConvertArgs) -> dict[str, Any]:
    return {"celsius": args.celsius, "fahrenheit": round(args.celsius * 9 / 5 + 32, 1)}


temperature_tool = Tool(
    name="celsius_to_fahrenheit",
    description="把摄氏温度换算成华氏温度。用户要求换算温度单位时才调用。",
    args_model=ConvertArgs,
    fn=celsius_to_fahrenheit,
)
