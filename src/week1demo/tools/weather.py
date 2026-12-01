"""查询天气：演示用的“真实工具”，数据内置，不发网络请求，保证测试确定性。"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from week1demo.tools.registry import Tool

SUPPORTED_CITIES = ("上海", "北京")

_WEATHER: dict[str, dict[str, Any]] = {
    "上海": {"condition": "多云", "temperature_c": 18, "humidity": 0.62},
    "北京": {"condition": "晴", "temperature_c": 21, "humidity": 0.35},
}


class WeatherArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    city: str = Field(description="城市中文名，例如 上海", min_length=1)


async def get_weather(args: WeatherArgs) -> dict[str, Any]:
    record = _WEATHER.get(args.city)
    if record is None:
        return {
            "error": "unknown_city",
            "city": args.city,
            "supported_cities": list(SUPPORTED_CITIES),
        }
    return {"city": args.city, **record}


weather_tool = Tool(
    name="get_weather",
    description="查询指定城市当前天气。只有用户明确询问天气时才调用。",
    args_model=WeatherArgs,
    fn=get_weather,
)
