from week1demo.tools.registry import Tool, ToolRegistry
from week1demo.tools.temperature import temperature_tool
from week1demo.tools.weather import weather_tool


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(weather_tool)
    registry.register(temperature_tool)
    return registry


__all__ = ["Tool", "ToolRegistry", "build_default_registry"]
