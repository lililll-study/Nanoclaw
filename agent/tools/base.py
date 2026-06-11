"""
Agent 工具抽象基层

定义所有工具必须遵循的接口，确保工具能够被 Agent 统一调用，
并能够自动生成 OpenAI Function Calling 所需的 JSON Schema。
"""

from abc import ABC, abstractmethod
from typing import Dict, Any


class Tool(ABC):
    """
    工具抽象基类

    所有 Agent 可调用的工具（如搜索、计算器、数据库查询等）都应继承此类，
    并实现 name、description、parameters 属性以及 execute 方法。

    主要功能：
    - 统一工具接口，便于 Agent 调度
    - 自动生成 OpenAI 格式的 function definition
    - 支持异步执行，适应高并发场景

    使用示例：
        class WeatherTool(Tool):
            name = "get_weather"
            description = "查询指定城市的天气信息"
            parameters = {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称"}
                },
                "required": ["city"]
            }

            async def execute(self, **kwargs) -> str:
                city = kwargs.get("city")
                return f"{city}的天气是晴天"
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """工具名称，用于 LLM 识别和调用"""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """工具功能描述，LLM 会根据此描述决定是否调用该工具"""
        pass

    @property
    @abstractmethod
    def parameters(self) -> Dict[str, Any]:
        """
        工具参数的 JSON Schema 定义

        格式遵循 OpenAI Function Calling 规范：
        {
            "type": "object",
            "properties": {
                "参数名": {
                    "type": "string/integer/boolean/array/object",
                    "description": "参数说明"
                }
            },
            "required": ["必填参数列表"]
        }
        """
        pass

    @abstractmethod
    async def execute(self, **kwargs) -> str:
        """
        异步执行工具逻辑

        Args:
            **kwargs: 由 LLM 解析后传入的参数，与 parameters schema 中的字段对应

        Returns:
            str: 工具执行结果，将返回给 LLM 继续处理
        """
        pass

    def to_function_definition(self) -> Dict[str, Any]:
        """
        将工具转换为 OpenAI 兼容的 function definition 格式

        Returns:
            dict: OpenAI tools 格式的对象
            {
                "type": "function",
                "function": {
                    "name": self.name,
                    "description": self.description,
                    "parameters": self.parameters
                }
            }
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters
            }
        }