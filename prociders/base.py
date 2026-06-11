"""
LLM Provider 基础模块
定义了大模型（LLM）服务提供方的抽象接口和基础数据结构。
所有具体的大模型服务（如 OpenAI、DeepSeek、硅基流动等）都需要实现此模块中的抽象基类。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

@dataclass
class ToolCallRequest:
    """
    工具调用请求
    当大模型决定调用某个工具（函数）时，会返回此结构。
    例如：大模型说"我需要调用 get_weather 工具，参数为 city='北京'"
    就会产生一个 ToolCallRequest 对象。
    Attributes:
        id: 工具调用的唯一标识符（用于后续提交结果）
        name: 要调用的工具/函数名称（如 "get_weather"）
        arguments: 调用参数（字典格式，如 {"city": "北京"}）
    """
    id: str
    name: str
    arguments: dict

@dataclass
class LLMResponse:
    """
    LLM 响应
    统一的大模型返回格式，屏蔽不同服务商（OpenAI、DeepSeek、智谱等）的差异。
    Attributes:
        content: 文本内容。当大模型直接回答问题时使用；若大模型要求调用工具，此字段可为 None
        tool_calls: 工具调用请求列表。大模型可能需要一次调用多个工具
        finish_reason: 结束原因，如 "stop"（正常结束）、"length"（长度限制）、"error"（错误）
        usage: Token 使用情况统计，如 {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
    """
    content: str | None # 可以为 None（当没有文本回答时，比如纯工具调用）
    tool_calls: list[ToolCallRequest]   # 工具调用列表
    finish_reason: str = "stop" # 默认结束原因为 "stop"
    usage: dict = field(default_factory=dict)   # 默认空字典，field(default_factory=dict) 确保每个实例有独立的字典

    @property
    def has_tool_calls(self) -> bool:
        """是否包含工具调用"""
        return bool(self.tool_calls)

class LLMProvider(ABC):
    """LLM 提供方抽象基类"""

    @abstractmethod
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        model: str | None = None
    ) -> LLMResponse:
        """
        发送聊天请求

        Args:
            messages: 消息列表，格式参考 OpenAI API
            tools: 工具定义列表（OpenAI Function Calling 格式）
            model: 模型名称（可选）

        Returns:
            LLMResponse: LLM 响应
        """
        pass