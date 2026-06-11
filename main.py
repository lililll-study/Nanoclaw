from openai import OpenAI
import os
import json

'''
<pre>
入口：启动 Agent 交互循环
<pre>
key列表
deepseek-v4-flash :sk-b48a3bbd77f84f148cc6f0b2d979020f
'''
client = OpenAI(api_key="sk-b48a3bbd77f84f148cc6f0b2d979020f", base_url="https://api.deepseek.com")

# ============ 防爆核心：滑动窗口 ============
tool_call_history = []  # 记录最近的工具调用签名
HISTORY_WINDOW_SIZE = 30
WARNING_THRESHOLD = 10
CIRCUIT_BREAKER_THRESHOLD = 20

def check_tool_loop(tool_name: str, tool_args: str) -> str | None:
    """
    检测死循环：如果同一个工具+参数在滑动窗口里出现次数超过阈值，触发拦截。
    对应 OpenClaw 的 tool-loop-detection.ts 逻辑。
    """
    signature = f"{tool_name}:{tool_args}"

    # 统计当前签名在窗口里出现的次数
    repeat_count = tool_call_history.count(signature)

    if repeat_count >= CIRCUIT_BREAKER_THRESHOLD:
        return f"💀 全局熔断！{tool_name} 已重复调用 {repeat_count} 次，强制终止任务。"
    elif repeat_count >= WARNING_THRESHOLD:
        return (
            f"⚠️ 警告：你已经用相同参数调用 {tool_name} {repeat_count} 次了，"
            f"请停止重复操作，换一个解决思路！"
        )

    # 记录到滑动窗口
    tool_call_history.append(signature)
    if len(tool_call_history) > HISTORY_WINDOW_SIZE:
        tool_call_history.pop(0)  # 滑动：丢掉最老的记录
    return None  # 没有循环，放行

# ============ 工具定义 ============
def read_local_file(file_path: str) -> str:
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"文件不存在：{file_path}"
    except Exception as e:
        return f"读取失败：{str(e)}"

tools = [{
    "type": "function",
    "function": {
        "name": "read_local_file",
        "description": "读取本地文本文件",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "文件路径"}
            },
            "required": ["file_path"]
        }
    }
}]
TOOL_REGISTRY = {"read_local_file": read_local_file}

# ============ Agent 主循环 ============
def nano_agent_loop(user_question: str, max_iterations: int = 32):
    """
    nano 小龙虾的心脏：while 循环 + 滑动窗口防爆。
    对应 OpenClaw 的 run.ts 外层循环 + tool-loop-detection。
    """
    messages = [
        {"role": "system", "content": "你是一个务实的 AI 助手。"},
        {"role": "user", "content": user_question}
    ]

    print(f"\n{'='*50}")
    print(f"👤 你问：{user_question}")
    print(f"{'='*50}")

    for iteration in range(max_iterations):
        print(f"\n🤖 第 {iteration + 1} 轮思考...")

        # 1. 呼叫大模型
        response = client.chat.completions.create(
            model="deepseek-v4-flash",
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )

        reply = response.choices[0].message
        finish_reason = response.choices[0].finish_reason

        # 2. 检查 Stop Reason：模型自己决定停下来了
        if finish_reason == "stop" or not reply.tool_calls:
            print(f"\n✅ 任务结束：{reply.content}")
            return reply.content

        # 3. 模型要调用工具，先过防爆检查！
        messages.append(reply)  # 先把模型的调用请求存入历史

        for tool_call in reply.tool_calls:
            tool_name = tool_call.function.name
            tool_args = tool_call.function.arguments

            # 【核心防爆】滑动窗口检测
            loop_warning = check_tool_loop(tool_name, tool_args)

            if loop_warning and "熔断" in loop_warning:
                # 全局熔断：直接终止
                print(f"\n{loop_warning}")
                return f"任务被安全机制终止：{loop_warning}"

            elif loop_warning:
                # 警告级别：注入错误消息，"拍醒"大模型
                print(f"\n{loop_warning}")
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": f"SYSTEM_ERROR: {loop_warning}"
                })
                continue  # 跳过真实执行，回到循环顶部让模型换策略

            # 4. 安全通过，真正执行工具
            print(f"🛠️ 执行工具：{tool_name}，参数：{tool_args}")
            func = TOOL_REGISTRY.get(tool_name)
            if func:
                args = json.loads(tool_args)
                result = func(**args)
            else:
                result = f"未知工具：{tool_name}"

            print(f"📦 执行结果：{result}")
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result)
            })

    # Max iterations 兜底
    print(f"\n❌ 达到最大循环次数 {max_iterations}，强制终止！")
    return "任务执行超时"


# ============ 测试 ============
if __name__ == "__main__":
    nano_agent_loop("为什么说郭嘉不死卧龙不出")