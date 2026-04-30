# -
基于 LangChain + OpenAI API + 内部 Wiki 检索 的 自动化运维工单诊断 Agent
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运维工单诊断 Agent - 完整实现
功能：解析告警 -> 检索历史相似案例 -> 生成诊断建议和命令
依赖：pip install langchain openai python-dotenv
"""

import os
from dotenv import load_dotenv
from typing import List, Dict, Any
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain.pydantic_v1 import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ==================== 1. 加载配置 ====================
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")  # 可选，如使用代理

if not OPENAI_API_KEY:
    raise ValueError("请在 .env 文件或环境变量中设置 OPENAI_API_KEY")

# 初始化 LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",      # 可改为 gpt-3.5-turbo 节省费用
    temperature=0,
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
)

# ==================== 2. 定义工具 ====================
@tool
def search_similar_cases(component: str, error_summary: str) -> str:
    """
    根据故障组件和错误摘要，从历史工单知识库中检索相似案例。
    返回最相似案例的解决方案或处理步骤。
    """
    # 模拟知识库（实际可替换为向量数据库或 Elasticsearch）
    mock_db = {
        "mysql": "【历史案例】MySQL 连接数过多：执行 'SHOW PROCESSLIST' 查看慢查询，调整 max_connections。",
        "redis": "【历史案例】Redis 内存超限：执行 'INFO memory'，增加 maxmemory 或配置 LRU 淘汰策略。",
        "k8s": "【历史案例】Pod CrashLoopBackOff：执行 'kubectl describe pod <name>' 查看 Events，检查健康检查配置。",
        "postgresql": "【历史案例】PostgreSQL 连接泄漏：查询 pg_stat_activity 并 kill idle 连接。",
        "nginx": "【历史案例】Nginx 502: 检查后端服务状态，查看 error.log 中的 upstream 超时。",
    }
    key = component.lower()
    return mock_db.get(key, "未找到完全匹配的历史案例，建议人工排查。")

@tool
def suggest_command(component: str, diagnosis: str) -> str:
    """
    根据诊断结论，生成建议执行的运维命令（仅用于展示，不会真的执行）。
    """
    cmd_map = {
        "mysql": "mysql -e 'SHOW FULL PROCESSLIST;' | grep -v Sleep",
        "redis": "redis-cli INFO memory | grep used_memory_human",
        "k8s": "kubectl get pods --all-namespaces | grep -v Running",
        "postgresql": "psql -c 'SELECT pid, state, query FROM pg_stat_activity WHERE state = \"idle in transaction\";'",
        "nginx": "tail -f /var/log/nginx/error.log | grep upstream",
    }
    cmd = cmd_map.get(component.lower(), "请人工确定具体命令。")
    return f"建议执行的命令预览（需人工确认后执行）：\n```bash\n{cmd}\n```"

# 为工具定义输入 schema（帮助 LLM 正确传参）
class SearchInput(BaseModel):
    component: str = Field(description="受影响的组件名称，如 mysql, redis, k8s")
    error_summary: str = Field(description="错误的简要描述，例如 '连接超时'")

class CommandInput(BaseModel):
    component: str = Field(description="组件名称")
    diagnosis: str = Field(description="诊断结论，例如 '内存使用率过高'")

search_similar_cases.args_schema = SearchInput
suggest_command.args_schema = CommandInput

tools = [search_similar_cases, suggest_command]

# ==================== 3. 创建 Agent ====================
prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一个专业的运维告警诊断助手。
你的任务是：
1. 分析用户给出的告警文本，提取出受影响的**组件**和**错误摘要**。
2. 调用 search_similar_cases 查找历史解决方案。
3. 根据检索结果，调用 suggest_command 生成建议命令。
4. 最终输出结构化诊断报告，包含：组件、根因推测、历史相似案例要点、建议命令。

注意：若告警信息不完整，请要求用户补充关键字段。
"""),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_openai_tools_agent(llm, tools, prompt)
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,              # 打印中间思考链，生产环境可设为 False
    handle_parsing_errors=True,
    max_iterations=5,
)

# ==================== 4. 运行示例 ====================
if __name__ == "__main__":
    # 模拟从监控系统接收的告警文本
    demo_alerts = [
        "【告警】MySQL实例 mysql-01 连接数飙升，当前连接数 1200，超过阈值 800。",
        "Redis 内存使用率 98.7%，key数量 5千万，存在逐出风险。",
        "K8s Pod 'recommend-api-7d8f9' 频繁重启，状态 CrashLoopBackOff。",
        "Nginx 返回 502 错误，upstream 响应超时。",   # 新增测试
    ]

    for idx, alert in enumerate(demo_alerts, 1):
        print(f"\n========== 处理告警 {idx} ==========")
        try:
            response = agent_executor.invoke({"input": alert})
            print("\n【最终诊断报告】")
            print(response["output"])
        except Exception as e:
            print(f"处理失败: {e}")
        print("=" * 60)
