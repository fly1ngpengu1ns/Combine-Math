# config.py
import os
import operator
from typing import List, Dict, Optional, Any, TypedDict, Annotated
from pydantic import BaseModel, Field

# --- 全局配置 ---
# 建议将敏感信息放入环境变量，此处为演示方便设有默认值
class Settings:
    # 模型配置
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "sk-xxxx")
    OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "https://xxxx/v1")
    # 推荐使用具备强推理能力的模型
    # MODEL_NAME = "gemini-2.5-pro-thinking"
    MODEL_NAME = 'gpt-4o-mini'
    BATCH_SIZE = 2  # 向量化时的批处理大小
    RETRY_LIMIT = 3  # 各节点最大重试次数
    
    # 路径配置
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PROMPT_DIR = os.path.join(BASE_DIR, "prompt")
    
    DATA_DIR = os.path.join(BASE_DIR, "DataLayer")
    INPUT_DIR = os.path.join(DATA_DIR, "references")
    KNOWLEDGE_BASE_DIR = os.path.join(DATA_DIR, "knowledge_base")
    VECTOR_DB_PATH = os.path.join(DATA_DIR, "chroma_db")
    
    LOGIC_DIR = os.path.join(BASE_DIR, "LogicLayer")
    OUTPUT_DIR = os.path.join(LOGIC_DIR, "output_materials")
    
    # 工具路径
    # 请确保已通过 npm install -g @marp-team/marp-cli 安装 marp
    MARP_CLI_PATH = "marp" 

# 确保输出目录存在
os.makedirs(Settings.KNOWLEDGE_BASE_DIR, exist_ok=True)
os.makedirs(Settings.OUTPUT_DIR, exist_ok=True)

# --- 数据模型 (Pydantic) ---

class MathConcept(BaseModel):
    """
    数学概念模型，用于结构化表示教材中的定义。
    """
    name: str = Field(description="概念名称，如'鸽巢原理'")
    definition_latex: str = Field(description="核心定义的LaTeX公式")
    explanation: str = Field(description="概念的通俗解释")
    keywords: List[str] = Field(default_factory=list)

class GeneratedProblem(BaseModel):
    """
    智能体生成的题目及其验证状态。
    """
    original_concept: str
    context_scenario: str = Field(description="题目的应用背景，如'服务器负载均衡'")
    question_text: str = Field(description="完整的题目描述")
    sympy_code: str = Field(description="用于验证题目逻辑的Python/SymPy代码")
    is_valid: bool = False
    validation_feedback: str = ""
    calculated_answer: str = ""

# --- LangGraph 状态定义 ---

class AgentState(TypedDict):
    """
    在智能体工作流中流转的共享状态。
    使用 Annotated[List, operator.add] 意味着新消息会被追加而非覆盖。
    """
    # 用户输入
    user_query: str
    # RAG 检索结果
    retrieved_context: List[str]
    
    # 工作流中间产物
    generated_problem: Optional[GeneratedProblem]
    critique_feedback: str
    
    # 幻灯片内容 (Markdown)
    slide_content: Optional[str]
    
    # 循环控制
    iteration_count_test: int
    iteration_count_slides: int
    
    # 消息历史 (用于调试和上下文保持)
    messages: Annotated[List[str], operator.add]