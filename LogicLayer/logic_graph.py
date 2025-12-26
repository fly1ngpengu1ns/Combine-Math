# logic_graph.py
import os
import json
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from config import Settings, AgentState, GeneratedProblem
from DataLayer.ingestion import KnowledgeBaseManager
from LogicLayer.verifier import MathVerifier
from LogicLayer.renderer import SlideRenderer

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# --- 初始化 ---
llm = ChatOpenAI(
    model=Settings.MODEL_NAME, 
    api_key=Settings.OPENAI_API_KEY, 
    temperature=0.7
)
kb = KnowledgeBaseManager()

# --- Prompts ---
with open(f'{Settings.PROMPT_DIR}/teacher.txt', 'r', encoding='utf-8') as f:
    TEACHER_PROMPT = f.read()

with open(f'{Settings.PROMPT_DIR}/assistant.txt', 'r', encoding='utf-8') as f:
    ASSISTANT_PROMPT = f.read()

with open(f'{Settings.PROMPT_DIR}/critic.txt', 'r', encoding='utf-8') as f:
    CRITIC_PROMPT = f.read()

# --- 节点函数 ---
def retrieve_node(state: AgentState):
    """检索节点：从向量库获取上下文"""
    query = state["user_query"]
    docs = kb.retrieve(query)
    return {"retrieved_context": docs}

def teacher_node(state: AgentState):
    """讲师节点：生成幻灯片内容"""
    context = "\n\n".join(state["retrieved_context"])
    
    messages = [
        SystemMessage(content=TEACHER_PROMPT),
        HumanMessage(content=f'[教材片段]：\n{context}')
    ]
    
    response = llm.invoke(messages)
    return {
        "slide_content": response.content,
        "iteration_count_slides": state["iteration_count_slides"] + 1
    }

def assistant_node(state: AgentState):
    """出题节点：生成题目和验证代码"""
    context = "\n\n".join(state["retrieved_context"])
    
    # 构建 Prompt，如果之前有错误反馈，需要加入 Context
    prompt_content = f'[教材片段]：\n{context}'
    
    # 检查是否有历史错误信息（来自 Verifier）
    if state.get("generated_problem") and not state["generated_problem"].is_valid:
        prompt_content = f"\n上一轮生成的题目为：{state['generated_problem'].question_text}\n"
        prompt_content += f"对应的 SymPy 代码为：\n{state['generated_problem'].sympy_code}\n"
        prompt_content += f"这一题目存在错误：\n{state['generated_problem'].validation_feedback}\n请修正代码或逻辑。"
    
    messages = [
        SystemMessage(content=ASSISTANT_PROMPT),
        HumanMessage(content=prompt_content)
    ]
    
    response = llm.invoke(messages)
    
    # 简单的 JSON 解析
    try:
        # 去除 markdown 代码块标记
        clean_json = response.content.replace("```json", "").replace("```", "").strip()
        data = json.loads(clean_json)
        
        problem = GeneratedProblem(
            original_concept="unknown", # 可由 context 推断
            context_scenario=data.get("context_scenario", ""),
            question_text=data.get("question_text", ""),
            sympy_code=data.get("sympy_code", "")
        )
        return {
            "generated_problem": problem, 
            "iteration_count_test": state["iteration_count_test"] + 1
        }

    except Exception as e:
        return {"messages": e}

def verifier_node(state: AgentState):
    """验证节点：运行代码"""
    problem = state["generated_problem"]
    if not problem:
        return {}
    
    is_valid, msg, result = MathVerifier.verify(problem.sympy_code)
    
    # 更新题目状态
    updated_problem = problem.model_copy()
    updated_problem.is_valid = is_valid
    updated_problem.validation_feedback = msg
    updated_problem.calculated_answer = str(result)
    
    return {"generated_problem": updated_problem}

def critic_node(state: AgentState):
    """批评者：审查内容"""
    content_to_review = state.get("slide_content", "") or str(state.get("generated_problem", ""))
    
    messages = [
        SystemMessage(content=CRITIC_PROMPT),
        HumanMessage(content=content_to_review)
    ]
    
    response = llm.invoke(messages)
    result = response.content.strip()
    
    if "APPROVE" in result:
        return {"critique_feedback": "APPROVE"}
    else:
        return {"critique_feedback": result, "iteration_count_slides": state["iteration_count_slides"] + 1}

# --- 边条件逻辑 ---

def should_continue(state: AgentState):
    """决定是否重试"""
    problem = state["generated_problem"]
    
    if problem and problem.is_valid:
        return "end"
    
    # 防止死循环：最多重试 Settings.RETRY_LIMIT 次
    if state["iteration_count_test"] >= Settings.RETRY_LIMIT:
        return "end"
        
    return "retry"

def check_critique(state: AgentState):
    """决定是结束还是返工"""
    feedback = state["critique_feedback"]
    
    if feedback == "APPROVE":
        return "end"
    
    if state["iteration_count_slides"] >= Settings.RETRY_LIMIT: # 防止无限循环
        return "end"
        
    return "retry"

# --- 图构建 ---

def build_graph():
    workflow = StateGraph(AgentState)
    
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("lecturer", teacher_node)
    workflow.add_node("examiner", assistant_node)
    workflow.add_node("verifier", verifier_node)
    workflow.add_node("critic", critic_node)
    
    workflow.set_entry_point("retrieve")
    
    # 检索后并行执行
    workflow.add_edge("retrieve", "lecturer")
    workflow.add_edge("retrieve", "examiner")
    
    workflow.add_edge("lecturer", "critic")
    
    workflow.add_edge("examiner", "verifier")
    
    # 条件边
    workflow.add_conditional_edges(
        "verifier",
        should_continue,
        {
            "retry": "examiner",
            "end": END
        }
    )
    workflow.add_conditional_edges(
        "critic",
        check_critique,
        {
            "retry": "lecturer", # 批评不通过，回退给讲师重写
            "end": END
        }
    )
    
    return workflow.compile()