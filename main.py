# main.py
import asyncio
import os
# os.environ["OPENAI_API_BASE"] = 'https://xxxx/v1'
# os.environ["OPENAI_API_KEY"] = 'sk-xxxx'
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# os.environ["HF_HOME"] = "xxxx"
# os.environ["SENTENCE_TRANSFORMERS_HOME"] = "xxxx"

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.markdown import Markdown
from rich.syntax import Syntax

from config import Settings, AgentState
from LogicLayer.logic_graph import build_graph
from LogicLayer.renderer import SlideRenderer

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 初始化控制台
console = Console()

def make_layout() -> Layout:
    """定义 TUI 布局结构"""
    layout = Layout(name="root")
    
    # 顶栏：标题
    layout.split(
        Layout(name="header", size=3),
        Layout(name="body", ratio=1),
        Layout(name="footer", size=3)
    )
    
    # 主体：分为左侧（讲义）和右侧（题目生成过程）
    layout["body"].split_row(
        Layout(name="left", ratio=1),
        Layout(name="right", ratio=1)
    )
    
    # 右侧：再分为上（当前状态/题目）和下（验证结果）
    layout["right"].split_column(
        Layout(name="当前状态/题目", ratio=2),
        Layout(name="验证结果", ratio=1)
    )
    
    layout["header"].update(Panel("Neuro-Symbolic Math Tutor System", style="bold white on blue"))
    layout["footer"].update(Panel("System Ready. Waiting for input...", style="dim"))
    
    return layout

async def run_app():
    graph = build_graph()
    layout = make_layout()
    
    # 模拟用户输入
    user_input = input("请输入您的教学指令(默认为\"请解释'鸽巢原理'并出一道关于任务分配的练习题。\"): ")
    if user_input.strip() == "":
        user_input = "请解释'鸽巢原理'并出一道关于任务分配的练习题。"
    
    # 初始状态
    initial_state = AgentState(
        user_query=user_input,
        retrieved_context=None,
        generated_problem=None,
        slide_content=None,
        iteration_count_test=0,
        iteration_count_slides=0,
        critique_feedback="",
        messages=[]
    )
    
    # 更新 UI 显示用户输入
    layout["left"].update(Panel(Markdown(f"**用户指令**: {user_input}\n\n正在检索知识库..."), title="教学内容区"))

    # 启动 Live 渲染
    # refresh_per_second=4 保证流畅度同时不过度占用 CPU
    with Live(layout, refresh_per_second=4, screen=True):
        
        # 异步监听 LangGraph 的事件流
        # stream_mode="updates" 让我们能看到每一步产生的 state 增量
        async for event in graph.astream(initial_state, stream_mode="updates"):
            
            # --- 处理检索节点 ---
            if "retrieve" in event:
                docs = event["retrieve"]["retrieved_context"]
                layout["footer"].update(Panel(f"检索完成，找到 {len(docs)} 条相关资料。", style="green"))
                # 短暂延迟以便用户看清状态变化
                await asyncio.sleep(0.5)

            # --- 处理讲师节点 (PPT生成) ---
            if "lecturer" in event:
                content = event["lecturer"]["slide_content"]
                layout["left"].update(Panel(Markdown(content), title=f"生成的幻灯片内容 (尝试 {event['lecturer']['iteration_count_slides']})"))
                layout["footer"].update(Panel("幻灯片内容生成完成。", style="green"))
                
            # --- 处理出题节点 (生成题目) ---
            if "examiner" in event:
                problem = event["examiner"]["generated_problem"]
                
                # 构造包含代码高亮的显示内容
                desc = f"**场景**: {problem.context_scenario}\n\n**题目**: {problem.question_text}"
                code_syntax = Syntax(problem.sympy_code, "python", theme="monokai", line_numbers=True)
                
                layout["当前状态/题目"].update(Panel(desc, title=f"生成题目 (尝试 {event['examiner']['iteration_count_test']})"))
                layout["验证结果"].update(Panel(code_syntax, title="SymPy 验证代码"))

            # --- 处理验证节点 ---
            if "verifier" in event:
                problem = event["verifier"]["generated_problem"]
                
                if problem.is_valid:
                    status_style = "bold green"
                    title = "✅ 验证通过"
                    body = f"答案: {problem.calculated_answer}\n反馈: {problem.validation_feedback}"
                    # 存储结果
                    result_path = os.path.join(Settings.OUTPUT_DIR, f"verified_problem.txt")
                    with open(result_path, "w", encoding="utf-8") as f:
                        f.write(f"题目: {problem.question_text}\n\n答案: {problem.calculated_answer}\n\n反馈: {problem.validation_feedback}\n")
                else:
                    status_style = "bold red"
                    title = "❌ 验证失败 - 正在重试..."
                    body = f"错误信息: {problem.validation_feedback}"
                
                layout["验证结果"].update(Panel(body, title=title, style=status_style))
                
                # 如果失败，UI 上会显示红框，随后 Graph 会循环回 examiner 节点
                if not problem.is_valid:
                    await asyncio.sleep(2) # 留出时间让用户看到错误信息
            
            if "critic" in event:
                feedback = event["critic"]["critique_feedback"]
                if feedback == "APPROVE":
                    layout["footer"].update(Panel("✅ 审查通过，开始渲染 PDF...", style="yellow"))
                    pdf_path = SlideRenderer.render(content, "math_lecture")
                    layout["footer"].update(Panel(f"PDF 已生成: {pdf_path}", style="bold green"))
                else:
                    layout["footer"].update(Panel("❌ 审查未通过，正在重新生成幻灯片内容...", style="bold red"))
                    await asyncio.sleep(2) # 留出时间让用户看到错误信息

        # --- 任务完成后的保活循环 ---
        # 此时 Graph 执行已结束，更新 Footer 提示用户
        layout["footer"].update(Panel("✅ 任务执行完毕。按 [bold red]Ctrl+C[/] 退出系统。", style="bold white on green"))
        
        while True:
            # 保持 Live 上下文不退出，每秒检查一次
            await asyncio.sleep(1)

if __name__ == "__main__":
    try:
        asyncio.run(run_app())
    except KeyboardInterrupt:
        print("\nExiting...")