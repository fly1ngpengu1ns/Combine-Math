# 🧮 ComboMath-AI: 基于 RAG 与多智能体的组合数学教学系统
ComboMath-AI 是一个探索性的智能教学辅助系统，旨在解决大语言模型（LLM）在数学教育场景中常见的“幻觉”与逻辑错误问题。

本项目结合了 **RAG（检索增强生成）**、**Multi-Agent（多智能体编排）** 以及 **神经符号 AI（Neural-Symbolic AI）** 技术，能够从非结构化的数学教材中提取知识，自动生成逻辑严密的教学课件与变式习题。

## ✨ 核心特性
- 📚 **高保真文档解析 (Data Layer)**
  - 集成 OpenDataLab 的 **MinerU** 引擎，精准识别 PDF 中的复杂数学公式（LaTeX）与文档层级结构，拒绝乱码。
  - 采用语义分块与 **RRF (Reciprocal Rank Fusion)** 混合检索算法，构建高质量向量知识库。
- 🤖 **神经-符号双脑协作 (Logic Layer)**
  - **LLM (神经大脑)**：负责自然语言理解、创意生成与场景构建。
  - **SymPy (符号大脑)**：负责逻辑验证与数值计算。
  - 独创的 **Verifier Agent** 机制，构建 Python 沙箱自动运行生成的代码，对数学题目进行“逻辑验算”，大幅降低幻觉率。
- 🔄 **LangGraph 智能体编排**
  - 定义了 Lecturer（讲师）、Critic（审查员）、Examiner（助教）、Verifier（验证者）四种角色。
  - 实现了基于图（Graph）的循环工作流：`生成 -> 审查 -> 修正 -> 验证 -> 修正`，确保输出质量。
- 🖥️ **沉浸式终端交互 (Interaction Layer)**
  - 基于 **Rich** 库构建的 TUI（终端用户界面），实时展示智能体的思维链（Chain of Thought）与多轮对话过程。
  - 支持实时渲染 Markdown 课件预览。

## 🛠️ 技术栈
- **核心框架**: [LangChain](https://www.langchain.com/) / [LangGraph](https://python.langchain.com/docs/langgraph)
- **文档解析**: [MinerU (Magic-PDF)](https://github.com/opendatalab/MinerU)
- **向量数据库**: ChromaDB
- **Embedding**: Qwen/Qwen3-Embedding-4B ([MTEB 排行榜](https://huggingface.co/spaces/mteb/leaderboard)第五名)
- **LLM**: 兼容 OpenAI 格式接口 (默认为 GPT-5.1)
- **符号计算**: SymPy
- **UI/交互**: Python Rich

## 📂 项目结构
```shell
ComboMath-AI/
├── DataLayer/               # 数据处理层
│   ├── chroma_db.py/        # 存储ChromaDB 向量库
│   ├── knowledge_base/      # 生成的知识库文件夹
│   ├── references/          # 参考教材 PDF 存放目录
│   ├── MinerU.py            # PDF 解析与公式提取封装
│   ├── ingestion.py         # 向量库构建与索引脚本
│   ├── EnsembleRetriever.py # 混合检索策略 (BM25 + Vector)
│   └── bm25_index.pkl       # 生成的 BM25 索引文件
├── LogicLayer/              # 逻辑控制层
│   ├── output_materials/    # 生成的课件和习题
│   ├── logic_graph.py       # LangGraph 状态图定义与 Agent 编排
│   ├── verifier.py          # 代码沙箱与 SymPy 验证逻辑
│   └── renderer.py          # Markdown/Slide 渲染器
├── prompt/                  # 提示词工程
│   ├── teacher.txt          # 讲师 Agent Prompt
│   ├── assistant.txt        # 助教/出题 Agent Prompt
│   └── critic.txt           # 审查员 Agent Prompt
├── main.py                  # 系统主入口 (TUI启动)
├── config.py                # 全局配置文件
└── requirements.txt         # 依赖列表
```

## 🚀 快速开始
**1. 环境准备**

推荐使用 Python 3.10+ 版本。由于 MinerU 依赖较多视觉库，建议创建独立的虚拟环境。
```bash
# 创建并激活虚拟环境
conda create --name combomath python=3.10 --file requirements.txt
conda activate combomath
```
注意: MinerU 的安装可能需要额外的系统依赖（如 CUDA 等），请参考 [MinerU 官方文档](https://github.com/opendatalab/MinerU) 进行配置。

**2. 配置 API Key**

在 `config.py` 中配置你的 LLM API Key 和相关路径
```bash
# config.py
LLM_API_KEY = "sk-xxxxxxxx"
LLM_BASE_URL = "https://api.your-llm-provider.com/v1"
EMBEDDING_MODEL_PATH = "local/path/to/embedding/model" 
```

**3. 数据导入 (Ingestion)**

将你的组合数学教材（PDF格式）放入 `DataLayer/references` 目录，然后运行解析脚本构建索引：
```bash
python DataLayer/ingestion.py --file_path data/textbook.pdf
```
此过程会调用 MinerU 进行 OCR 解析，并在本地生成的 ChromaDB 数据库。

**4. 启动系统**

运行主程序进入交互界面：
```bash
python main.py
```
在终端中输入你的指令，例如：

    "请解释一下鸽巢原理，并出一道关于任务分配的变式练习题。"

## 🧠 **工作流示意**
系统运行时的 Agent 状态流转如下：
1. **Retrieve**: 根据用户 Query 检索知识库。
2. **Lecturer**: 生成初步的讲解内容（Markdown）。
3. **Critic**: 检查讲解内容的准确性。如果不通过，回退到 Lecturer 重写。
4. **Examiner**: 基于讲解内容，生成一道练习题及对应的 SymPy 验证代码（Python）。
5. **Verifier**: 在沙箱中执行代码。
    - *Pass*: 输出最终题目。
    - *Fail* (如结果为负数或报错): 将错误堆栈返回给 Examiner，触发自我修正过程。

## 🤝 **贡献指南**

欢迎提交 Issue 和 Pull Request！如果你有关于新的数学验证规则或更好的 Prompt 策略，请务必分享。