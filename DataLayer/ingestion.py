# ingestion.py
import os
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/data1/wuyx/.cache/huggingface"
os.environ["SENTENCE_TRANSFORMERS_HOME"] = "/data1/wuyx/.cache/huggingface/hub"

import torch
import pickle
from typing import List
from pathlib import Path
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

os.chdir(os.path.dirname(os.path.abspath(__file__)))

sys.path.append("./")
from EnsembleRetriever import EnsembleRetriever
sys.path.append("../")
from config import Settings
from MinerU import parse_doc, guess_suffix_by_path

def parse_pdf(pdf_dir: str) -> str:
    """
    调用 MinerU (mineru) CLI 解析 PDF。
    返回解析后的输出目录路径。
    """
    if not os.path.exists(pdf_dir):
        raise FileNotFoundError(f"文件夹不存在: {pdf_dir}")

    pdf_suffixes = ["pdf"]
    image_suffixes = ["png", "jpeg", "jp2", "webp", "gif", "bmp", "jpg"]

    doc_path_list = []
    for doc_path in Path(pdf_dir).glob('*'):
        if guess_suffix_by_path(doc_path) in pdf_suffixes + image_suffixes:
            doc_path_list.append(doc_path)

    print(f"Running MinerU extraction on {pdf_dir}...")
    
    output_dir = Settings.KNOWLEDGE_BASE_DIR
    parse_doc(doc_path_list, output_dir, backend="vlm-transformers")

    # 返回生成的文件夹路径，MinerU 通常会创建一个与文件名同名的子文件夹
    return output_dir

class KnowledgeBaseManager:
    def __init__(self):
        # 初始化嵌入模型
        self.embeddings = HuggingFaceEmbeddings(
            model_name='Qwen/Qwen3-Embedding-4B',
            model_kwargs={"trust_remote_code":True, 'device':'cuda'}, 
            query_encode_kwargs={'batch_size':Settings.BATCH_SIZE, 'prompt':'Instruct: Given a Combinatorial Mathematics search query, retrieve relevant passages that answer the query.\nQuery: '},
        )
        # 初始化向量数据库 (Chroma)
        self.vector_store = Chroma(
            collection_name="combinatorics_kb",
            embedding_function=self.embeddings,
            persist_directory=Settings.VECTOR_DB_PATH
        )
        self.bm25_retriever = None
        try:
            with open(os.path.join(Settings.DATA_DIR, "bm25_index.pkl"), "rb") as f:
                self.bm25_retriever = pickle.load(f)
                print("BM25 index loaded from disk.")
        except FileNotFoundError:
            print("No existing BM25 index found. It will be built during indexing.")
        self._cached_docs = []  # 用于 BM25 的文档缓存

    def load_and_chunk(self, parse_dir: str) -> List:
        """
        加载 Markdown 文件并执行基于标题的语义分块。
        """
        md_files = []
        # 寻找生成的.md 文件
        for root, _, files in os.walk(parse_dir):
            for file in files:
                if file.endswith(".md"):
                    md_files.append(os.path.join(root, file))
                    break
        
        if not md_files:
            print(f"Warning: No Markdown file found in {parse_dir}")
            return

        documents = []
        for md_file in md_files:
            with open(md_file, 'r', encoding='utf-8') as f:
                content = f.read()

            # --- 语义分块策略 ---
            # 简单策略：按标题 (#) 切分
            # 这保证了定理、定义通常保留在同一块中
            chunks = content.split("\n# ")
            
            for chunk in chunks:
                if not chunk.strip():
                    continue
                
                # 补全被切掉的标题标记
                full_text = "#" + chunk if not chunk.startswith("#") else chunk
                
                # 提取第一行作为元数据标题
                title = full_text.split('\n')[0].replace("#", "").strip()
                
                doc = Document(
                    page_content=full_text,
                    metadata={"source": md_file, "section": title}
                )
                documents.append(doc)
            
        return documents

    def index_documents(self, documents: List):
        """将文档存入向量数据库"""
        if not documents:
            return
        print("Caching documents for BM25 index...")
        self._cached_docs.extend(documents)
        with open(os.path.join(Settings.DATA_DIR, "bm25_index.pkl"), "wb") as f:
            pickle.dump(BM25Retriever.from_documents(self._cached_docs), f)
        print("BM25 index saved to disk.")
        
        print(f"Indexing {len(documents)} documents into ChromaDB...")
        batch = Settings.BATCH_SIZE
        if len(documents) <= batch:
            self.vector_store.add_documents(documents)
        else:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            ) as progress:
                task = progress.add_task("Indexing documents...", total=len(documents))
                for i in range(0, len(documents), batch):
                    torch.cuda.empty_cache()
                    torch.cuda.empty_cache()
                    torch.cuda.empty_cache()
                    torch.cuda.empty_cache()
                    torch.cuda.empty_cache()
                    
                    self.vector_store.add_documents(documents[i:i+batch])
                    progress.update(task, advance=len(documents[i:i+batch]))

    def get_hybrid_retriever(self, k: int = 3, weights: List[float] = [0.4, 0.6]) -> EnsembleRetriever | Chroma:
        """
        构建混合检索器 (Hybrid Search): Vector + BM25
        """
        # 1. 向量检索器
        vector_retriever = self.vector_store.as_retriever(search_kwargs={"k": k})
        
        # 2. 关键词检索器 (BM25)
        if not self.bm25_retriever:
            print("Warning: BM25 index is empty. Searching only with Vector.")
            return vector_retriever

        bm25_retriever = self.bm25_retriever
        bm25_retriever.k = k

        # 3. 混合检索 (RRF融合)
        ensemble_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever],
            weights=weights # 向量检索权重略高
        )
        return ensemble_retriever

    def retrieve(self, query: str, k: int = 5) -> List[str]:
        """检索最相关的上下文"""
        retriever = self.get_hybrid_retriever(k)
        docs = retriever.invoke(query)
        return [d.page_content for d in docs[:k]]

def build_knowledge_base():
    """构建知识库的完整流程"""
    output_dir = parse_pdf(Settings.INPUT_DIR)
    # exit(0)
    kb = KnowledgeBaseManager()
    docs = kb.load_and_chunk(Settings.KNOWLEDGE_BASE_DIR)
    kb.index_documents(docs)

if __name__ == "__main__":
    # build_knowledge_base()
    kb = KnowledgeBaseManager()
    docs = kb.load_and_chunk(Settings.KNOWLEDGE_BASE_DIR)
    with open(os.path.join(Settings.DATA_DIR, "bm25_index.pkl"), "wb") as f:
        pickle.dump(BM25Retriever.from_documents(docs), f)