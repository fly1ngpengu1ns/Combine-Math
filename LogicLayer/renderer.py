import os
import sys
import subprocess
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from config import Settings

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

class SlideRenderer:
    @staticmethod
    def execute_plot_code(code_str: str, filename: str) -> str:
        """
        执行 Matplotlib 代码并保存图片。
        返回图片文件路径。
        """
        # 1. 安全沙箱环境
        local_env = {"plt": plt}
        
        # 2. 注入保存逻辑：我们不让LLM自己写savefig，而是要在最后强制保存
        # 简单的做法是执行代码，然后我们在外部保存当前的 figure
        try:
            exec(code_str, {}, local_env)
            
            # 保存图片
            output_path = os.path.join(Settings.IMAGES_DIR, f"{filename}.png")
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close() # 释放内存
            return output_path
        except Exception as e:
            print(f"Plot generation failed: {e}")
            return ""
        
    @staticmethod
    def render(markdown_content: str, filename: str = "lecture") -> str:
        """Markdown 转 PDF (Marp)"""
        if not markdown_content.startswith("---"):
            header = """---
marp: true
theme: default
paginate: true
backgroundColor: #f0f0f0
backgroundImage: url('https://marp.app/assets/hero-background.svg')
style: |
  section {
    background-image: linear-gradient(to bottom right, #ffffff, #e6e9f0);
    font-size: 30px;
  }
  h1 { color: #2c3e50; border-bottom: 2px solid #3498db; }
---

"""
            markdown_content = header + markdown_content

        md_path = os.path.join(Settings.OUTPUT_DIR, f"{filename}.md")
        pdf_path = os.path.join(Settings.OUTPUT_DIR, f"{filename}.pdf")
        
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(markdown_content)
            
        cmd = ["marp", md_path, "--pdf", "-o", pdf_path, "--allow-local-files"]
        
        # 服务器防报错环境
        env = os.environ.copy()
        env["PUPPETEER_ARGS"] = "--no-sandbox --disable-setuid-sandbox"
        
        try:
            print(f"Rendering slides to {pdf_path}...")
            subprocess.run(cmd, check=True, capture_output=True, env=env)
            return pdf_path
        except FileNotFoundError:
            return "Error: Marp CLI not found."
        except subprocess.CalledProcessError as e:
            return f"Marp conversion failed: {e.stderr.decode()}"

if __name__ == "__main__":
    # 动态拼接路径：LogicLayer/output_materials/pigeonhole.md
    sample_md = os.path.join(current_dir, "output_materials", "math_lecture.md")
    output_pdf = os.path.join(current_dir, "output_materials", "math_lecture.pdf")
    
    # 检查文件是否存在
    if not os.path.exists(sample_md):
        print(f"❌ 找不到文件: {sample_md}")
        sys.exit(1)

    cmd = ["marp", sample_md, "--pdf", "-o", output_pdf, "--allow-local-files"]
        
    print(f"Rendering slides to {output_pdf}...")
    
    # 服务器防报错环境
    server_env = os.environ.copy()
    server_env["PUPPETEER_ARGS"] = "--no-sandbox --disable-setuid-sandbox"

    try:
        subprocess.run(cmd, check=True, capture_output=True, env=server_env)
        print("✅ 运行成功！")
    except Exception as e:
        print(f"❌ 运行出错: {e}")
        if hasattr(e, 'stderr'):
            print(e.stderr.decode())