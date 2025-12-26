# verifier.py
import multiprocessing
import traceback
from typing import Tuple, Any
import sympy
from sympy import symbols, Eq, solve, diophantine, factorial, binomial

class MathVerifier:
    
    @staticmethod
    def _execute_script(code_str: str, queue: multiprocessing.Queue):
        """
        在子进程中执行代码的沙箱环境。
        """
        try:
            # 定义允许使用的全局变量环境
            local_env = {
                "sympy": sympy,
                "symbols": symbols,
                "Eq": Eq,
                "solve": solve,
                "diophantine": diophantine,
                "factorial": factorial,
                "binomial": binomial,
                "result": None # 预期代码会将结果赋值给 result
            }
            
            # 执行代码
            exec(code_str, {}, local_env)
            
            # 获取结果
            result = local_env.get("result")
            queue.put(("success", result))
            
        except Exception:
            # 捕获所有运行时错误
            error_msg = traceback.format_exc()
            queue.put(("error", error_msg))

    @staticmethod
    def verify(code_str: str, timeout: int = 5) -> Tuple[bool, str, Any]:
        """
        执行生成的 SymPy 代码并验证结果。
        
        Returns:
            (is_valid, message, execution_result)
        """
        queue = multiprocessing.Queue()
        
        # 使用多进程运行以防止死循环，并提供超时控制
        p = multiprocessing.Process(target=MathVerifier._execute_script, args=(code_str, queue))
        p.start()
        p.join(timeout)
        
        if p.is_alive():
            p.terminate()
            return False, "Code execution timed out (limit: 5s).", None
            
        if queue.empty():
            return False, "No result returned from process.", None
            
        status, payload = queue.get()
        
        if status == "error":
            # 返回错误堆栈，供 Agent 进行自我修复
            return False, f"Runtime Error:\n{payload}", None
        
        result = payload
        
        # --- 组合数学特定的逻辑检查 ---
        if result is None:
            return False, "Code executed but variable 'result' was not defined.", None
            
        # 检查结果类型：计数问题通常应为整数
        # SymPy 的整数类型可能也是 sympy.core.numbers.Integer
        try:
            num_res = float(result)
            if not num_res.is_integer():
                return False, f"Logical Error: Calculated result {result} is not an integer.", result
            if num_res < 0:
                return False, f"Logical Error: Calculated result {result} is negative.", result
        except (TypeError, ValueError):
            pass # 结果可能是表达式，暂不强制检查
            
        return True, "Verification Passed.", result