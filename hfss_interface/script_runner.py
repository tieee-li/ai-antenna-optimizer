"""
HFSS 仿真接口 - 脚本运行器

包含 HFSS COM 接口和代理模型两种仿真后端。
详细实现见 __init__.py (为简化导入路径，主逻辑集中在 __init__.py)
"""

from hfss_interface import (
    BaseSimulator,
    ProxySimulator,
    HFSSScriptRunner,
)

__all__ = ["BaseSimulator", "ProxySimulator", "HFSSScriptRunner"]
