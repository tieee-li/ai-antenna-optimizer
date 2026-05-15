"""
配置管理模块 - 类型安全配置解析

从 config.yaml 加载所有参数，基于 dataclass 提供 IDE 友好的属性访问。
详细实现见 __init__.py (主逻辑集中在 __init__.py)
"""

from config_mod import (
    OptimizerConfig,
    load_config,
    FrequencyConfig,
    SubstrateConfig,
    AntennaParamBounds,
    FitnessWeights,
    HFSSConfig,
    LoggingConfig,
    OutputConfig,
)

__all__ = [
    "OptimizerConfig", "load_config",
    "FrequencyConfig", "SubstrateConfig", "AntennaParamBounds",
    "FitnessWeights", "HFSSConfig", "LoggingConfig", "OutputConfig",
]
