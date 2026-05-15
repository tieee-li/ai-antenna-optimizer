"""
core 包 - AI 天线优化核心模块

包含:
    - optimizer: PSO/GA/贝叶斯优化引擎
    - encoder: 天线参数编解码器
    - evaluator: 多目标适应度评估
"""

from core.encoder import AntennaEncoder, EncodedParams, PhysicalParams
from core.optimizer import (
    BaseOptimizer, PSOOptimizer, GeneticOptimizer, BayesianOptimizer,
)
from core.evaluator import MultiObjectiveEvaluator

__all__ = [
    "AntennaEncoder", "EncodedParams", "PhysicalParams",
    "BaseOptimizer", "PSOOptimizer", "GeneticOptimizer", "BayesianOptimizer",
    "MultiObjectiveEvaluator",
]
