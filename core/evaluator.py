"""
多目标适应度评估器 (Multi-Objective Fitness Evaluator)

功能：
  - 将仿真结果 (S11、增益、效率等) 转换为单一适应度分数
  - 支持加权多目标：增益最大化 + S11 惩罚 + 尺寸约束
  - 可配置权重系数

适应度公式:
    fitness = w_gain * gain(dBi)
              - w_s11 * penalty(S11 < S11_target)
              - w_size * penalty(area > max_area)
              + w_eff * efficiency(%)
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Dict, Any, Optional

from config_mod.settings import OptimizerConfig


@dataclass
class SimulationResult:
    """HFSS/代理模型输出的仿真结果.

    Attributes:
        s11_db: 中心频率处回波损耗 (dB), 负值
        gain_dbi: 峰值增益 (dBi)
        efficiency: 辐射效率 (%)
        bandwidth_hz: -10dB 带宽 (Hz)
        beamwidth_deg: 主瓣宽度 (度)
        front_to_back: 前后比 (dB)
        frequency: 仿真中心频率 (Hz)
    """
    s11_db: float = -10.0
    gain_dbi: float = 5.0
    efficiency: float = 70.0
    bandwidth_hz: float = 40e6
    beamwidth_deg: float = 70.0
    front_to_back: float = 10.0
    frequency: float = 900e6

    def to_dict(self) -> Dict[str, Any]:
        return {
            "s11_db": round(self.s11_db, 3),
            "gain_dbi": round(self.gain_dbi, 3),
            "efficiency": round(self.efficiency, 2),
            "bandwidth_mhz": round(self.bandwidth_hz / 1e6, 2),
            "beamwidth_deg": round(self.beamwidth_deg, 2),
            "front_to_back": round(self.front_to_back, 2),
        }


class MultiObjectiveEvaluator:
    """多目标适应度评估器.

    将多维天线性能指标映射为单一标量适应度。
    设计为可扩展：新增指标只需添加对应的惩罚/奖励项。

    Args:
        config: 全局配置对象，包含权重和阈值设置
    """

    def __init__(self, config: OptimizerConfig):
        self.config = config
        self.weights = config.fitness_weights
        # 面积上限 (mm²): 接地板最大尺寸乘积
        gp = config.antenna_params
        self.max_area = (
            gp.ground_plane_length_max * gp.ground_plane_width_max
        )

    def evaluate(
        self,
        result: SimulationResult,
        physical=None,
    ) -> float:
        """计算综合适应度分数.

        Args:
            result: 仿真结果对象
            physical: 物理参数对象（用于尺寸惩罚评估）

        Returns:
            适应度分数 (越高越好)
        """
        fitness = 0.0

        # --- 增益奖励 (核心目标) ---
        fitness += self.weights.gain * result.gain_dbi

        # --- S11 惩罚 ---
        if result.s11_db > self.weights.target_s11_db:
            # S11 未达标时施加惩罚
            violation = result.s11_db - self.weights.target_s11_db
            penalty = self.weights.s11_penalty * (violation ** 2)
            fitness -= penalty
        else:
            # S11 达标时给予小幅奖励
            bonus = abs(result.s11_db - self.weights.target_s11_db) * 0.1
            fitness += bonus

        # --- 尺寸超限惩罚 ---
        if physical is not None:
            area = physical.total_size_mm2
            if area > self.max_area * 0.9:  # 超过90%合理范围开始惩罚
                excess_ratio = (area - self.max_area * 0.9) / (self.max_area * 0.1)
                fitness -= self.weights.size_penalty * (excess_ratio ** 2)

        # --- 效率奖励 ---
        fitness += self.weights.efficiency_bonus * (result.efficiency / 100.0)

        # --- 方向性奖励 (前后比) ---
        if result.front_to_back > 12.0:
            fitness += (result.front_to_back - 12.0) * 0.05

        return fitness

    def evaluate_batch(
        self,
        results: list[SimulationResult],
        physical_list: Optional[list] = None,
    ) -> np.ndarray:
        """批量评估多个结果.

        Args:
            results: 仿真结果列表
            physical_list: 对应的物理参数列表（可选）

        Returns:
            适应度数组
        """
        fitnesses = np.zeros(len(results))
        phys = physical_list or [None] * len(results)

        for i, (result, p) in enumerate(zip(results, phys)):
            fitnesses[i] = self.evaluate(result, p)

        return fitnesses

    def is_feasible(self, result: SimulationResult) -> bool:
        """检查解是否满足硬约束条件.

        当前硬约束:
          - S11 <= -10 dB (在目标频段内)

        Args:
            result: 仿真结果

        Returns:
            True 表示可行解
        """
        return result.s11_db <= self.weights.target_s11_db

    def get_fitness_breakdown(
        self,
        result: SimulationResult,
        physical=None,
    ) -> Dict[str, float]:
        """返回各项适应度的详细分解 (用于调试).

        Returns:
            各项贡献值的字典
        """
        breakdown: Dict[str, float] = {}
        breakdown["gain_reward"] = self.weights.gain * result.gain_dbi

        if result.s11_db > self.weights.target_s11_db:
            violation = result.s11_db - self.weights.target_s11_db
            breakdown["s11_penalty"] = -self.weights.s11_penalty * (violation ** 2)
        else:
            breakdown["s11_bonus"] = abs(result.s11_db - self.weights.target_s11_db) * 0.1

        breakdown["efficiency_bonus"] = (
            self.weights.efficiency_bonus * (result.efficiency / 100.0)
        )

        if result.front_to_back > 12.0:
            breakdown["ftb_reward"] = (result.front_to_back - 12.0) * 0.05
        else:
            breakdown["ftb_reward"] = 0.0

        if physical is not None:
            area = physical.total_size_mm2
            if area > self.max_area * 0.9:
                excess_ratio = (area - self.max_area * 0.9) / (self.max_area * 0.1)
                breakdown["size_penalty"] = (
                    -self.weights.size_penalty * (excess_ratio ** 2)
                )
            else:
                breakdown["size_penalty"] = 0.0

        breakdown["total"] = sum(breakdown.values())
        return breakdown
