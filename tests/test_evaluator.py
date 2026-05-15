"""
适应度评估器测试

覆盖:
    - 适应度计算正确性
    - S11 惩罚机制
    - 尺寸惩罚
    - 可行性判断
    - 适应度分解
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import numpy as np

from config_mod.settings import load_config, OptimizerConfig
from core.evaluator import MultiObjectiveEvaluator, SimulationResult
from core.encoder import PhysicalParams


@pytest.fixture(scope="module")
def config():
    """加载测试用配置."""
    config_path = Path(__file__).parent.parent / "config.yaml"
    if config_path.exists():
        return load_config(str(config_path))
    return OptimizerConfig()


@pytest.fixture(scope="module")
def evaluator(config):
    """创建评估器实例."""
    return MultiObjectiveEvaluator(config)


class TestFitnessCalculation:
    """适应度计算测试."""

    def test_high_gain_high_fitness(self, evaluator):
        """高增益应产生高适应度."""
        result = SimulationResult(
            s11_db=-20.0,
            gain_dbi=10.0,
            efficiency=90.0,
        )
        fitness = evaluator.evaluate(result)
        assert fitness > 5.0  # gain_weight * 10 + bonuses

    def test_low_gain_low_fitness(self, evaluator):
        """低增益应产生较低适应度."""
        result = SimulationResult(
            s11_db=-15.0,
            gain_dbi=3.0,
            efficiency=60.0,
        )
        fitness = evaluator.evaluate(result)
        good_result = evaluator.evaluate(SimulationResult(
            s11_db=-15.0, gain_dbi=8.0, efficiency=80.0,
        ))
        assert fitness < good_result

    def test_s11_penalty(self, evaluator):
        """S11 未达标应施加惩罚."""
        result_bad_s11 = SimulationResult(
            s11_db=-5.0,   # 远未达标 (-10dB 目标)
            gain_dbi=8.0,
            efficiency=85.0,
        )
        result_good_s11 = SimulationResult(
            s11_db=-25.0,  # 达标且有裕量
            gain_dbi=8.0,
            efficiency=85.0,
        )

        fit_bad = evaluator.evaluate(result_bad_s11)
        fit_good = evaluator.evaluate(result_good_s11)

        assert fit_bad < fit_good


class TestFeasibilityCheck:
    """可行性检查测试."""

    def test_feasible_solution(self, evaluator):
        """S11 <= -10dB 应为可行解."""
        result = SimulationResult(s11_db=-12.0)
        assert evaluator.is_feasible(result) is True

    def test_infeasible_solution(self, evaluator):
        """S11 > -10dB 应为不可行解."""
        result = SimulationResult(s11_db=-5.0)
        assert evaluator.is_feasible(result) is False

    def test_boundary_feasible(self, evaluator):
        """S11 == -10dB 应恰好可行."""
        result = SimulationResult(s11_db=-10.0)
        assert evaluator.is_feasible(result) is True


class TestFitnessBreakdown:
    """适应度分解测试."""

    def test_breakdown_keys(self, evaluator):
        """分解结果应包含所有预期键."""
        result = SimulationResult(gain_dbi=7.0, efficiency=80.0)
        physical = PhysicalParams(
            reflector_length=170.0, driven_length=155.0,
            director_lengths=[140.0, 135.0], element_spacing=[40.0, 33.0],
            element_width=4.0, ground_plane_length=240.0, ground_plane_width=150.0,
        )
        breakdown = evaluator.get_fitness_breakdown(result, physical)

        expected_keys = {"gain_reward", "s11_penalty", "s11_bonus",
                         "efficiency_bonus", "ftb_reward",
                         "size_penalty", "total"}
        for key in expected_keys:
            assert key in breakdown

    def test_breakdown_total_matches(self, evaluator):
        """分解各项之和应等于 evaluate() 返回值."""
        result = SimulationResult(
            s11_db=-18.0, gain_dbi=7.5, efficiency=82.0,
        )
        physical = PhysicalParams(
            reflector_length=172.0, driven_length=157.0,
            director_lengths=[141.0, 136.0], element_spacing=[41.0, 34.0],
            element_width=4.0, ground_plane_length=230.0, ground_plane_width=145.0,
        )

        direct_fit = evaluator.evaluate(result, physical)
        breakdown = evaluator.get_fitness_breakdown(result, physical)

        assert abs(direct_fit - breakdown["total"]) < 1e-6


class TestBatchEvaluation:
    """批量评估测试."""

    def test_batch_shape(self, evaluator):
        """批量输出形状应匹配输入数量."""
        results = [
            SimulationResult(gain_dbi=float(i), s11_db=-15.0)
            for i in range(5)
        ]
        fitnesses = evaluator.evaluate_batch(results)

        assert len(fitnesses) == 5
        assert isinstance(fitnesses, np.ndarray)


class TestSimulationResult:
    """SimulationResult 数据类测试."""

    def test_to_dict(self):
        """to_dict 应返回正确的键值."""
        result = SimulationResult(
            s11_db=-17.3, gain_dbi=6.8, efficiency=78.5,
        )
        d = result.to_dict()
        assert d["s11_db"] == -17.3
        assert d["gain_dbi"] == 6.8
        assert d["efficiency"] == 78.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
