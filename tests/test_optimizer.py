"""
测试套件 - 优化器单元测试

覆盖:
    - PSO/GA/Bayesian 优化器基本功能
    - 收敛行为验证
    - 参数边界检查
"""

import sys
import os
from pathlib import Path
import numpy as np

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from config_mod.settings import load_config, OptimizerConfig


class TestPSOOptimizer:
    """PSO 优化器测试."""

    def setup_method(self):
        """每个测试方法前的初始化."""
        config_path = Path(__file__).parent.parent / "config.yaml"
        if config_path.exists():
            self.config = load_config(str(config_path))
        else:
            self.config = OptimizerConfig()

    def test_pso_initializes(self):
        """PSO 优化器应能正常初始化."""
        from core.optimizer import PSOOptimizer
        opt = PSOOptimizer(self.config)
        assert opt is not None
        assert opt.pso_config.w_inertia > 0
        assert opt.pso_config.c1_cognitive > 0

    def test_pso_adaptive_inertia(self):
        """惯性权重应随代数递减."""
        from core.optimizer import PSOOptimizer
        opt = PSOOptimizer(self.config)

        w_start = opt._adaptive_inertia(0, 50)
        w_mid = opt._adaptive_inertia(25, 50)
        w_end = opt._adaptive_inertia(49, 50)

        assert w_start >= w_mid >= w_end
        assert w_end < w_start

    def test_optimization_produces_result(self):
        """完整 PSO 运行应返回最优参数和有效历史."""
        from core.optimizer import PSOOptimizer
        from core.encoder import AntennaEncoder
        from core.evaluator import MultiObjectiveEvaluator, SimulationResult
        from hfss_interface import ProxySimulator

        encoder = AntennaEncoder(self.config)
        evaluator = MultiObjectiveEvaluator(self.config)
        simulator = ProxySimulator(self.config)

        # 使用小规模快速测试
        original_pop = self.config.optimizer.population_size
        original_gen = self.config.optimizer.max_generations
        self.config.optimizer.population_size = 8
        self.config.optimizer.max_generations = 5

        opt = PSOOptimizer(self.config)
        best_params, history = opt.optimize(encoder, evaluator, simulator)

        # 恢复原配置
        self.config.optimizer.population_size = original_pop
        self.config.optimizer.max_generations = original_gen

        assert best_params is not None
        assert len(best_params) == encoder.dimension
        assert len(history.best_fitness) > 0
        assert history.elapsed_time_sec >= 0


class TestGeneticOptimizer:
    """GA 遗传算法测试."""

    def test_ga_tournament_selection(self):
        """锦标赛选择应返回有效索引."""
        from core.optimizer import GeneticOptimizer
        rng = np.random.default_rng(42)

        config = OptimizerConfig()
        ga = GeneticOptimizer(config)

        pop = np.random.rand(10, 3)
        fits = np.random.randn(10)

        idx = ga._tournament_select(pop, fits, 3, rng)
        assert 0 <= idx < 10

    def test_ga_sbx_crossover(self):
        """SBX 交叉应生成不同子代."""
        from core.optimizer import GeneticOptimizer
        rng = np.random.default_rng(42)

        config = OptimizerConfig()
        ga = GeneticOptimizer(config)

        parent_a = np.array([0.2, 0.5, 0.8])
        parent_b = np.array([0.7, 0.3, 0.1])

        child1, child2 = ga._sbx_crossover(parent_a, parent_b, 15.0, rng)

        assert child1.shape == (3,)
        assert child2.shape == (3,)
        # 子代应在 [0,1] 范围内 (大致)
        assert all(0 <= c <= 1 for c in child1)


class TestBayesianOptimizer:
    """贝叶斯优化器测试."""

    def test_bayesian_imports(self):
        """贝叶斯优化依赖检查."""
        try:
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import Matern
            assert True
        except ImportError:
            pytest.skip("scikit-learn 未安装，跳过贝叶斯优化测试")


class TestConvergence:
    """收敛检测测试."""

    def test_convergence_detection(self):
        """连续无改善时应触发收敛."""
        from core.optimizer import BaseOptimizer, OptimizationHistory

        class DummyOpt(BaseOptimizer):
            pass

        config = OptimizerConfig()
        opt = DummyOpt(config)
        opt.history.generation_best = [-5.0] * (config.optimizer.convergence.patience + 1)

        assert opt._check_convergence(config.optimizer.convergence.patience) is True

    def test_no_convergence_when_improving(self):
        """持续改善时不应触发收敛."""
        from core.optimizer import BaseOptimizer

        class DummyOpt(BaseOptimizer):
            pass

        config = OptimizerConfig()
        opt = DummyOpt(config)
        opt.history.generation_best = list(range(-10, 0))  # 持续改善

        assert opt._check_convergence(5) is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
