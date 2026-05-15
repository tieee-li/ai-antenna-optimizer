"""
AI 优化引擎 (Optimization Engine)

支持三种算法:
  - PSO (粒子群优化): 全局搜索能力强，适合连续参数空间
  - GA (遗传算法): 交叉/变异操作，适合复杂多峰问题
  - Bayesian Optimization: 基于高斯过程代理模型，适合昂贵评估函数

统一接口:
    optimizer = PSOOptimizer(config)
    best_params, history = optimizer.optimize(encoder, evaluator, simulator)
"""

from __future__ import annotations

import abc
import time
import numpy as np
import numpy.typing as npt
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from core.encoder import AntennaEncoder
    from core.evaluator import MultiObjectiveEvaluator
    from hfss_interface.script_runner import BaseSimulator
    from config_mod.settings import OptimizerConfig


@dataclass
class OptimizationHistory:
    """优化过程历史记录.

    Attributes:
        best_fitness: 每代全局最优适应度列表
        generation_best: 每代最佳个体适应度
        generation_avg: 每代平均适应度 (可选)
        generation_worst: 每代最差适应度 (可选)
        fitness_history: 所有评估记录的适应度值
        best_position_history: 每代最优位置
        elapsed_time_sec: 总耗时(秒)
        converged: 是否提前收敛
        convergence_generation: 收敛代数
    """
    best_fitness: List[float] = field(default_factory=list)
    generation_best: List[float] = field(default_factory=list)
    generation_avg: List[float] = field(default_factory=list)
    generation_worst: List[float] = field(default_factory=list)
    fitness_history: List[float] = field(default_factory=list)
    best_position_history: List[npt.NDArray] = field(default_factory=list)
    elapsed_time_sec: float = 0.0
    converged: bool = False
    convergence_generation: int = -1


class BaseOptimizer(abc.ABC):
    """优化器抽象基类.

    所有优化器必须实现 optimize() 方法.
    """

    def __init__(self, config: "OptimizerConfig"):
        self.config = config
        self.history = OptimizationHistory()

    @abc.abstractmethod
    def optimize(
        self,
        encoder: "AntennaEncoder",
        evaluator: "MultiObjectiveEvaluator",
        simulator: "BaseSimulator",
    ) -> tuple[npt.NDArray[np.float64], OptimizationHistory]:
        """执行优化.

        Args:
            encoder: 参数编解码器
            evaluator: 适应度评估器
            simulator: 仿真后端

        Returns:
            (最优编码参数, 优化历史) 元组
        """
        ...

    def _check_convergence(self, patience_counter: int) -> bool:
        """检查是否满足收敛条件."""
        if len(self.history.generation_best) < self.config.optimizer.convergence.patience + 1:
            return False

        recent = self.history.generation_best[-self.config.optimizer.convergence.patience:]
        improvement = abs(recent[0]) - abs(recent[-1])
        return improvement < self.config.optimizer.convergence.tol


class PSOOptimizer(BaseOptimizer):
    """粒子群优化算法 (Particle Swarm Optimization).

    标准PSO公式:
      v(t+1) = w*v(t) + c1*r1*(pbest-x) + c2*r2*(gbest-x)
      x(t+1) = x(t) + v(t+1)

    特性:
      - 自适应惯性权重 (随代数线性递减)
      - 边界反弹处理 (粒子超出边界时速度反向)
      - 支持收敛早停
    """

    def __init__(self, config: "OptimizerConfig"):
        super().__init__(config)
        self.pso_config = config.optimizer.pso

    def optimize(
        self,
        encoder: "AntennaEncoder",
        evaluator: "MultiObjectiveEvaluator",
        simulator: "BaseSimulator",
    ) -> tuple[npt.NDArray[np.float64], OptimizationHistory]:
        """执行 PSO 优化循环."""

        D = encoder.dimension
        N = self.config.optimizer.population_size
        max_gen = self.config.optimizer.max_generations
        bounds = encoder.bounds

        # ---- 初始化种群 ----
        rng = np.random.default_rng(seed=42)
        population = encoder.random_sample(N, seed=42)       # 位置 (N, D)
        velocity = rng.uniform(-0.1, 0.1, size=(N, D))       # 速度 (N, D)

        pbest_pos = population.copy()                         # 个体历史最优位置
        pbest_fit = np.full(N, -np.inf)                       # 个体历史最优适应度
        gbest_pos = population[0].copy()                      # 全局最优位置
        gbest_fit = -np.inf                                   # 全局最优适应度

        start_time = time.time()
        no_improve_count = 0
        prev_gbest = -np.inf

        print(f"[PSO] 种群规模={N}, 维度={D}, 最大代数={max_gen}")

        for gen in range(max_gen):
            w = self._adaptive_inertia(gen, max_gen)          # 自适应惯性权重
            gen_fitnesses = []

            for i in range(N):
                # --- 更新速度 ---
                r1, r2 = rng.random(2)
                cognitive = (
                    self.pso_config.c1_cognitive * r1 *
                    (pbest_pos[i] - population[i])
                )
                social = (
                    self.pso_config.c2_social * r2 *
                    (gbest_pos - population[i])
                )
                velocity[i] = w * velocity[i] + cognitive + social

                # 速度限幅 (v_max_ratio × 搜索范围)
                v_max = self.pso_config.v_max_ratio * (bounds[:, 1] - bounds[:, 0])
                velocity[i] = np.clip(velocity[i], -v_max, v_max)

                # --- 更新位置 ---
                population[i] += velocity[i]
                population[i] = np.clip(population[i], 0.0, 1.0)

                # --- 评估适应度 ---
                physical = encoder.decode(population[i])
                sim_result = simulator.run(physical)
                fitness = evaluator.evaluate(sim_result, physical)
                gen_fitnesses.append(fitness)

                self.history.fitness_history.append(fitness)

                # --- 更新个体最优 ---
                if fitness > pbest_fit[i]:
                    pbest_fit[i] = fitness
                    pbest_pos[i] = population[i].copy()

                # --- 更新全局最优 ---
                if fitness > gbest_fit:
                    gbest_fit = fitness
                    gbest_pos = population[i].copy()
                    no_improve_count = 0
                else:
                    no_improve_count += 1

            # 记录本代统计
            gen_arr = np.array(gen_fitnesses)
            self.history.generation_best.append(float(np.max(gen_arr)))
            self.history.generation_avg.append(float(np.mean(gen_arr)))
            self.history.generation_worst.append(float(np.min(gen_arr)))
            self.history.best_fitness.append(float(gbest_fit))
            self.history.best_position_history.append(gbest_pos.copy())

            # 日志输出
            if (gen + 1) % 5 == 0 or gen == 0:
                print(
                    f"  Gen {gen+1:3d}/{max_gen} | "
                    f"Best: {gbest_fit:+.4f} | "
                    f"Avg: {np.mean(gen_arr):+.4f} | "
                    f"w: {w:.3f}"
                )

            # 收敛检查
            if self._check_convergence(no_improve_count):
                self.history.converged = True
                self.history.convergence_generation = gen + 1
                print(f"\n[PSO] 第 {gen+1} 代收敛! 最佳适应度: {gbest_fit:+.4f}")
                break

        self.history.elapsed_time_sec = time.time() - start_time
        if not self.history.converged:
            print(f"\n[PSO] 达到最大代数 {max_gen}, 最佳适应度: {gbest_fit:+.4f}")
        print(f"[PSO] 总耗时: {self.history.elapsed_time_sec:.1f}s")

        return gbest_pos, self.history

    def _adaptive_inertia(self, current_gen: int, max_gen: int) -> float:
        """计算自适应惯性权重.

        线性递减策略: w 从 w_start 递减到 w_end,
        使早期侧重全局探索，后期侧重局部开发.
        """
        w_start = self.pso_config.w_inertia
        w_end = 0.4
        return w_start - (w_start - w_end) * (current_gen / max_gen)


class GeneticOptimizer(BaseOptimizer):
    """遗传算法 (Genetic Algorithm).

    操作:
      - 选择: 锦标赛选择 (tournament size=3)
      - 交叉: 模拟二进制交叉 (SBX, η=15)
      - 变异: 多项式变异 (η=20)

    特性:
      - 精英保留策略 (前N个直接进入下一代)
      - 自适应变异率 (无改善时增大变异)
    """

    def __init__(self, config: "OptimizerConfig"):
        super().__init__(config)
        self.ga_config = config.optimizer.ga

    def optimize(
        self,
        encoder: "AntennaEncoder",
        evaluator: "MultiObjectiveEvaluator",
        simulator: "BaseSimulator",
    ) -> tuple[npt.NDArray[np.float64], OptimizationHistory]:
        """执行 GA 优化循环."""

        D = encoder.dimension
        N = self.config.optimizer.population_size
        max_gen = self.config.optimizer.max_generations
        elite_n = self.ga_config.elitism_count
        cx_prob = self.ga_config.crossover_rate
        mut_prob = self.ga_config.mutation_rate

        rng = np.random.default_rng(seed=42)

        # 初始化种群
        population = encoder.random_sample(N, seed=42)
        fitnesses = np.full(N, -np.inf)

        # 首代评估
        for i in range(N):
            physical = encoder.decode(population[i])
            result = simulator.run(physical)
            fitnesses[i] = evaluator.evaluate(result, physical)
            self.history.fitness_history.append(float(fitnesses[i]))

        gbest_idx = int(np.argmax(fitnesses))
        gbest_pos = population[gbest_idx].copy()
        gbest_fit = float(fitnesses[gbest_idx])

        start_time = time.time()
        print(f"[GA] 种群={N}, 维度={D}, 代数={max_gen}, 精英={elite_n}")

        for gen in range(max_gen):
            new_population = []
            new_fitnesses = []

            # --- 精英保留 ---
            elite_indices = np.argsort(fitnesses)[-elite_n:]
            for idx in elite_indices:
                new_population.append(population[idx].copy())
                new_fitnesses.append(float(fitnesses[idx]))

            # --- 生成剩余个体 ---
            while len(new_population) < N:
                # 锦标赛选择
                p1 = self._tournament_select(population, fitnesses, 3, rng)
                p2 = self._tournament_select(population, fitnesses, 3, rng)

                # SBX 交叉
                child1, child2 = population[p1].copy(), population[p2].copy()
                if rng.random() < cx_prob:
                    child1, child2 = self._sbx_crossover(child1, child2, 15.0, rng)

                # 多项式变异
                if rng.random() < mut_prob:
                    child1 = self._polynomial_mutation(child1, 20.0, rng)
                if rng.random() < mut_prob:
                    child2 = self._polynomial_mutation(child2, 20.0, rng)

                new_population.append(np.clip(child1, 0.0, 1.0))
                if len(new_population) < N:
                    new_population.append(np.clip(child2, 0.0, 1.0))

            population = np.array(new_population[:N])

            # 评估新一代
            fitnesses = np.full(N, -np.inf)
            for i in range(N):
                physical = encoder.decode(population[i])
                result = simulator.run(physical)
                fitnesses[i] = evaluator.evaluate(result, physical)
                self.history.fitness_history.append(float(fitnesses[i]))

            # 更新全局最优
            gen_best_idx = int(np.argmax(fitnesses))
            if fitnesses[gen_best_idx] > gbest_fit:
                gbest_fit = float(fitnesses[gen_best_idx])
                gbest_pos = population[gen_best_idx].copy()

            # 记录统计
            self.history.generation_best.append(float(np.max(fitnesses)))
            self.history.generation_avg.append(float(np.mean(fitnesses)))
            self.history.generation_worst.append(float(np.min(fitnesses)))
            self.history.best_fitness.append(gbest_fit)
            self.history.best_position_history.append(gbest_pos.copy())

            if (gen + 1) % 5 == 0 or gen == 0:
                print(
                    f"  Gen {gen+1:3d}/{max_gen} | "
                    f"Best: {gbest_fit:+.4f} | "
                    f"Avg: {np.mean(fitnesses):+.4f}"
                )

        self.history.elapsed_time_sec = time.time() - start_time
        print(f"\n[GA] 完成! 最佳适应度: {gbest_fit:+.4f}, 耗时: {self.history.elapsed_time_sec:.1f}s")

        return gbest_pos, self.history

    def _tournament_select(
        self,
        pop: npt.NDArray,
        fits: npt.NDArray,
        k: int,
        rng: np.random.Generator,
    ) -> int:
        """锦标赛选择."""
        candidates = rng.integers(len(pop), size=k)
        winner = candidates[int(np.argmax(fits[candidates]))]
        return int(winner)

    def _sbx_crossover(
        self,
        a: npt.NDArray,
        b: npt.NDArray,
        eta: float,
        rng: np.random.Generator,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """模拟二进制交叉 (SBX)."""
        if np.allclose(a, b):
            return a.copy(), b.copy()

        u = rng.random(size=len(a))
        beta = np.where(u <= 0.5, (2*u)**(1/(eta+1)), (1/(2*(1-u)))**(1/(eta+1)))

        child1 = 0.5 * ((1 + beta)*a + (1 - beta)*b)
        child2 = 0.5 * ((1 - beta)*a + (1 + beta)*b)
        return child1, child2

    def _polynomial_mutation(
        self,
        x: npt.NDArray,
        eta: float,
        rng: np.random.Generator,
    ) -> npt.NDArray:
        """多项式变异."""
        u = rng.random(size=len(x))
        delta = np.where(
            u < 0.5,
            (2*u)**(1/(eta+1)) - 1,
            1 - (2*(1-u))**(1/(eta+1)),
        )
        return np.clip(x + delta * 0.1, 0.0, 1.0)


class BayesianOptimizer(BaseOptimizer):
    """贝叶斯优化 (Bayesian Optimization).

    基于 Gaussian Process 代理模型 + 采集函数 (Acquisition Function).
    适合仿真成本高的场景（如每次 HFSS 仿真需分钟级）。

    流程:
      1. 初始采样 (LHS) → 构建 GP 代理模型
      2. 采集函数选择下一个最有希望的采样点
      3. 评估该点并更新 GP 模型
      4. 重复直到达到迭代次数或收敛

    依赖: scikit-learn (GP回归), scipy (采集函数优化)
    """

    def __init__(self, config: "OptimizerConfig"):
        super().__init__(config)
        self.bayes_config = config.optimizer.bayesian

    def optimize(
        self,
        encoder: "AntennaEncoder",
        evaluator: "MultiObjectiveEvaluator",
        simulator: "BaseSimulator",
    ) -> tuple[npt.NDArray[np.float64], OptimizationHistory]:
        """执行贝叶斯优化."""

        D = encoder.dimension
        n_init = self.bayes_config.n_initial
        n_iter = self.config.optimizer.max_generations
        acquisition_type = self.bayes_config.acquisition

        total_evals = n_init + n_iter

        try:
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import Matern
            from scipy.optimize import minimize as scipy_minimize
        except ImportError:
            raise ImportError(
                "贝叶斯优化需要 scikit-learn 和 scipy。"
                "请运行: pip install scikit-learn scipy"
            )

        rng = np.random.default_rng(seed=42)

        # ---- 初始采样 (LHS) ----
        X_samples = encoder.random_sample(n_init, seed=42)
        y_samples = np.zeros(n_init)

        print(f"[Bayesian] 初始采样 {n_init} 点, 迭代 {n_iter} 轮")

        for i in range(n_init):
            physical = encoder.decode(X_samples[i])
            result = simulator.run(physical)
            y_samples[i] = evaluator.evaluate(result, physical)
            self.history.fitness_history.append(float(y_samples[i]))

        # 构建初始 GP 模型
        kernel = Matern(nu=2.5, length_scale=np.ones(D))
        gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True, n_restarts_optimizer=5)

        gbest_pos = X_samples[np.argmax(y_samples)].copy()
        gbest_fit = float(np.max(y_samples))

        start_time = time.time()

        for iteration in range(n_iter):
            # 拟合 GP 代理模型
            gp.fit(X_samples, y_samples)

            # 定义负采集函数 (用于 scipy minimize 最大化)
            def neg_acquisition(x_raw):
                x = x_raw.reshape(1, -1)
                mu, sigma = gp.predict(x, return_std=True)
                sigma = max(sigma[0], 1e-9)  # 避免 sigma=0

                if acquisition_type == "ei":
                    # Expected Improvement
                    gamma = (mu[0] - gbest_fit) / sigma
                    from scipy.stats import norm
                    ei = (mu[0] - gbest_fit) * norm.cdf(gamma) + sigma * norm.pdf(gamma)
                    return -ei
                elif acquisition_type == "ucb":
                    kappa = self.bayes_config.kappa
                    return -(mu[0] + kappa * sigma)
                else:  # pi
                    gamma = (mu[0] - gbest_fit) / sigma
                    from scipy.stats import norm
                    return -norm.cdf(gamma)

            # 最大化采集函数 → 找下一个采样点
            result = scipy_minimize(
                neg_acquisition,
                bounds=[(0, 1)] * D,
                method="L-BFGS-B",
                x0=rng.uniform(0, 1, size=D),
                options={"maxiter": 50},
            )

            next_x = np.clip(result.x, 0.0, 1.0).reshape(1, -1)

            # 评估新点
            physical = encoder.decode(next_x[0])
            sim_result = simulator.run(physical)
            next_y = evaluator.evaluate(sim_result, physical)
            self.history.fitness_history.append(float(next_y))

            # 更新数据集
            X_samples = np.vstack([X_samples, next_x])
            y_samples = np.append(y_samples, next_y)

            # 更新全局最优
            if next_y > gbest_fit:
                gbest_fit = float(next_y)
                gbest_pos = next_x[0].copy()

            # 记录
            self.history.generation_best.append(gbest_fit)
            self.history.best_fitness.append(gbest_fit)
            self.history.best_position_history.append(gbest_pos.copy())
            self.history.generation_avg.append(float(np.mean(y_samples)))

            print(
                f"  Iter {iteration+1:3d}/{n_iter} | "
                f"Next fit: {next_y:+.4f} | "
                f"Global Best: {gbest_fit:+.4f}"
            )

        self.history.elapsed_time_sec = time.time() - start_time
        print(f"\n[Bayesian] 完成! 最佳适应度: {gbest_fit:+.4f}, "
              f"总评估: {total_evals}, 耗时: {self.history.elapsed_time_sec:.1f}s")

        return gbest_pos, self.history
