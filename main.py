"""
AI Antenna Optimizer - CLI 入口与优化流水线编排引擎

功能：
  - 解析命令行参数（算法选择、频点、迭代次数等）
  - 加载配置文件并初始化所有模块
  - 编排 优化 → 仿真 → 评估 的完整流水线
  - 输出最优参数集与收敛曲线

用法:
    python main.py --algorithm pso --generations 50 --freq 0.9e9
    python main.py --algorithm bayesian --iterations 30
    python main.py --plot-history results/pso_run_20260515/
"""

import argparse
import sys
import os
import json
from datetime import datetime
from pathlib import Path

# 添加项目根目录到 sys.path
sys.path.insert(0, str(Path(__file__).parent))

from config_mod.settings import OptimizerConfig, load_config
from core.encoder import AntennaEncoder
from core.optimizer import PSOOptimizer, GeneticOptimizer, BayesianOptimizer
from core.evaluator import MultiObjectiveEvaluator
from hfss_interface.script_runner import HFSSScriptRunner, ProxySimulator
from utils.logger import setup_logger


def parse_args() -> argparse.Namespace:
    """解析命令行参数."""
    parser = argparse.ArgumentParser(
        description="AI Antenna Optimizer - AI驱动天线参数自动优化框架",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py --algorithm pso --generations 50
  python main.py --algorithm bayesian --iterations 30 --freq 0.9e9
  python main.py --plot-history results/pso_run_20260515/
        """,
    )
    parser.add_argument(
        "--algorithm", "-a",
        type=str,
        default=None,
        choices=["pso", "ga", "bayesian", "hybrid"],
        help="优化算法 (默认使用 config.yaml 中配置)",
    )
    parser.add_argument(
        "--generations", "-g",
        type=int,
        default=None,
        help="最大迭代代数 (PSO/GA)",
    )
    parser.add_argument(
        "--iterations", "-i",
        type=int,
        default=None,
        help="迭代次数 (贝叶斯优化)",
    )
    parser.add_argument(
        "--freq", "-f",
        type=float,
        default=None,
        help="中心频率 (Hz), 如 0.9e9 表示 900MHz",
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="config.yaml",
        help="配置文件路径 (默认: config.yaml)",
    )
    parser.add_argument(
        "--plot-history",
        type=str,
        default=None,
        help="可视化历史结果目录路径",
    )
    parser.add_argument(
        "--population", "-p",
        type=int,
        default=None,
        help="种群规模",
    )
    parser.add_argument(
        "--no-hfss",
        action="store_true",
        default=False,
        help="禁用 HFSS 调用，使用代理模型加速",
    )
    return parser.parse_args()


def create_optimizer(algorithm: str, config: OptimizerConfig):
    """根据算法名称创建对应的优化器实例.

    Args:
        algorithm: 算法标识符 ("pso" | "ga" | "bayesian")
        config: 全局优化配置对象

    Returns:
        对应的优化器实例

    Raises:
        ValueError: 不支持的算法名称
    """
    algorithm = algorithm.lower()
    if algorithm == "pso":
        return PSOOptimizer(config)
    elif algorithm == "ga":
        return GeneticOptimizer(config)
    elif algorithm == "bayesian":
        return BayesianOptimizer(config)
    else:
        raise ValueError(f"不支持的算法: {algorithm}, 可选: pso, ga, bayesian")


def run_optimization_pipeline(args: argparse.Namespace) -> dict:
    """执行完整的优化流水线.

    流程:
        1. 加载配置 → 初始化编码器、评估器、仿真器
        2. 创建优化器
        3. 执行优化循环
        4. 收集最优结果并输出

    Args:
        args: 命令行参数

    Returns:
        包含最优参数和优化历史的字典
    """
    # ---- Step 1: 加载配置 ----
    logger = setup_logger("main", level="INFO")
    logger.info("=== AI Antenna Optimizer 启动 ===")

    config = load_config(args.config)

    # 命令行参数覆盖配置文件
    if args.algorithm:
        config.optimizer.algorithm = args.algorithm
    if args.generations:
        config.optimizer.max_generations = args.generations
    if args.iterations:
        config.optimizer.max_generations = args.iterations
    if args.freq:
        config.frequency.center_hz = args.freq
        config.frequency.lower_hz = args.freq * 0.9778
        config.frequency.upper_hz = args.freq * 1.0222
    if args.population:
        config.optimizer.population_size = args.population
    if args.no_hfss:
        config.hfss.enabled = False

    logger.info(f"目标频段: {config.frequency.center_hz / 1e6:.0f} MHz "
                f"({config.frequency.lower_hz/1e6:.0f}-{config.frequency.upper_hz/1e6:.0f} MHz)")
    logger.info(f"优化算法: {config.optimizer.algorithm}")
    logger.info(f"种群规模: {config.optimizer.population_size}, "
                f"最大代数: {config.optimizer.max_generations}")

    # ---- Step 2: 初始化模块 ----
    encoder = AntennaEncoder(config)
    evaluator = MultiObjectiveEvaluator(config)

    # 选择仿真后端
    if config.hfss.enabled and config.hfss.project_path:
        simulator = HFSSScriptRunner(config)
        logger.info("仿真后端: HFSS COM 接口")
    else:
        simulator = ProxySimulator(config)
        logger.info("仿真后端: 代理模型 (无需 HFSS)")

    # ---- Step 3: 创建优化器并运行 ----
    optimizer = create_optimizer(config.optimizer.algorithm, config)

    logger.info("开始优化...")
    best_params, history = optimizer.optimize(
        encoder=encoder,
        evaluator=evaluator,
        simulator=simulator,
    )

    # ---- Step 4: 输出结果 ----
    # 解码最优参数为物理量
    best_physical = encoder.decode(best_params)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path(config.output.results_dir) / f"{config.optimizer.algorithm}_run_{timestamp}"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 保存结果 JSON
    result_data = {
        "algorithm": config.optimizer.algorithm,
        "target_frequency_hz": config.frequency.center_hz,
        "best_params_encoded": best_params.tolist(),
        "best_params_physical": {
            k: round(v, 4) if isinstance(v, float) else v
            for k, v in best_physical.items()
        },
        "best_fitness": float(history["best_fitness"][-1]),
        "total_evaluations": len(history["fitness_history"]),
        "generations": len(history["generation_best"]),
        "converged": history.get("converged", False),
        "timestamp": timestamp,
    }

    result_file = results_dir / "result.json"
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(result_data, f, indent=2, ensure_ascii=False)

    # 保存历史 CSV
    import pandas as pd
    history_df = pd.DataFrame({
        "generation": range(len(history["generation_best"])),
        "best_fitness": history["generation_best"],
        "avg_fitness": history.get("generation_avg", []),
        "worst_fitness": history.get("generation_worst", []),
    })
    history_csv = results_dir / "history.csv"
    history_df.to_csv(history_csv, index=False)

    logger.info("=" * 50)
    logger.info(f"优化完成! 结果已保存至: {results_dir}")
    logger.info(f"最优适应度: {history['best_fitness'][-1]:.4f}")
    logger.info(f"总评估次数: {len(history['fitness_history'])}")
    logger.info(f"最优物理参数:")
    for key, value in best_physical.items():
        logger.info(f"  {key}: {value}")

    return result_data


def plot_history(results_path: str) -> None:
    """可视化历史优化结果.

    Args:
        results_path: 包含 result.json 和 history.csv 的结果目录
    """
    import pandas as pd
    import matplotlib.pyplot as plt

    results_dir = Path(results_path)
    csv_file = results_dir / "history.csv"
    json_file = results_dir / "result.json"

    if not csv_file.exists():
        print(f"[错误] 未找到历史数据: {csv_file}")
        return

    df = pd.read_csv(csv_file)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 收敛曲线
    ax1 = axes[0]
    ax1.plot(df["generation"], df["best_fitness"], "b-", linewidth=2, label="Best")
    if "avg_fitness" in df.columns and df["avg_fitness"].notna().any():
        ax1.plot(df["generation"], df["avg_fitness"], "g--", alpha=0.7, label="Average")
    if "worst_fitness" in df.columns and df["worst_fitness"].notna().any():
        ax1.plot(df["generation"], df["worst_fitness"], "r:", alpha=0.5, label="Worst")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Fitness Score")
    ax1.set_title("Convergence Curve")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 最优参数摘要
    ax2 = axes[1]
    ax2.axis("off")

    if json_file.exists():
        with open(json_file, "r", encoding="utf-8") as f:
            result = json.load(f)

        summary_lines = [
            f"Algorithm: {result.get('algorithm', 'N/A')}",
            f"Frequency: {result.get('target_frequency_hz', 0) / 1e6:.0f} MHz",
            f"Best Fitness: {result.get('best_fitness', 0):.4f}",
            f"Total Evaluations: {result.get('total_evaluations', 0)}",
            f"Generations: {result.get('generations', 0)}",
            "",
            "Best Parameters:",
        ]
        params = result.get("best_params_physical", {})
        for key, value in params.items():
            summary_lines.append(f"  {key}: {value}")

        summary_text = "\n".join(summary_lines)
        ax2.text(0.1, 0.9, summary_text, transform=ax2.transAxes,
                 fontsize=11, verticalalignment="top", fontfamily="monospace",
                 bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
        ax2.set_title("Optimization Summary")

    plt.tight_layout()

    plot_file = results_dir / "convergence_plot.png"
    plt.savefig(plot_file, dpi=150)
    print(f"[保存] 收敛曲线图: {plot_file}")

    plt.show()


def main():
    """程序入口."""
    args = parse_args()

    if args.plot_history:
        plot_history(args.plot_history)
    else:
        run_optimization_pipeline(args)


if __name__ == "__main__":
    main()
