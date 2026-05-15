"""
配置管理模块 (Configuration Settings)

基于 dataclass 的类型安全配置解析。
从 config.yaml 加载所有参数，提供 IDE 友好的属性访问。

使用:
    config = load_config("config.yaml")
    print(config.frequency.center_hz)
    print(config.antenna_params.reflector_length_min)
"""

from __future__ import annotations

import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


# ============================================================
# 数据模型 (dataclass) - 对应 config.yaml 的各层级
# ============================================================

@dataclass
class FrequencyConfig:
    """频段配置."""
    center_hz: float = 900_000_000
    bandwidth_mhz: float = 40.0
    lower_hz: float = 880_000_000
    upper_hz: float = 920_000_000


@dataclass
class SubstrateConfig:
    """基板材料参数."""
    name: str = "Rogers RO4350B"
    epsilon_r: float = 3.48
    loss_tangent: float = 0.0037
    thickness_mm: float = 1.524
    copper_thickness_um: float = 35.0


@dataclass
class AntennaParamBounds:
    """天线参数搜索空间边界."""
    reflector_length_min: float = 160.0
    reflector_length_max: float = 185.0
    driven_length_min: float = 145.0
    driven_length_max: float = 170.0
    director_lengths: List[Dict[str, float]] = field(default_factory=lambda: [
        {"min": 130.0, "max": 155.0},
        {"min": 125.0, "max": 150.0},
        {"min": 120.0, "max": 145.0},
    ])
    element_spacing: List[Dict[str, float]] = field(default_factory=lambda: [
        {"min": 30.0, "max": 55.0},
        {"min": 25.0, "max": 45.0},
        {"min": 20.0, "max": 40.0},
        {"min": 18.0, "max": 35.0},
    ])
    element_width_min: float = 2.0
    element_width_max: float = 6.0
    ground_plane_length_min: float = 200.0
    ground_plane_length_max: float = 280.0
    ground_plane_width_min: float = 120.0
    ground_plane_width_max: float = 180.0


@dataclass
class PSOConfig:
    """PSO 算法参数."""
    w_inertia: float = 0.7
    c1_cognitive: float = 1.5
    c2_social: float = 1.5
    v_max_ratio: float = 0.2


@dataclass
class GAConfig:
    """GA 算法参数."""
    mutation_rate: float = 0.15
    crossover_rate: float = 0.8
    elitism_count: int = 2


@dataclass
class BayesianConfig:
    """贝叶斯优化参数."""
    n_initial: int = 10
    acquisition: str = "ei"
    kappa: float = 2.576


@dataclass
class ConvergenceConfig:
    """收敛条件配置."""
    tol: float = 1e-4
    patience: int = 10


@dataclass
class OptimizerConfig:
    """优化算法配置."""
    algorithm: str = "pso"
    population_size: int = 30
    max_generations: int = 50
    pso: PSOConfig = field(default_factory=PSOConfig)
    ga: GAConfig = field(default_factory=GAConfig)
    bayesian: BayesianConfig = field(default_factory=BayesianConfig)
    convergence: ConvergenceConfig = field(default_factory=ConvergenceConfig)


@dataclass
class FitnessWeights:
    """适应度权重配置."""
    gain: float = 1.0
    s11_penalty: float = 2.0
    size_penalty: float = 0.5
    efficiency_bonus: float = 0.3
    target_s11_db: float = -10.0


@dataclass
class HFSSConfig:
    """HFSS 接口配置."""
    enabled: bool = False
    project_path: str = ""
    design_name: str = "Yagi1"
    solution_setup: str = "Setup1"
    sweep_range: str = "880MHz 5MHz 920MHz"
    freq_points: int = 41


@dataclass
class LoggingConfig:
    """日志配置."""
    level: str = "INFO"
    format: str = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    file: str = "results/logs/optimization.log"
    json_output: bool = False


@dataclass
class OutputConfig:
    """输出配置."""
    results_dir: str = "results"
    save_history: bool = True
    plot_convergence: bool = True
    plot_radiation_pattern: bool = True


@dataclass
class OptimizerConfig:
    """全局配置对象 - 所有配置的顶层容器.

    聚合所有子配置，作为统一配置入口传递给各模块.
    """
    frequency: FrequencyConfig = field(default_factory=FrequencyConfig)
    substrate: SubstrateConfig = field(default_factory=SubstrateConfig)
    antenna_params: AntennaParamBounds = field(default_factory=AntennaParamBounds)
    optimizer: OptimizerConfig = field(default_factory=lambda: OptimizerConfig())  # type: ignore[call-arg]
    fitness_weights: FitnessWeights = field(default_factory=FitnessWeights)
    hfss: HFSSConfig = field(default_factory=HFSSConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def _load_frequency(data: dict) -> FrequencyConfig:
    return FrequencyConfig(**data.get("frequency", {}))


def _load_substrate(data: dict) -> SubstrateConfig:
    return SubstrateConfig(**data.get("substrate", {}))


def _load_antenna_params(data: dict) -> AntennaParamBounds:
    ap = data.get("antenna_params", {})
    return AntennaParamBounds(
        reflector_length_min=float(ap.get("reflector_length", {}).get("min", 160.0)),
        reflector_length_max=float(ap.get("reflector_length", {}).get("max", 185.0)),
        driven_length_min=float(ap.get("driven_length", {}).get("min", 145.0)),
        driven_length_max=float(ap.get("driven_length", {}).get("max", 170.0)),
        director_lengths=ap.get("director_lengths", []),
        element_spacing=ap.get("element_spacing", []),
        element_width_min=float(ap.get("element_width", {}).get("min", 2.0)),
        element_width_max=float(ap.get("element_width", {}).get("max", 6.0)),
        ground_plane_length_min=float(ap.get("ground_plane", {}).get("length_min", 200.0)),
        ground_plane_length_max=float(ap.get("ground_plane", {}).get("length_max", 280.0)),
        ground_plane_width_min=float(ap.get("ground_plane", {}).get("width_min", 120.0)),
        ground_plane_width_max=float(ap.get("ground_plane", {}).get("width_max", 180.0)),
    )


def _load_optimizer(data: dict) -> "OptimizerConfig":
    opt_data = data.get("optimizer", {})
    pso_data = opt_data.get("pso", {})
    ga_data = opt_data.get("ga", {})
    bayes_data = opt_data.get("bayesian", {})
    conv_data = opt_data.get("convergence", {})

    inner_optimizer = OptimizerConfig(
        algorithm=str(opt_data.get("algorithm", "pso")),
        population_size=int(opt_data.get("population_size", 30)),
        max_generations=int(opt_data.get("max_generations", 50)),
        pso=PSOConfig(
            w_inertia=float(pso_data.get("w_inertia", 0.7)),
            c1_cognitive=float(pso_data.get("c1_cognitive", 1.5)),
            c2_social=float(pso_data.get("c2_social", 1.5)),
            v_max_ratio=float(pso_data.get("v_max_ratio", 0.2)),
        ),
        ga=GAConfig(
            mutation_rate=float(ga_data.get("mutation_rate", 0.15)),
            crossover_rate=float(ga_data.get("crossover_rate", 0.8)),
            elitism_count=int(ga_data.get("elitism_count", 2)),
        ),
        bayesian=BayesianConfig(
            n_initial=int(bayes_data.get("n_initial", 10)),
            acquisition=str(bayes_data.get("acquisition", "ei")),
            kappa=float(bayes_data.get("kappa", 2.576)),
        ),
        convergence=ConvergenceConfig(
            tol=float(conv_data.get("tol", 1e-4)),
            patience=int(conv_data.get("patience", 10)),
        ),
    )
    # 注意: 这里返回的是内部的 OptimizerConfig（算法配置）
    return inner_optimizer


def load_config(path: str = "config.yaml") -> OptimizerConfig:
    """从 YAML 文件加载完整配置.

    Args:
        path: 配置文件路径

    Returns:
        全局配置对象

    Raises:
        FileNotFoundError: 配置文件不存在
        yaml.YAMLError: YAML 解析错误
    """
    config_path = Path(path)

    if not config_path.exists():
        print(f"[警告] 配置文件 '{path}' 不存在，使用默认配置")
        return OptimizerConfig()

    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"配置文件格式错误: 期望 dict, 得到 {type(data)}")

    return OptimizerConfig(
        frequency=_load_frequency(data),
        substrate=_load_substrate(data),
        antenna_params=_load_antenna_params(data),
        optimizer=_load_optimizer(data),
        fitness_weights=FitnessWeights(**data.get("fitness_weights", {})),
        hfss=HFSSConfig(**data.get("hfss", {})),
        logging=LoggingConfig(**data.get("logging", {})),
        output=OutputConfig(**data.get("output", {})),
    )
