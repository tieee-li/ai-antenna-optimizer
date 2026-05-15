"""
天线参数编码器/解码器 (Antenna Parameter Encoder/Decoder)

功能：
  - 将连续优化空间（归一化 [0,1]^n）映射到天线物理参数空间
  - 处理边界约束、整数约束（如振子数量）
  - 支持多种编码策略：实数编码、二进制编码、混合编码

数据流:
    优化器输出 [0.0, 0.5, 1.0, ...]
        ↓ encode() 或 decode()
    物理参数 {reflector_length: 172.5mm, driven_length: 158.3mm, ...}
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional

from config_mod.settings import OptimizerConfig


@dataclass
class EncodedParams:
    """编码后的参数向量.

    Attributes:
        vector: 归一化后的参数向量，每个分量 ∈ [0, 1]
        dimension: 参数维度 (自动计算)
    """
    vector: npt.NDArray[np.float64]
    dimension: int = field(init=False)

    def __post_init__(self):
        self.dimension = len(self.vector)

    def clip(self) -> "EncodedParams":
        """裁剪到有效范围 [0, 1]."""
        return EncodedParams(np.clip(self.vector, 0.0, 1.0))


@dataclass
class PhysicalParams:
    """解码后的物理参数集合.

    所有长度单位为 mm.
    """
    reflector_length: float       # 反射器长度 (mm)
    driven_length: float          # 激励振子长度 (mm)
    director_lengths: List[float] # 各引向器长度列表 (mm)
    element_spacing: List[float]  # 振子间距列表 (mm)
    element_width: float          # 振子线宽 (mm)
    ground_plane_length: float    # 接地板长度 (mm)
    ground_plane_width: float     # 接地板宽度 (mm)

    # 衍生属性 (自动计算)
    total_size_mm2: float = field(init=False)
    director_count: int = field(init=False)

    def __post_init__(self):
        self.director_count = len(self.director_lengths)
        self.total_size_mm2 = self.ground_plane_length * self.ground_plane_width

    def to_dict(self) -> Dict[str, Any]:
        """转为字典格式 (用于 JSON 序列化)."""
        return {
            "reflector_length_mm": round(self.reflector_length, 3),
            "driven_length_mm": round(self.driven_length, 3),
            "director_lengths_mm": [round(d, 3) for d in self.director_lengths],
            "element_spacing_mm": [round(s, 3) for s in self.element_spacing],
            "element_width_mm": round(self.element_width, 3),
            "ground_plane_L_mm": round(self.ground_plane_length, 3),
            "ground_plane_W_mm": round(self.ground_plane_width, 3),
            "total_area_mm2": round(self.total_size_mm2, 1),
            "director_count": self.director_count,
        }


class AntennaEncoder:
    """天线参数编解码器.

    将高维连续优化空间映射到有界的物理参数空间。
    参数顺序固定为：
      reflector_length → driven_length → director_1..N → spacing_1..M
      → element_width → gp_length → gp_width

    Args:
        config: 全局配置对象，包含所有参数的上下界定义
    """

    def __init__(self, config: OptimizerConfig):
        self.config = config
        self._bounds_list: List[tuple] = []
        self._param_names: List[str] = []
        self._build_param_space()

    def _build_param_space(self) -> None:
        """从配置中构建有序参数空间列表."""
        b = self.config.antenna_params

        # 反射器
        self._add_param("reflector_length", b.reflector_length_min, b.reflector_length_max)
        # 激励振子
        self._add_param("driven_length", b.driven_length_min, b.driven_length_max)
        # 引向器 (支持 N 个)
        for i, dl in enumerate(b.director_lengths):
            self._add_param(f"director_{i+1}_length", dl["min"], dl["max"])
        # 振子间距 (M 个)
        for i, sp in enumerate(b.element_spacing):
            self._add_param(f"spacing_{i+1}", sp["min"], sp["max"])
        # 振子宽度
        self._add_param("element_width", b.element_width_min, b.element_width_max)
        # 接地板尺寸
        self._add_param("gp_length", b.ground_plane_length_min, b.ground_plane_length_max)
        self._add_param("gp_width", b.ground_plane_width_min, b.ground_plane_width_max)

    def _add_param(self, name: str, low: float, high: float) -> None:
        """添加一个参数维度到搜索空间."""
        self._param_names.append(name)
        self._bounds_list.append((low, high))

    @property
    def dimension(self) -> int:
        """参数空间维度数."""
        return len(self._bounds_list)

    @property
    def bounds(self) -> npt.NDArray[np.float64]:
        """形状 (D, 2) 的边界数组, 每行 [lower, upper]."""
        return np.array(self._bounds_list, dtype=np.float64)

    @property
    def param_names(self) -> List[str]:
        """各维度参数名称."""
        return list(self._param_names)

    def encode(self, physical: PhysicalParams) -> EncodedParams:
        """将物理参数编码为归一化向量 [0,1]^D.

        公式: x_norm = (x_phys - lower) / (upper - lower)

        Args:
            physical: 物理参数对象

        Returns:
            编码后的参数向量
        """
        vec = []
        values = [
            physical.reflector_length,
            physical.driven_length,
            *physical.director_lengths,
            *physical.element_spacing,
            physical.element_width,
            physical.ground_plane_length,
            physical.ground_plane_width,
        ]

        for idx, (lo, hi) in enumerate(self._bounds_list):
            val = values[idx]
            normalized = (val - lo) / (hi - lo + 1e-12)
            vec.append(np.clip(normalized, 0.0, 1.0))

        return EncodedParams(np.array(vec, dtype=np.float64))

    def decode(self, encoded: npt.NDArray[np.float64]) -> PhysicalParams:
        """将归一化向量解码为物理参数.

        公式: x_phys = lower + x_norm * (upper - lower)

        Args:
            encoded: 形状 (D,) 或 (1, D) 的归一化向量

        Returns:
            物理参数对象
        """
        v = np.ravel(encoded).copy()
        v = np.clip(v, 0.0, 1.0)

        decoded_values = []
        for idx, (lo, hi) in enumerate(self._bounds_list):
            phys_val = lo + v[idx] * (hi - lo)
            decoded_values.append(round(phys_val, 4))

        param_idx = 0
        reflector_length = decoded_values[param_idx]; param_idx += 1
        driven_length = decoded_values[param_idx]; param_idx += 1

        director_count = len(self.config.antenna_params.director_lengths)
        director_lengths = decoded_values[param_idx:param_idx + director_count]
        param_idx += director_count

        spacing_count = len(self.config.antenna_params.element_spacing)
        element_spacing = decoded_values[param_idx:param_idx + spacing_count]
        param_idx += spacing_count

        element_width = decoded_values[param_idx]; param_idx += 1
        ground_plane_length = decoded_values[param_idx]; param_idx += 1
        ground_plane_width = decoded_values[param_idx]; param_idx += 1

        return PhysicalParams(
            reflector_length=reflector_length,
            driven_length=driven_length,
            director_lengths=director_lengths,
            element_spacing=element_spacing,
            element_width=element_width,
            ground_plane_length=ground_plane_length,
            ground_plane_width=ground_plane_width,
        )

    def random_sample(self, n: int = 1, seed: Optional[int] = None) -> npt.NDArray[np.float64]:
        """在参数空间内生成随机采样 (Latin Hypercube 优先).

        Args:
            n: 样本数量
            seed: 随机种子

        Returns:
            形状 (n, D) 的归一化样本矩阵
        """
        rng = np.random.default_rng(seed)
        D = self.dimension

        try:
            from scipy.stats import qmc
            sampler = qmc.LatinHypercube(d=D, seed=rng)
            samples = sampler.random(n)
        except ImportError:
            samples = rng.uniform(0, 1, size=(n, D))

        return samples

    def validate_physical(self, params: PhysicalParams) -> tuple[bool, List[str]]:
        """验证物理参数是否满足工程约束.

        检查项:
          - 引向器长度应依次递减 (八木天线设计原则)
          - 总面积不超过合理范围

        Args:
            params: 待验证的物理参数

        Returns:
            (is_valid, error_messages)
        """
        errors = []

        # 引向器递减检查 (八木天线设计规范: 引向器应短于前一个)
        for i in range(len(params.director_lengths) - 1):
            if params.director_lengths[i] <= params.director_lengths[i + 1]:
                errors.append(
                    f"引向器 {i+1} ({params.director_lengths[i]:.2f}mm) "
                    f"<= 引向器 {i+2} ({params.director_lengths[i+1]:.2f}mm), "
                    f"建议严格递减"
                )

        # 面积合理性检查
        if params.total_size_mm2 > 280 * 180:
            errors.append(
                f"总面积 {params.total_size_mm2:.1f} mm² 超过合理范围"
            )

        return (len(errors) == 0, errors)
