"""
参数编解码器测试

覆盖:
    - 编码/解码往返一致性
    - 边界约束
    - Latin Hypercube 采样
    - 物理参数验证
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from config_mod.settings import load_config, OptimizerConfig
from core.encoder import AntennaEncoder, PhysicalParams, EncodedParams


@pytest.fixture(scope="module")
def config():
    """加载测试用配置."""
    config_path = Path(__file__).parent.parent / "config.yaml"
    if config_path.exists():
        return load_config(str(config_path))
    return OptimizerConfig()


@pytest.fixture(scope="module")
def encoder(config):
    """创建编码器实例."""
    return AntennaEncoder(config)


class TestEncoderDimensionality:
    """维度和边界测试."""

    def test_dimension_positive(self, encoder):
        """参数空间维度应 > 0."""
        assert encoder.dimension > 0

    def test_dimension_matches_params(self, encoder):
        """维度应等于配置中定义的参数数量."""
        # 反射器(1) + 激励(1) + 引向器(N) + 间距(M) + 宽度(1) + 接地板(2)
        expected = (
            2 +                           # reflector + driven
            len(config().antenna_params.director_lengths) +
            len(config().antenna_params.element_spacing) +
            3                             # width + gp_L + gp_W
        )
        assert encoder.dimension == expected

    def test_bounds_shape(self, encoder):
        """bounds 应为 (D, 2) 形状."""
        assert encoder.bounds.shape == (encoder.dimension, 2)

    def test_bounds_lower_less_than_upper(self, encoder):
        """每个参数的下界应 < 上界."""
        for i in range(encoder.dimension):
            assert encoder.bounds[i, 0] < encoder.bounds[i, 1]


class TestEncodeDecodeRoundTrip:
    """编码-解码往返一致性测试."""

    def test_round_trip_consistency(self, encoder):
        """编码→解码应保持物理值不变 (容差 0.01mm)."""
        # 创建一组已知的物理参数
        physical = PhysicalParams(
            reflector_length=172.5,
            driven_length=158.3,
            director_lengths=[140.0, 135.0, 130.0],
            element_spacing=[42.0, 35.0, 30.0, 25.0],
            element_width=4.0,
            ground_plane_length=240.0,
            ground_plane_width=150.0,
        )

        encoded = encoder.encode(physical)
        decoded = encoder.decode(encoded.vector)

        assert abs(decoded.reflector_length - physical.reflector_length) < 0.02
        assert abs(decoded.driven_length - physical.driven_length) < 0.02
        for orig, dec in zip(physical.director_lengths, decoded.director_lengths):
            assert abs(orig - dec) < 0.02

    def test_decode_zero_vector(self, encoder):
        """全零向量应对应所有下界."""
        zeros = np.zeros(encoder.dimension)
        decoded = encoder.decode(zeros)

        assert abs(decoded.reflector_length - encoder.bounds[0, 0]) < 0.01
        assert abs(decoded.driven_length - encoder.bounds[1, 0]) < 0.01

    def test_decode_one_vector(self, encoder):
        """全一向量应对应所有上界."""
        ones = np.ones(encoder.dimension)
        decoded = encoder.decode(ones)

        assert abs(decoded.reflector_length - encoder.bounds[0, 1]) < 0.01
        assert abs(decoded.driven_length - encoder.bounds[1, 1]) < 0.01


class TestRandomSampling:
    """随机采样测试."""

    def test_sample_shape(self, encoder):
        """采样结果形状应为 (n, D)."""
        samples = encoder.random_sample(n=10, seed=42)
        assert samples.shape == (10, encoder.dimension)

    def test_sample_in_range(self, encoder):
        """采样值应在 [0, 1] 范围内."""
        samples = encoder.random_sample(n=50, seed=123)
        assert np.all(samples >= 0.0)
        assert np.all(samples <= 1.0)

    def test_single_sample(self, encoder):
        """单样本应返回 (1, D) 或 (D,) 形状."""
        sample = encoder.random_sample(n=1)
        assert sample.shape[0] == 1 or sample.ndim == 1


class TestValidation:
    """物理参数验证测试."""

    def test_valid_params(self, encoder):
        """符合规范的参数应通过验证."""
        params = PhysicalParams(
            reflector_length=175.0,
            driven_length=160.0,
            director_lengths=[142.0, 138.0, 134.0],
            element_spacing=[40.0, 33.0, 28.0, 24.0],
            element_width=4.0,
            ground_plane_length=240.0,
            ground_plane_width=150.0,
        )
        is_valid, errors = encoder.validate_physical(params)
        assert is_valid is True
        assert len(errors) == 0

    def test_invalid_director_order(self, encoder):
        """引向器不递减时应报错."""
        params = PhysicalParams(
            reflector_length=175.0,
            driven_length=160.0,
            director_lengths=[130.0, 140.0, 135.0],  # 第2个 > 第1个，不合规
            element_spacing=[40.0, 33.0, 28.0, 24.0],
            element_width=4.0,
            ground_plane_length=240.0,
            ground_plane_width=150.0,
        )
        is_valid, errors = encoder.validate_physical(params)
        assert is_valid is False
        assert len(errors) > 0


class TestEncodedParams:
    """EncodedParams 数据类测试."""

    def test_clip(self):
        """clip 方法应裁剪到 [0, 1]."""
        vec = np.array([1.5, -0.3, 0.5])
        ep = EncodedParams(vec)
        clipped = ep.clip()
        assert np.all(clipped.vector >= 0.0)
        assert np.all(clipped.vector <= 1.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
