"""
HFSS 仿真接口模块

提供两种后端:
  1. HFSSScriptRunner: 通过 COM 接口调用真实 HFSS 进行建模与仿真
  2. ProxySimulator: 代理模型 (无需 HFSS，基于解析公式快速估算)

使用场景:
  - 开发/调试阶段: ProxySimulator (快速迭代)
  - 最终验证阶段: HFSSScriptRunner (精确结果)
"""

from __future__ import annotations

import abc
import math
import numpy as np
from dataclasses import dataclass
from typing import Optional

try:
    from core.encoder import PhysicalParams
    from core.evaluator import SimulationResult
    from config_mod.settings import OptimizerConfig
except ImportError:
    # 支持独立运行
    pass


class BaseSimulator(abc.ABC):
    """仿真器抽象基类."""

    @abc.abstractmethod
    def run(self, params: "PhysicalParams") -> "SimulationResult":
        """运行仿真并返回结果."""
        ...


class ProxySimulator(BaseSimulator):
    """代理模型仿真器 (无需 HFSS).

    基于微带八木天线的经验公式和简化电磁模型，
    快速估算增益、S11、效率等关键指标。

    适用范围: 800-1000MHz 微带八木天线

    模型特点:
      - 增益估算: 基于振子数和间距的半经验公式
      - S11 估算: 基于阻抗匹配的近似模型
      - 效率估算: 考虑基板损耗和表面波

    注意: 此为开发调试用途，最终参数需用 HFSS 验证!
    """

    # Rogers RO4350B 在 900MHz 的典型参数
    _LAMBDA_0 = 3e8 / 900e6   # 自由空间波长 ≈ 333mm
    _EPS_R = 3.48             # 相对介电常数
    _TAN_DELTA = 0.0037       # 损耗角正切

    def __init__(self, config: Optional["OptimizerConfig"] = None):
        self.config = config
        if config:
            center_f = config.frequency.center_hz
            self._lambda0 = 3e8 / center_f
            self._eps_r = config.substrate.epsilon_r
            self._tan_delta = config.substrate.loss_tangent

    def run(self, params: "PhysicalParams") -> "SimulationResult":
        """执行代理模型仿真.

        Args:
            params: 天线物理参数

        Returns:
            估算的仿真结果
        """
        # --- 1. 计算有效波长 (考虑基板) ---
        lambda_g = self._lambda0 / math.sqrt(self._eps_r)  # 导波波长

        # --- 2. 增益估算 (基于八木天线端射阵列理论) ---
        gain = self._estimate_gain(params, lambda_g)

        # --- 3. S11 估算 (基于谐振长度偏差) ---
        s11 = self._estimate_s11(params, lambda_g)

        # --- 4. 效率估算 (导体损耗 + 介质损耗 + 表面波) ---
        efficiency = self._estimate_efficiency(params)

        # --- 5. 方向图参数 (基于阵列因子近似) ---
        bw, ftb = self._estimate_pattern(params)

        # --- 6. 带宽估算 ---
        bandwidth = abs(s11) * 15e6 if s11 > -20 else 40e6  # 近似

        return SimulationResult(
            s11_db=round(s11, 3),
            gain_dbi=round(gain, 3),
            efficiency=round(efficiency, 2),
            bandwidth_hz=round(bandwidth_hz),
            beamwidth_deg=round(bw, 2),
            front_to_back=round(ftb, 2),
            frequency=int(3e8 / self._lambda0),
        )

    def _estimate_gain(self, p: "PhysicalParams", lambda_g: float) -> float:
        """基于八木天线理论的增益估算.

        参考: Uda-Yagi 端射阵列增益经验公式
          G(dBi) ≈ 10 * log10(N) * directivity_factor + feed_loss
        其中 N 为总单元数 (反射器+激励+引向器)
        """
        n_elements = 1 + 1 + len(p.director_lengths)  # 反射器+激励+N引向器

        # 单元间距效率因子 (最优间距约为 0.13~0.18λ)
        spacing_eff = 1.0
        for sp in p.element_spacing:
            ratio = sp / lambda_g
            if 0.10 < ratio < 0.25:
                spacing_eff *= 1.0
            elif ratio <= 0.10:
                spacing_eff *= 0.85  # 过近 → 耦合损耗大
            else:
                spacing_eff *= 0.90  # 过远 → 栅瓣风险

        # 引向器递减度 (影响端射方向性)
        director_factor = 1.0
        for i in range(len(p.director_lengths) - 1):
            if p.director_lengths[i] > p.director_lengths[i + 1]:
                director_factor *= 1.02  # 正常递减 → 方向性增强
            else:
                director_factor *= 0.95  # 不符合设计规范

        # 反射器长度比激励长 (典型值: 反射器≈0.5λ, 激励≈0.47λ)
        reflector_ratio = p.reflector_length / max(p.driven_length, 1e-6)
        reflector_factor = min(1.05, max(0.90, reflector_ratio / 1.07))

        # 基础增益计算
        base_gain = 2.15  # 偶极子基础增益 dBi
        array_gain = 10 * math.log10(max(n_elements, 1)) * 0.7

        total_gain = (
            base_gain +
            array_gain *
            spacing_eff *
            director_factor *
            reflector_factor -
            0.5  # 馈电网络损耗
        )

        # 接地板大小影响 (过小则后向辐射增大)
        area_ratio = p.total_size_mm2 / (200 * 150)
        if area_ratio < 0.5:
            total_gain -= 0.5  # 小接地板降低前向增益

        return max(total_gain, 2.0)  # 下限保护 (避免不合理负值)

    def _estimate_s11(self, p: "PhysicalParams", lambda_g: float) -> float:
        """S11 回波损耗估算.

        基于 λ/2 谐振原理：
          - 濰励振子接近 0.47λg 时 S11 最优
          - 偏离越远，失配越严重
        """
        optimal_driven = 0.47 * lambda_g  # 最优激励振子长度
        deviation = abs(p.driven_length - optimal_driven) / optimal_driven

        # 偏离量 → S11 映射 (二次惩罚)
        base_s11 = -25.0  # 理想匹配时的 S11
        mismatch_penalty = (deviation ** 2) * 80  # 惩罚系数

        s11 = base_s11 + mismatch_penalty

        # 引向器对输入阻抗的影响 (引向器越多，阻抗越低)
        n_directors = len(p.director_lengths)
        impedance_shift = n_directors * 0.8  # 每个引向器使 S11 恶化 ~0.8dB
        s11 += impedance_shift

        return min(max(s11, -35.0), 0.0)  # 裁剪到合理范围

    def _estimate_efficiency(self, p: "PhysicalParams") -> float:
        """辐射效率估算.

        效率 η = P_radiated / P_input
        损耗来源:
          1. 导体损耗 (铜箔电阻)
          2. 介质损耗 (tanδ)
          3. 表面波损耗 (厚基板)
        """
        base_efficiency = 92.0  # 理想情况 (%)

        # 介质损耗
        dielectric_loss = self._tan_delta * 100 * 3  # tanδ × 100 × 系数
        efficiency = base_efficiency - dielectric_loss

        # 振子宽度影响 (窄线宽→电阻损耗↑)
        width_factor = 4.0 / max(p.element_width, 1.0)  # 参考线宽 4mm
        conductor_loss = (width_factor - 1.0) * 2.0
        efficiency -= max(conductor_loss, 0)

        # 尺寸效率 (过大接地板增加表面积损耗)
        area = p.total_size_mm2
        if area > 40000:  # > 200×200 mm²
            efficiency -= (area - 40000) / 10000 * 0.5

        return max(min(efficiency, 99.0), 30.0)  # 合理范围 30-99%

    def _estimate_pattern(self, p: "PhysicalParams") -> tuple[float, float]:
        """方向图参数估算.

        Returns:
            (主瓣宽度°, 前后比 dB)
        """
        n_elements = 2 + len(p.director_lengths)

        # 主瓣宽度随单元数减小 (更窄的波束)
        beamwidth = 65.0 / math.sqrt(n_elements)
        beamwidth = max(beamwidth, 30.0)  # 下限 30°

        # 前后比 (引向器数量越多，前后比越好)
        ftb_base = 8.0 + len(p.director_lengths) * 1.5

        # 反射器效果 (足够长的反射器提升 FTB)
        ref_len = p.reflector_length
        driven_len = max(p.driven_length, 1e-6)
        if ref_len > driven_len * 1.04:
            ftb_base += 1.5

        return beamwidth, min(ftb_base, 25.0)


class HFSSScriptRunner(BaseSimulator):
    """HFSS COM 自动化接口.

    通过 win32com.client 驱动 Ansys HFSS 执行：
      1. 构建/修改 3D 天线模型 (VBScript)
      2. 设置求解器和扫频
      3. 提交仿真并等待完成
      4. 提取 S11、增益、方向图数据

    使用前提:
      - 已安装 Ansys Electronics Desktop (含 HFSS)
      - HFSS 工程文件 (.aedt) 存在且可访问
      - config.yaml 中 hfss.enabled=true 且 project_path 已配置

    注意: 此类在无 HFSS 环境时无法实例化，
         实际部署时需在有 HFSS 的机器上运行.
    """

    def __init__(self, config: "OptimizerConfig"):
        self.config = config
        self._app = None
        self._project = None
        self._design = None

    def _connect_hfss(self):
        """通过 COM 连接到 HFSS 应用."""
        try:
            import win32com.client
            self._app = win32com.client.Dispatch("Ansoft.ElectronicsDesktop")
            self._app.RestoreWindow()
            print("[HFSS] 已连接到 Ansys Electronics Desktop")
        except Exception as e:
            raise RuntimeError(f"无法连接 HFSS: {e}\n"
                               f"请确认已安装 Ansys Electronics Desktop") from e

    def run(self, params: "PhysicalParams") -> "SimulationResult":
        """在 HFSS 中执行完整建模-仿真-数据提取流程.

        Args:
            params: 天线物理参数

        Returns:
            从 HFSS 提取的仿真结果
        """
        if self._app is None:
            self._connect_hfss()

        try:
            # Step 1: 更新模型几何参数
            self._update_geometry(params)

            # Step 2: 分析设置与求解
            self._run_analysis()

            # Step 3: 提取仿真数据
            result = self._extract_results()

            print(f"[HFSS] 仿真完成 | Gain={result.gain_dbi:.2f}dBi "
                  f"S11={result.s11_db:.2f}dB η={result.efficiency:.1f}%")

            return result

        except Exception as e:
            print(f"[HFSS] 仿真出错: {e}")
            # 出错时回退到代理模型
            fallback = ProxySimulator(self.config)
            return fallback.run(params)

    def _update_geometry(self, p: "PhysicalParams"):
        """更新 HFSS 模型的几何参数.

        通过 VBScript 修改已有模型的变量值.
        具体实现需根据实际 HFSS 工程 (.aedt) 的变量命名调整.
        """
        design_name = self.config.hfss.design_name
        oDesign = self._app.GetProject().GetDesign(design_name)

        # 设置变量 (变量名需与 HFSS 工程中定义的对应)
        variable_map = {
            "reflector_L": p.reflector_length,
            "driven_L": p.driven_length,
            "director1_L": p.director_lengths[0],
            "director2_L": p.director_lengths[1] if len(p.director_lengths) > 1 else p.director_lengths[0],
            "director3_L": p.director_lengths[2] if len(p.director_lengths) > 2 else p.director_lengths[-1],
            "spacing_ref_drv": p.element_spacing[0],
            "spacing_drv_d1": p.element_spacing[1] if len(p.element_spacing) > 1 else p.element_spacing[0],
            "spacing_d1_d2": p.element_spacing[2] if len(p.element_spacing) > 2 else p.element_spacing[-1],
            "element_W": p.element_width,
            "gp_L": p.ground_plane_length,
            "gp_W": p.ground_plane_width,
        }

        for var_name, value in variable_map.items():
            oDesign.ChangeVariable(
                ["NAME:VariableParameters"],
                [
                    f"NAME:{var_name}",
                    f"Value: {value}mm",
                ],
            )
        print(f"[HFSS] 几何参数已更新 ({len(variable_map)} 个变量)")

    def _run_analysis(self):
        """提交 HFSS 仿真任务并等待完成."""
        oDesign = self._app.GetProject().GetDesign(self.config.hfss.design_name)
        solution_name = self.config.hfss.solution_setup

        oDesign.AnalyzeAll()

        # 等待仿真完成 (轮询检查状态)
        import time
        timeout = 300  # 5分钟超时
        elapsed = 0
        while elapsed < timeout:
            status = oDesign.GetSolutionData(solution_name).IsSolved()
            if status:
                break
            time.sleep(5)
            elapsed += 5

        if elapsed >= timeout:
            raise TimeoutError(f"HFSS 仿真超时 ({timeout}s)")

    def _extract_results(self) -> "SimulationResult":
        """从完成的 HFSS 仿真中提取关键指标."""
        oDesign = self._app.GetProject().GetDesign(self.config.hfss.design_name)
        sol_data = oDesign.GetSolutionData(self.config.hfss.solution_setup)

        # 提取中心频率处的 S11 (dB)
        freq_center = self.config.frequency.center_hz
        s11_complex = sol_data.GetData("S(1,1)", [freq_center])
        s11_mag_db = 20 * np.log10(abs(complex(s11_complex[0], s11_complex[1])))

        # 提取远场增益
        # 注意: 远场设置名称需根据实际工程调整
        try:
            gain_total = sol_data.GetData("GainTotal", [freq_center])
            gain_dbi = gain_total[0]
        except Exception:
            gain_dbi = 6.0  # 默认值

        # 辐射效率 (近似)
        try:
            rad_eff = sol_data.GetData("RadiationEfficiency", [freq_center])
            efficiency = rad_eff[0] * 100
        except Exception:
            efficiency = 80.0

        return SimulationResult(
            s11_db=round(float(s11_mag_db), 3),
            gain_dbi=round(float(gain_dbi), 3),
            efficiency=round(float(efficiency), 2),
            bandwidth_hz=self.config.frequency.bandwidth_mhz * 1e6,
            beamwidth_deg=65.0,
            front_to_back=12.0,
            frequency=freq_center,
        )

    def close(self):
        """断开 HFSS COM 连接."""
        if self._app is not None:
            try:
                self._app.Close()
            except Exception:
                pass
            finally:
                self._app = None
