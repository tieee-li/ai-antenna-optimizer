# AI Antenna Optimizer - AI驱动天线参数自动优化框架

## 项目概述

针对 **小型化天线增益不足** 与 **人工调参效率低** 的行业痛点，构建一套基于 AI 优化算法的平面八木天线参数自动寻优框架。通过 PSO/GA/贝叶斯优化算法自动搜索振子长度、间距、反射器/引向器配置等关键参数，在尺寸约束下最大化天线增益与辐射效率。

### 核心痛点

> 传统天线设计依赖工程师经验 + HFSS 手动迭代调参：单次仿真 5-10 分钟，完整设计周期需数百次迭代，耗时数天且极易陷入局部最优解。**本项目将此流程自动化、智能化。**

## 架构图

```
┌─────────────────────────────────────────────────────┐
│                   main.py (CLI 入口)                 │
│         解析命令行参数 → 编排优化流水线                │
└──────────┬──────────────────┬───────────────────────┘
           │                  │
           ▼                  ▼
┌──────────────────┐ ┌──────────────────────┐
│ core/encoder.py  │ │ config/settings.py   │
│ 参数编码/解码器    │ │ YAML 配置 → dataclass │
│ (连续→离散映射)   │ │ 频段/基板/约束条件     │
└────────┬─────────┘ └──────────┬───────────┘
         │                      │
         ▼                      ▼
┌──────────────────────────────────────┐
│          core/optimizer.py           │
│   AI 优化引擎 (PSO / GA / Bayesian)   │
│   ├── 种群初始化 (Latin Hypercube)    │
│   ├── 适应度评估 (代理模型加速)        │
│   └── 迭代进化 (自适应变异)            │
└──────────────┬───────────────────────┘
               │ 候选参数集 [x1, x2, ..., xn]
               ▼
┌──────────────────────────────────────┐
│      hfss_interface/script_runner.py │
│   HFSS Scripting API 自动化接口       │
│   ├── 构建3D模型 (VBScript)           │
│   ├── 提交仿真任务                     │
│   └── 提取 S11/增益/方向图数据          │
└──────────────┬───────────────────────┘
               │ 仿真结果 {S11, gain, efficiency}
               ▼
┌──────────────────────────────────────┐
│        core/evaluator.py             │
│   多目标适应度函数                     │
│   f = w1*gain - w2*S11_violation      │
│      - w3*size_penalty               │
└──────────────┬───────────────────────┘
               │ fitness score
               ▼
┌──────────────────────────────────────┐
│        输出: 最优参数集                │
│   最优增益 | S11带宽 | 效率 | 方向图    │
└──────────────────────────────────────┘
```

## 技术栈

| 模块 | 技术 | 说明 |
|------|------|------|
| 优化引擎 | scipy + 自定义 PSO/GA/Bayesian | 支持多算法切换与混合策略 |
| 参数编码 | numpy + pandas | 连续-离散空间映射，边界约束处理 |
| HFSS 接口 | win32com.client (COM) | 通过 COM 接口驱动 HFSS 自动建模仿真 |
| 配置管理 | PyYAML + dataclass | 类型安全的配置解析 |
| 日志系统 | logging + structlog | 结构化日志，支持 JSON 输出 |
| 测试框架 | pytest + pytest-cov | 单元测试 + 覆盖率报告 |

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 编辑配置（设置频段、基板参数等）
vim config.yaml

# 运行优化（默认 PSO 算法，50 代）
python main.py --algorithm pso --generations 50 --freq 0.9e9

# 使用贝叶斯优化（推荐小样本场景）
python main.py --algorithm bayesian --iterations 30 --freq 0.9e9

# 查看优化历史可视化
python main.py --plot-history results/pso_run_20260515/
```

## 项目结构

```
ai-antenna-optimizer/
├── main.py                    # CLI 入口 & 流水线编排
├── config.yaml                # 天线参数边界与优化配置
├── requirements.txt           # Python 依赖
├── .gitignore
├── README.md                  # 本文档
├── core/                      # 核心优化模块
│   ├── optimizer.py           # PSO/GA/Bayesian 优化引擎
│   ├── encoder.py             # 天线参数编解码器
│   └── evaluator.py           # 多目标适应度评估
├── hfss_interface/            # HFSS 仿真接口
│   └── script_runner.py       # COM 自动化建模与数据提取
├── config_mod/                # 配置管理
│   └── settings.py            # YAML → dataclass 解析
├── utils/
│   └── logger.py              # 结构化日志工具
└── tests/                     # 测试套件
    ├── test_optimizer.py      # 优化器单元测试
    ├── test_encoder.py        # 编解码器测试
    └── test_evaluator.py      # 适应度函数测试
```

## 目标应用

- **900MHz 微带八木天线** — 毕设核心课题
- 可扩展至其他平面天线类型（偶极子阵列、贴片天线等）

## License

MIT
