"""Chinese-physics customization for LightRAG entity/relation extraction.

Domain-tuned for the microwave physics textbook (chapter 3 on 空间电荷波 theory
and beyond). Provides:
  - Strict 7-type ontology (no LLM-invented types like UNKNOWN/other)
  - 6 chapter-style few-shot examples covering chunk archetypes:
      derivation chain, definition, device application, assumption,
      intro/overview, citation-skip
  - STRONG_CONSTRAINTS prompt to inject into system_prompt at extract time

Output rows that the LLM must produce per chunk:
  entity<|#|>NAME<|#|>TYPE<|#|>DESCRIPTION
  relation<|#|>SRC<|#|>TGT<|#|>KEYWORDS<|#|>DESCRIPTION
followed by a final <|COMPLETE|> marker.
"""
from __future__ import annotations


LANGUAGE = "Chinese"


# Strict 7-type ontology. STRONG_CONSTRAINTS forbids inventing new types.
ENTITY_TYPES_ZH: list[str] = [
    "物理量",       # 电压、阻抗、相位常数、电流密度 等
    "电路元件",     # 电感、波导、谐振腔、行波管、速调管、漂移管 等
    "公式编号",     # (3.2.5)、(3.7.39) — ALWAYS in (X.Y.Z) format
    "数学符号",     # β、ω、Z₀、Γ、∇² 等
    "物理现象",     # 反射、空间电荷波、群聚、速度调制 等
    "方法",         # 分离变量法、扰动法、小信号假定 等
    "单位",         # 欧姆、法拉、赫兹 等
]


# Constraints injected into the system_prompt during entity extraction.
# These complement the few-shot examples by stating rules explicitly so the
# LLM does not need to infer them inductively.
STRONG_CONSTRAINTS = """
重要约束（必须严格遵守，违反将被判为错误输出）：

1. 实体类型 ONLY 限于这 7 种之一：
   物理量 / 电路元件 / 公式编号 / 数学符号 / 物理现象 / 方法 / 单位
   严禁发明新类型如 "UNKNOWN"、"other"、"其他"、"方程"、"条件"、"作者"。
   遇到无法分类的实体（人名/期刊/图表/参考文献号），SKIP 不要抽取。

2. 公式编号必须统一使用 "(X.Y.Z)" 格式（带括号、无前缀）：
   ✅ 正确: (3.2.15)、(3.7.68)
   ❌ 错误: 3.2.15（裸数字）/ 公式(3.2.15) / 式(3.2.15) / 公式编号(3.2.15)

3. 不要把以下"元词"作为独立实体抽取（它们是分类术语而非具体实体）：
   方程 / 公式 / 物理量 / 数学符号 / 物理现象 / 电磁场量 / 电流分量 / 直流部分 / 系数

4. 概念命名规范：
   - 优先使用最简短的标准词形："电子注" 而不是 "电子流体模型"、"电子束"
   - 数学符号 (β/ω/k) 与对应物理量 (相位常数/角频率/波数) 分别作为不同实体，
     用 [符号表示] 关系连接，不要把符号当物理量抽取。
   - 同一概念的多种表述（"空间电荷波" vs "空间电荷波传播"）合并为同一实体。

5. SKIP 不抽取的内容：
   - 人名（Newton / 布兰奇 / 迈仑）
   - 期刊缩写（JAP / BSTJ / PIRE）
   - 图表号（图3.7 / 表3.2）
   - 参考文献号（〔35〕）
"""


# Few-shot examples in LightRAG's strict format. Use literal '{tuple_delimiter}'
# / '{completion_delimiter}' placeholders — LightRAG substitutes them via
# str.format() at extraction time. Any *other* literal braces (e.g. LaTeX
# {1z} or {{L/C}}) must be doubled as {{1z}} or {{{{L/C}}}} to avoid KeyError.

# EX1: 推导链 chunk — multi-formula derivation chain
_EX1_DERIVATION = """<Entity_types>
["物理量","电路元件","公式编号","数学符号","物理现象","方法","单位"]

<Input Text>
```
由式 (3.2.7), 方程 (3.2.5) 变成
∇²E_z - (β² - k²)E_z = -jβρ₁/ε₀ + jωμ₀J_{{1z}}      (3.2.9)
其中 k² = ω²ε₀μ₀ 是自由空间波数。
```

<Output>
entity{tuple_delimiter}(3.2.5){tuple_delimiter}公式编号{tuple_delimiter}有源波动方程，描述电场、电荷密度和电流密度的关系。
entity{tuple_delimiter}(3.2.7){tuple_delimiter}公式编号{tuple_delimiter}波动因子的偏导算子代换。
entity{tuple_delimiter}(3.2.9){tuple_delimiter}公式编号{tuple_delimiter}由(3.2.5)经(3.2.7)代入后得到的z分量交流方程。
entity{tuple_delimiter}β{tuple_delimiter}数学符号{tuple_delimiter}相位常数。
entity{tuple_delimiter}相位常数{tuple_delimiter}物理量{tuple_delimiter}电磁波在传输方向每单位长度产生的相位变化。
entity{tuple_delimiter}自由空间波数{tuple_delimiter}物理量{tuple_delimiter}自由空间中电磁波的波数，定义为 ω√(ε₀μ₀)。
entity{tuple_delimiter}k{tuple_delimiter}数学符号{tuple_delimiter}自由空间波数的常用记号。
relation{tuple_delimiter}(3.2.5){tuple_delimiter}(3.2.9){tuple_delimiter}推导关系{tuple_delimiter}通过(3.2.7)的代换从(3.2.5)推导出(3.2.9)。
relation{tuple_delimiter}(3.2.7){tuple_delimiter}(3.2.9){tuple_delimiter}代换工具{tuple_delimiter}(3.2.7)中的偏导算子代换被用于(3.2.9)的推导。
relation{tuple_delimiter}β{tuple_delimiter}相位常数{tuple_delimiter}符号表示{tuple_delimiter}β是相位常数的常用记号。
relation{tuple_delimiter}k{tuple_delimiter}自由空间波数{tuple_delimiter}符号表示{tuple_delimiter}k是自由空间波数的常用记号。
{completion_delimiter}

"""

# EX2: 概念定义 chunk — introduces 小信号假定 method + decomposition
_EX2_DEFINITION = """<Entity_types>
["物理量","电路元件","公式编号","数学符号","物理现象","方法","单位"]

<Input Text>
```
小信号假定下，电子注中物理量分为直流分量和扰动分量之和：
J = J₀ + J₁, ρ = ρ₀ + ρ₁, v = v₀ + v₁                   (3.2.6)
其中扰动远小于直流即 |A₁| << |A₀|。
```

<Output>
entity{tuple_delimiter}小信号假定{tuple_delimiter}方法{tuple_delimiter}将物理量分解为直流分量与扰动分量的线性化分析方法，要求扰动远小于直流。
entity{tuple_delimiter}直流分量{tuple_delimiter}物理量{tuple_delimiter}小信号分解中的稳态部分。
entity{tuple_delimiter}扰动分量{tuple_delimiter}物理量{tuple_delimiter}小信号分解中的小幅时变部分。
entity{tuple_delimiter}电流密度{tuple_delimiter}物理量{tuple_delimiter}单位面积电流，记作 J。
entity{tuple_delimiter}电荷密度{tuple_delimiter}物理量{tuple_delimiter}单位体积电荷量，记作 ρ。
entity{tuple_delimiter}电子速度{tuple_delimiter}物理量{tuple_delimiter}电子在电子注中的运动速度。
entity{tuple_delimiter}(3.2.6){tuple_delimiter}公式编号{tuple_delimiter}小信号分解的形式表达式。
relation{tuple_delimiter}小信号假定{tuple_delimiter}直流分量{tuple_delimiter}定义关系{tuple_delimiter}小信号假定将物理量分解出直流分量。
relation{tuple_delimiter}小信号假定{tuple_delimiter}扰动分量{tuple_delimiter}定义关系{tuple_delimiter}小信号假定将物理量分解出扰动分量。
relation{tuple_delimiter}小信号假定{tuple_delimiter}(3.2.6){tuple_delimiter}公式表达{tuple_delimiter}(3.2.6)是小信号假定的形式表达式。
{completion_delimiter}

"""

# EX3: 器件应用 chunk — devices using the theory
_EX3_DEVICE = """<Entity_types>
["物理量","电路元件","公式编号","数学符号","物理现象","方法","单位"]

<Input Text>
```
线性空间电荷波理论在行波管、速调管以及某些正交场器件中都能有效应用。
近年发展起来的自由电子激光的分析中也涉及空间电荷波。
```

<Output>
entity{tuple_delimiter}线性空间电荷波理论{tuple_delimiter}方法{tuple_delimiter}空间电荷波的线性近似分析理论。
entity{tuple_delimiter}空间电荷波{tuple_delimiter}物理现象{tuple_delimiter}电子注中由空间电荷不均匀分布引起的波动过程。
entity{tuple_delimiter}行波管{tuple_delimiter}电路元件{tuple_delimiter}利用电子注与电磁波连续相互作用的微波放大器件。
entity{tuple_delimiter}速调管{tuple_delimiter}电路元件{tuple_delimiter}利用电子注速度调制和群聚的微波放大器件。
entity{tuple_delimiter}正交场器件{tuple_delimiter}电路元件{tuple_delimiter}电场与磁场正交配置的微波器件。
entity{tuple_delimiter}自由电子激光{tuple_delimiter}电路元件{tuple_delimiter}利用相对论电子束产生相干辐射的器件。
relation{tuple_delimiter}行波管{tuple_delimiter}线性空间电荷波理论{tuple_delimiter}应用关系{tuple_delimiter}行波管分析需要应用线性空间电荷波理论。
relation{tuple_delimiter}速调管{tuple_delimiter}线性空间电荷波理论{tuple_delimiter}应用关系{tuple_delimiter}速调管分析需要应用线性空间电荷波理论。
relation{tuple_delimiter}自由电子激光{tuple_delimiter}空间电荷波{tuple_delimiter}涉及{tuple_delimiter}自由电子激光分析涉及空间电荷波。
relation{tuple_delimiter}线性空间电荷波理论{tuple_delimiter}空间电荷波{tuple_delimiter}研究对象{tuple_delimiter}线性空间电荷波理论是研究空间电荷波的理论框架。
{completion_delimiter}

"""

# EX4: 假设/边界条件 chunk
_EX4_ASSUMPTION = """<Entity_types>
["物理量","电路元件","公式编号","数学符号","物理现象","方法","单位"]

<Input Text>
```
本章假设有一无限大纵向磁场限制电子的横向运动。又假定电子注横截面密度均匀，
且不考虑直流空间电荷引起的电位降落（即假设有重正离子起中和作用）。
仅讨论单速注情况，即同一截面所有电子速度相同。
```

<Output>
entity{tuple_delimiter}纵向磁场{tuple_delimiter}电路元件{tuple_delimiter}沿电子注方向的强磁场，约束电子横向运动。
entity{tuple_delimiter}电子横向运动{tuple_delimiter}物理现象{tuple_delimiter}电子在垂直于注延伸方向的运动分量。
entity{tuple_delimiter}单速注{tuple_delimiter}物理现象{tuple_delimiter}电子注中同一截面所有电子速度相同的理想化假设。
entity{tuple_delimiter}电荷中和{tuple_delimiter}物理现象{tuple_delimiter}重正离子的存在使直流空间电荷被中和。
entity{tuple_delimiter}电子注{tuple_delimiter}电路元件{tuple_delimiter}由电子流构成的连续介质，其运动受电磁力控制。
relation{tuple_delimiter}纵向磁场{tuple_delimiter}电子横向运动{tuple_delimiter}约束作用{tuple_delimiter}纵向磁场限制电子的横向运动。
relation{tuple_delimiter}电子注{tuple_delimiter}单速注{tuple_delimiter}假设条件{tuple_delimiter}本章对电子注采用单速注假设。
relation{tuple_delimiter}电荷中和{tuple_delimiter}电子注{tuple_delimiter}假设条件{tuple_delimiter}电子注中假设直流空间电荷被中和。
{completion_delimiter}

"""

# EX5: 引言/概述 chunk — abstract concepts and causal chain
_EX5_INTRO = """<Entity_types>
["物理量","电路元件","公式编号","数学符号","物理现象","方法","单位"]

<Input Text>
```
设有一稳定运动的电子注，受到高频电磁力作用后发生新的运动状态。
这种变化首先引起电子注的速度调制和群聚，从而在电子注中产生空间电荷密度的不均匀分布。
另一方面，由于这种电荷密度的不均匀分布会出现空间电荷力，其结果就引起电子注中的波动过程。
```

<Output>
entity{tuple_delimiter}电子注{tuple_delimiter}电路元件{tuple_delimiter}由电子流构成的连续介质。
entity{tuple_delimiter}速度调制{tuple_delimiter}物理现象{tuple_delimiter}高频电磁力使电子注速度产生周期性变化。
entity{tuple_delimiter}群聚{tuple_delimiter}物理现象{tuple_delimiter}速度调制后电子在空间上聚集，导致密度起伏。
entity{tuple_delimiter}空间电荷密度{tuple_delimiter}物理量{tuple_delimiter}电子注中单位体积的电荷量分布。
entity{tuple_delimiter}空间电荷力{tuple_delimiter}物理量{tuple_delimiter}由不均匀空间电荷分布产生的库仑力。
entity{tuple_delimiter}空间电荷波{tuple_delimiter}物理现象{tuple_delimiter}电子注中由空间电荷力驱动的波动过程。
relation{tuple_delimiter}速度调制{tuple_delimiter}群聚{tuple_delimiter}因果关系{tuple_delimiter}速度调制导致电子在空间上群聚。
relation{tuple_delimiter}群聚{tuple_delimiter}空间电荷密度{tuple_delimiter}因果关系{tuple_delimiter}群聚导致空间电荷密度不均匀分布。
relation{tuple_delimiter}空间电荷密度{tuple_delimiter}空间电荷力{tuple_delimiter}产生关系{tuple_delimiter}空间电荷密度的不均匀分布产生空间电荷力。
relation{tuple_delimiter}空间电荷力{tuple_delimiter}空间电荷波{tuple_delimiter}驱动关系{tuple_delimiter}空间电荷力是空间电荷波的驱动机制。
{completion_delimiter}

"""

# EX6: 含参考文献 chunk — demonstrates SKIP behavior for authors / journals / figures
_EX6_SKIP_REFS = """<Entity_types>
["物理量","电路元件","公式编号","数学符号","物理现象","方法","单位"]

<Input Text>
```
Newton 在 JAP 1953 上的论文〔35〕首次给出了限制流的等离子体频率降低因子曲线，
布兰奇与迈仑随后在 BSTJ 1954 中将其推广到漂移管-电子注系统。详见图3.9。
```

<Output>
entity{tuple_delimiter}等离子体频率降低因子{tuple_delimiter}物理量{tuple_delimiter}有限尺寸电子注中等离子体频率相对无限大介质值的降低系数。
entity{tuple_delimiter}限制流{tuple_delimiter}物理现象{tuple_delimiter}受外部磁场约束的电子注流动模式。
entity{tuple_delimiter}漂移管{tuple_delimiter}电路元件{tuple_delimiter}电子束在其中无外加交变场而漂移的金属管。
relation{tuple_delimiter}限制流{tuple_delimiter}等离子体频率降低因子{tuple_delimiter}对应关系{tuple_delimiter}限制流情况下需使用对应的等离子体频率降低因子。
relation{tuple_delimiter}漂移管{tuple_delimiter}等离子体频率降低因子{tuple_delimiter}应用场景{tuple_delimiter}漂移管-电子注系统是等离子体频率降低因子的应用场景。
{completion_delimiter}

"""


EXAMPLES_ZH: list[str] = [
    _EX1_DERIVATION,
    _EX2_DEFINITION,
    _EX3_DEVICE,
    _EX4_ASSUMPTION,
    _EX5_INTRO,
    _EX6_SKIP_REFS,
]
