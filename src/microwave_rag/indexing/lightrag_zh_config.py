"""Chinese-physics customization for LightRAG entity/relation extraction.

LightRAG 1.4.16 fills its entity-extraction prompt from `addon_params`
and `lightrag.prompt.PROMPTS["entity_extraction_examples"]`. We provide
those values here so the extraction targets physics concepts instead of
the default novel-domain entities (Person/Organization/etc.).

Output rows that the LLM must produce per chunk:
  entity<|#|>NAME<|#|>TYPE<|#|>DESCRIPTION
  relation<|#|>SRC<|#|>TGT<|#|>KEYWORDS<|#|>DESCRIPTION
followed by a final <|COMPLETE|> marker.
"""
from __future__ import annotations


LANGUAGE = "Chinese"


ENTITY_TYPES_ZH: list[str] = [
    "物理量",       # 电压、阻抗、波长、频率、相位常数 等
    "电路元件",     # 电感、电容、传输线、波导、谐振腔 等
    "公式编号",     # (3.2.5)、(3-1) 等
    "数学符号",     # β、ω、Z₀、Γ、∇² 等
    "物理现象",     # 反射、谐振、驻波、群聚、空间电荷波 等
    "方法",         # 分离变量法、史密斯圆图、阻抗匹配、扰动法 等
    "单位",         # 欧姆、法拉、赫兹、伏特 等
]


# Few-shot examples in LightRAG's strict format. Use literal '{tuple_delimiter}'
# / '{completion_delimiter}' placeholders — LightRAG substitutes them at
# extraction time. The Entity_types preamble must enumerate the Chinese types.
_EX1 = """<Entity_types>
["物理量","电路元件","公式编号","数学符号","物理现象","方法","单位"]

<Input Text>
```
传输线的特性阻抗 $Z_0 = \\sqrt{L/C}$ 仅取决于传输线的几何结构与介质参数，与频率无关。式 (3.2.1) 给出了在无耗情况下的简化形式。当负载阻抗 $Z_L$ 与 $Z_0$ 相等时，反射系数 $\\Gamma$ 为零，传输线处于阻抗匹配状态。
```

<Output>
entity{tuple_delimiter}特性阻抗{tuple_delimiter}物理量{tuple_delimiter}传输线上电压与电流的比值，仅由传输线结构与介质决定，记作 Z_0。
entity{tuple_delimiter}传输线{tuple_delimiter}电路元件{tuple_delimiter}用于传输高频信号的导波结构，其特性阻抗由几何与介质决定。
entity{tuple_delimiter}负载阻抗{tuple_delimiter}物理量{tuple_delimiter}接在传输线末端的负载呈现的阻抗，记作 Z_L。
entity{tuple_delimiter}反射系数{tuple_delimiter}物理量{tuple_delimiter}入射波与反射波的复振幅之比，记作 Γ。
entity{tuple_delimiter}阻抗匹配{tuple_delimiter}方法{tuple_delimiter}通过使负载阻抗与特性阻抗相等以消除反射的技术。
entity{tuple_delimiter}(3.2.1){tuple_delimiter}公式编号{tuple_delimiter}给出无耗传输线特性阻抗简化形式的公式。
entity{tuple_delimiter}Z_0{tuple_delimiter}数学符号{tuple_delimiter}特性阻抗的常用记号。
entity{tuple_delimiter}Γ{tuple_delimiter}数学符号{tuple_delimiter}反射系数的常用记号。
relation{tuple_delimiter}特性阻抗{tuple_delimiter}传输线{tuple_delimiter}描述, 物理量归属{tuple_delimiter}特性阻抗是传输线的固有物理量。
relation{tuple_delimiter}阻抗匹配{tuple_delimiter}反射系数{tuple_delimiter}使...为零, 条件{tuple_delimiter}阻抗匹配条件下反射系数为零。
relation{tuple_delimiter}负载阻抗{tuple_delimiter}特性阻抗{tuple_delimiter}相等条件{tuple_delimiter}负载阻抗等于特性阻抗时实现阻抗匹配。
relation{tuple_delimiter}(3.2.1){tuple_delimiter}特性阻抗{tuple_delimiter}定义{tuple_delimiter}式 (3.2.1) 定义了无耗情况下的特性阻抗。
{completion_delimiter}

"""

_EX2 = """<Entity_types>
["物理量","电路元件","公式编号","数学符号","物理现象","方法","单位"]

<Input Text>
```
对于无耗传输线，相位常数 $\\beta = \\omega \\sqrt{LC}$，群速度 $v_g = d\\omega / d\\beta$。当工作频率远低于截止频率时，色散可以忽略，群速度近似等于相速度。式 (4-7) 给出了波导的截止频率。
```

<Output>
entity{tuple_delimiter}相位常数{tuple_delimiter}物理量{tuple_delimiter}电磁波在传输线上每单位长度产生的相位变化，记作 β。
entity{tuple_delimiter}群速度{tuple_delimiter}物理量{tuple_delimiter}波包能量传播的速度，定义为角频率对相位常数的导数。
entity{tuple_delimiter}相速度{tuple_delimiter}物理量{tuple_delimiter}电磁波等相位面的传播速度。
entity{tuple_delimiter}截止频率{tuple_delimiter}物理量{tuple_delimiter}波导能传播某模式的最低频率。
entity{tuple_delimiter}色散{tuple_delimiter}物理现象{tuple_delimiter}不同频率分量传播速度不同导致波形畸变的现象。
entity{tuple_delimiter}波导{tuple_delimiter}电路元件{tuple_delimiter}用于约束并引导电磁波传播的金属管道结构。
entity{tuple_delimiter}β{tuple_delimiter}数学符号{tuple_delimiter}相位常数的常用记号。
entity{tuple_delimiter}(4-7){tuple_delimiter}公式编号{tuple_delimiter}给出波导截止频率的公式。
relation{tuple_delimiter}群速度{tuple_delimiter}相位常数{tuple_delimiter}定义关系{tuple_delimiter}群速度由角频率对相位常数的导数定义。
relation{tuple_delimiter}群速度{tuple_delimiter}相速度{tuple_delimiter}近似关系, 低频条件{tuple_delimiter}远低于截止频率时群速度近似等于相速度。
relation{tuple_delimiter}色散{tuple_delimiter}群速度{tuple_delimiter}导致差异{tuple_delimiter}色散使不同频率分量的群速度不同。
relation{tuple_delimiter}截止频率{tuple_delimiter}波导{tuple_delimiter}属性{tuple_delimiter}截止频率是波导对特定模式的固有属性。
relation{tuple_delimiter}(4-7){tuple_delimiter}截止频率{tuple_delimiter}定义{tuple_delimiter}式 (4-7) 给出截止频率的计算式。
{completion_delimiter}

"""


EXAMPLES_ZH: list[str] = [_EX1, _EX2]
