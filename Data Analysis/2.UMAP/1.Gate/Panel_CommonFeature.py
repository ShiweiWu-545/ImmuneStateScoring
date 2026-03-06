#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: Panel_CommonFeature.py
@time: 2025/2/21 12:35
"""

# 定义每个 panel 的标记物
panel_cp10 = [
    "FSC-A", "FSC-H", "FSC-W", "SSC-A", "SSC-H", "SSC-W",
    "BB515-A", "CD14", "BV421-A", "CD193 CCR3", "BV510-A", "Viability",
    "BV605-A", "CD123", "BV650-A", "HLA-DR", "BV711-A", "CD3",
    "BV786-A", "CD45", "PE-A", "CD66b", "PE-CF594-A", "CD56",
    "PE-Cy5-A", "CD19", "PE-Cy7-A", "CD11c", "PerCP-Cy5-5-A", "CD13",
    "Time", "label"
]

panel_cp8 = [
    "FSC-A", "FSC-H", "FSC-W", "SSC-A", "SSC-H", "SSC-W",
    "BB515-A", "CD4", "BV421-A", "CXCR3", "BV510-A", "Viability",
    "BV605-A", "CD3", "BV650-A", "CD62L", "BV711-A", "CD27",
    "BV786-A", "CD45RA", "PE-A", "IL7RA", "PE-CF594-A", "CCR4",
    "PE-Cy5-A", "CD25", "PE-Cy7-A", "CXCR5", "PerCP-Cy5-5-A", "CCR6",
    "Time", "label"
]

panel_cp22 = [
    "FSC-A", "FSC-H", "FSC-W", "SSC-A", "SSC-H", "SSC-W",
    "BB515-A", "CD19", "BV421-A", "CD138", "BV510-A", "Viability",
    "BV605-A", "IgG", "BV650-A", "CD39", "BV711-A", "CD24",
    "BV786-A", "CD10", "PE-A", "IgA", "PE-CF594-A", "IgM",
    "PE-Cy5-A", "CD38", "PE-Cy7-A", "CD27", "PerCP-Cy5-5-A", "IgD",
    "Time", "label"
]

panel_cp24 = [
    "FSC-A", "FSC-H", "FSC-W", "SSC-A", "SSC-H", "SSC-W",
    "BB515-A", "CD27", "BV421-A", "CXCR3", "BV510-A", "Viability",
    "BV605-A", "CD3", "BV650-A", "CD62L", "BV711-A", "CD95",
    "BV786-A", "CD57", "PE-A", "CX3CR1", "PE-CF594-A", "PD-1",
    "PE-Cy5-A", "CD45RA", "PE-Cy7-A", "CXCR5", "PerCP-Cy5-5-A", "CD8",
    "Time", "label"
]

panel_cp26 = [
    "FSC-A", "FSC-H", "FSC-W", "SSC-A", "SSC-H", "SSC-W",
    "BB515-A", "CD45", "BV421-A", "CD16", "BV510-A", "Viability",
    "BV605-A", "NKG2A", "BV650-A", "CD158", "BV711-A", "NKG2C",
    "BV786-A", "CD57", "PE-A", "CD161", "PE-CF594-A", "CD56",
    "PE-Cy5-A", "CD107a", "PE-Cy7-A", "NKG2D", "PerCP-Cy5-5-A", "NKp44",
    "Time", "label"
]

# 将所有 panel 的标记物放入一个列表
panels = [panel_cp10, panel_cp8, panel_cp22, panel_cp24, panel_cp26]

# 找出所有 panel 的共同标记物
common_markers = set(panels[0]).intersection(*panels[1:])

# 输出共同标记物
print("Common markers across all panels:")
print(common_markers)