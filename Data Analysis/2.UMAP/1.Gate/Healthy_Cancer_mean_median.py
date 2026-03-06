#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: Healthy_Cancer.py
@time: 2025/3/3 14:23
"""
#**********************1.均值***********
import pandas as pd

# 读取数据
file_path = 'CP10_CP8_CP26_CP22_CP24_38feature.csv'  # 替换为你的文件路径
data = pd.read_csv(file_path)

# 筛选需要的特征列
features = ['WBC',
    'Neutrophils%', 'Lymphocytes%', 'Monocytes%', 'Eosinophils%', 'Basophils%',
    'CD4+TEMRA%', 'CD4+Tn%', 'CD4+Tcm%', 'CD4+Ttm%', 'CD4+Tem%',
    'Tregs%', 'CD4+Tm%', 'immature_NK_cells%', 'Mature_NK_cells%',
    'B_native%', 'B_memory%', 'CD8+TEMRA%', 'CD8+Tn%',
    'CD8+Tcm%', 'CD8+Ttm%', 'CD8+Tem%', 'CD8+Tm%'
]

# 分组计算均值
grouped = data.groupby('Disease_type')[features].mean()

# 将Healthy和Cancer的均值分别取出
healthy_mean = grouped.loc['healthy']
cancer_mean = grouped.loc[grouped.index != 'Healthy'].mean()

# 将结果保存为DataFrame
result = pd.DataFrame({
    'Feature': features,
    'Healthy Mean': healthy_mean,
    'Cancer Mean': cancer_mean
})

# 保存到CSV文件
result.to_csv('mean_values.csv', index=False)

# 输出结果
print(" HEALTHY MEAN:")
print(result[['Feature', 'Healthy Mean']])

print("\n CANCER MEAN:")
print(result[['Feature', 'Cancer Mean']])

#********************2.中位值************************
import pandas as pd

# 读取数据
file_path = 'CP10_CP8_CP26_CP22_CP24_38feature.csv'  # 替换为你的文件路径
data = pd.read_csv(file_path)

# 筛选需要的特征列
features = ['WBC',
    'Neutrophils%', 'Lymphocytes%', 'Monocytes%', 'Eosinophils%', 'Basophils%',
    'CD4+TEMRA%', 'CD4+Tn%', 'CD4+Tcm%', 'CD4+Ttm%', 'CD4+Tem%',
    'Tregs%', 'CD4+Tm%', 'immature_NK_cells%', 'Mature_NK_cells%',
    'B_native%', 'B_memory%', 'CD8+TEMRA%', 'CD8+Tn%',
    'CD8+Tcm%', 'CD8+Ttm%', 'CD8+Tem%', 'CD8+Tm%'
]

# 分组计算中位值
grouped = data.groupby('Disease_type')[features].median()

# 将Healthy和Cancer的中位值分别取出
healthy_median = grouped.loc['healthy']
cancer_median = grouped.loc[grouped.index != 'healthy'].median()

# 将结果保存为DataFrame
result = pd.DataFrame({
    'Feature': features,
    'Healthy Median': healthy_median,
    'Cancer Median': cancer_median
})

# 保存到CSV文件
result.to_csv('median_values.csv', index=False)

# 输出结果
print("HEALTHY MEDIAN:")
print(result[['Feature', 'Healthy Median']])

print("\nCANCER MEDIAN:")
print(result[['Feature', 'Cancer Median']])

