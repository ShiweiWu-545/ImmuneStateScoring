#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: age_index.py
@time: 2024/12/16 17:05
"""
import pandas as pd
from scipy.stats import spearmanr, pearsonr

# 读取 CSV 文件
df = pd.read_csv('CP10_CP8_CP26_CP24_60feature.csv')

# 筛选出 Disease_type 为 healthy 的数据
df_healthy = df[df['Disease_type'] == 'healthy']

# 删除 Age 列中没有数值的行
df_healthy = df_healthy.dropna(subset=['Age'])

# 定义所有需要计算相关性的特征列
columns_of_interest = [
    'Age', "WBC", "Neutrophils", "Lymphocytes", "Monocytes", "Eosinophils", "Basophils", "Neutrophils%", "Lymphocytes%", "Monocytes%", "Eosinophils%", "Basophils%", "NLR", "MLR", "ELR", "BLR", "T_cells", "B_cells", "NK_cells", "T_cells%", "B_cells%", "NK_cells%", "CD4+TEMRA", "CD4+Tn", "CD4+Tcm", "CD4+Ttm", "CD4+Tem", "Tregs", "CD4+Tm", "CD4+T", "immature_NK_cells", "Mature_NK_cells", "B_native", "B_memory", "CD8+T", "CD8+TEMRA", "CD8+Tn", "CD8+Tcm", "CD8+Ttm", "CD8+Tem", "CD8+Tm", "CD4+TEMRA%", "CD4+Tn%", "CD4+Tcm%", "CD4+Ttm%", "CD4+Tem%", "Tregs%", "CD4+Tm%", "CD4+T%", "immature_NK_cells%", "Mature_NK_cells%", "B_native%", "B_memory%", "CD8+T%", "CD8+TEMRA%", "CD8+Tn%", "CD8+Tcm%", "CD8+Ttm%", "CD8+Tem%", "CD8+Tm%", "CD4/CD8"
]

# 提取需要的数据
data = df_healthy[columns_of_interest]

# 初始化存储结果的列表
results = []

# 计算 Spearman 和 Pearson 相关性
for col in columns_of_interest[1:]:  # 跳过 Age 列
    spearman_corr, spearman_p = spearmanr(data['Age'], data[col])
    pearson_corr, pearson_p = pearsonr(data['Age'], data[col])
    results.append({
        'Feature': col,
        'Spearman Correlation': spearman_corr,
        'Spearman P-value': spearman_p,
        'Pearson Correlation': pearson_corr,
        'Pearson P-value': pearson_p
    })

# 将结果转换为 DataFrame
results_df = pd.DataFrame(results)

# 保存到 CSV 文件
results_df.to_csv('age_correlation_with_features.csv', index=False)

print("Correlation results have been saved to 'age_correlation_with_features.csv'")