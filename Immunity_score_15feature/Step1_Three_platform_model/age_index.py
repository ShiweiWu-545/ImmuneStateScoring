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
from scipy.stats import spearmanr

# 读取 CSV 文件
file_path = r'CP10_CP8_CP26_CP22_CP24_15feature.csv'
df = pd.read_csv(file_path)

# 筛选出 Disease_type 为 healthy 的数据
df_healthy = df[df['Disease_type'] == 'healthy']

# 删除 Age 列中没有数值的行
df_healthy = df_healthy.dropna(subset=['Age'])

# 选择需要计算相关性的列
columns_of_interest = [
    'Age', 'WBC', 'Neutrophils', 'Lymphocytes', 'Monocytes', 'Eosinophils', 'Basophils',
    'Neutrophils%', 'Lymphocytes%', 'Monocytes%', 'Eosinophils%', 'Basophils%', 'NLR', 'MLR',
    'ELR', 'BLR', 'B_cells', 'NK_cells', 'T_cells', 'CD4+TEMRA', 'CD4+Tn', 'CD4+Tcm', 'CD4+Ttm',
    'CD4+Tem', 'Tregs', 'CD4+Tm', 'CD4+T', 'B_cells%', 'NK_cells%', 'T_cells%', 'CD4+TEMRA%',
    'CD4+Tn%', 'CD4+Tcm%', 'CD4+Ttm%', 'CD4+Tem%', 'Tregs%', 'CD4+Tm%', 'CD4+T%',"immature_NK_cells%","Mature_NK_cells%","immature_NK_cells","Mature_NK_cells"

]

# 提取需要的数据
data = df_healthy[columns_of_interest]

# 计算 Spearman 相关性矩阵，仅计算 Age 与其他特征的相关性
corr, p_value = spearmanr(data, axis=0)

# 提取与 Age 相关的部分，找到其他特征与 Age 的相关性
age_corr = corr[:, 0]  # 第一列是与 Age 的相关性
age_p_value = p_value[:, 0]  # 对应的 p 值

# 将相关性和 p 值组合成 DataFrame
age_corr_df = pd.DataFrame({
    'Feature': columns_of_interest[1:],  # 不包括 Age 本身
    'Spearman Correlation': age_corr[1:],  # 不包括 Age 对自身的相关性
    'P-value': age_p_value[1:]  # 不包括 Age 对自身的 p 值
})

# 打印结果
print("Spearman Correlation with Age:")
print(age_corr_df)


