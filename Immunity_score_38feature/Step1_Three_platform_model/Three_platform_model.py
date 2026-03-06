#!/usr/bin/env python
# encoding: utf-8

import os
current_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_dir)


import math
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.gridspec as gridspec

#*******************************************4.38指标********************************************
import pandas as pd
import numpy as np

# 读取数据
df = pd.read_csv("CP10_CP8_CP26_CP22_CP24_train_dataset.csv")
#df = df[df['Disease_type'] == 'healthy']
data = df.iloc[:, 10:48]  # 更新为正确的列范围，包含37个特征
#df = df[df['Disease_type'] == 'healthy']

# 取对数
data = np.log(data + 1)
data = pd.DataFrame(data)
data.to_csv("CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1).csv")



# 计算均值和标准差
u = data.mean()
sig = data.std()

# 输出均值和标准差
print("均值：\n", u)
print("标准差：\n", sig)

# 读取数据并进行标准化
data = pd.read_csv("CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1).csv", encoding="gbk")
data = data.iloc[:, 1:39]  # 更新为正确的列范围，包含37个特征

# 定义正负Spearman Correlation的特征列表
positive_features = [ 'CD8+Tn%', 'B_naive%', 'CD8+T%',
    'B_cells%', 'CD4+Tn%', 'B_memory%', 'Tregs%', 'Lymphocytes', 'CD4+Ttm%', 'T_cells%',
     'CD8+Ttm%', 'Lymphocytes%', 'immature_NK_cells%',
    'CD4+T%', 'WBC', 'Neutrophils'
]#16
negative_features = [
    'Monocytes', 'Eosinophils', 'CD8+Tcm%', 'Monocytes%', 'Neutrophils%', 'Eosinophils%', 'NLR', 'ELR',
    'CD4+Tm%', 'CD4+Tem%', 'CD4+Tcm%', 'CD4+TEMRA%', 'Basophils',
    'Basophils%', 'MLR', 'CD8+Tm%', 'BLR',
    'CD8+TEMRA%', 'NK_cells%', 'Mature_NK_cells%',
    'CD8+Tem%', 'CD4/CD8'
]##22

output = []
# 根据三平台模型进行标准化
for i in range(0, len(data)):
    output_values = []
    for j, col in enumerate(data.columns):
        if col in positive_features:
            if data.iloc[i, j] <= u[j]:
                output_values.append(np.exp(-(data.iloc[i, j] - u[j]) ** 2 / (2 * sig[j] ** 2)) / 2)
            else:
                output_values.append(1 - np.exp(-(data.iloc[i, j] - u[j]) ** 2 / (2 * sig[j] ** 2)) / 2)
        elif col in negative_features:
            if data.iloc[i, j] <= u[j]:
                output_values.append(1 - np.exp(-(data.iloc[i, j] - u[j]) ** 2 / (2 * sig[j] ** 2)) / 2)
            else:
                output_values.append(np.exp(-(data.iloc[i, j] - u[j]) ** 2 / (2 * sig[j] ** 2)) / 2)
        else:
            # 对于未列出的特征，可以选择一个默认的处理方式
            output_values.append(data.iloc[i, j])  # 或者应用其他公式

    # 添加前十列原始数据
    donor = df.iloc[i][0]  # 假设第0列是Donor
    age = df.iloc[i][1]  # 假设第1列是Age
    sex = df.iloc[i][2]  # 假设第2列是Sex
    diagnosis = df.iloc[i][3]  # 假设第3列是Diagnosis
    disease_type = df.iloc[i][4]  # 假设第4列是Disease_type
    disease_group = df.iloc[i][5]  # 假设第5列是Disease_group
    therapy_status = df.iloc[i][6]  # 假设第6列是Therapy_status
    therapy_type = df.iloc[i][7]  # 假设第7列是Therapy_type
    therapy_line = df.iloc[i][8]  # 假设第8列是Therapy_line
    time_from_start = df.iloc[i][9]  # 假设第9列是Time_from_start

    output.append([donor, age, sex, diagnosis, disease_type, disease_group, therapy_status, therapy_type, therapy_line,
                   time_from_start] + output_values)

output_df = pd.DataFrame(output,
                         columns=["Donor", "Age", "Sex", "Diagnosis", "Disease_type", "Disease_group", "Therapy_status",
                                  "Therapy_type", "Therapy_line", "Time_from_start"] + data.columns.tolist())
output_df.to_csv("CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm.csv", index=False)

