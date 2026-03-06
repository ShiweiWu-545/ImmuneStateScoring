#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: CP10_CP8_CP26_val_dataset_healthy.py
@time: 2025/1/19 22:06
"""

import pandas as pd
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.gridspec as gridspec

# 设置显示中文
# plt.rcParams['font.sans-serif'] = ['SimHei'] # 指定默认字体
# plt.rcParams['axes.unicode_minus']=False     # 正常显示负号

#############1.取对数并保存
# 读取数据
df = pd.read_csv("CP10_CP8_CP26_CP22_CP24_val_dataset.csv")
data = df.iloc[:, 10:25]  # 更新为正确的列范围，包含37个特征
# 取对数
data = np.log(data + 1)
data = pd.DataFrame(data)
data.to_csv("CP10_CP8_CP26_CP22_CP24_val_dataset_log(x+1).csv")

# # # # # # # #****************************2.归一化********************************

# 新的均值和标准差
mean = {
    'WBC': 12.029638,
    'Neutrophils': 11.474179,
    'Lymphocytes': 10.811159,
    'Monocytes': 8.681739,
    'Eosinophils': 8.220751,
    'Basophils': 6.945833,
    'Neutrophils%': 4.067815,
    'Lymphocytes%': 3.424076,
    'Monocytes%': 1.531686,
    'Eosinophils%': 1.239521,
    'Basophils%': 0.529841,
    'NLR': 1.136038,
    'MLR': 0.131506,
    'ELR': 0.103786,
    'BLR': 0.026625
}
std = {
    'WBC': 0.505848,
    'Neutrophils': 0.670945,
    'Lymphocytes': 0.595490,
    'Monocytes': 0.664374,
    'Eosinophils': 0.905387,
    'Basophils': 0.785278,
    'Neutrophils%': 0.286394,
    'Lymphocytes%': 0.442969,
    'Monocytes%': 0.394295,
    'Eosinophils%': 0.537668,
    'Basophils%': 0.234615,
    'NLR': 0.471632,
    'MLR': 0.086797,
    'ELR': 0.111672,
    'BLR': 0.020981
}

# 读取数据并进行标准化
data = pd.read_csv("CP10_CP8_CP26_CP22_CP24_val_dataset_log(x+1).csv", encoding="gbk")
data = data.iloc[:, 1:16]  # 更新为正确的列范围，包含37个特征

# 定义正负Spearman Correlation的特征列表
positive_features = ['Lymphocytes', 'Lymphocytes%','WBC', 'Neutrophils']
negative_features = ['Monocytes', 'Eosinophils', 'Monocytes%', 'Neutrophils%',
                     'Eosinophils%','NLR', 'ELR', 'Basophils', 'Basophils%','MLR', 'BLR']

output = []
# 根据三平台模型进行标准化
for i in range(0, len(data)):
    output_values = []
    for j, col in enumerate(data.columns):
        if col in positive_features:
            if data.iloc[i, j] <= mean[col]:
                output_values.append(np.exp(-(data.iloc[i, j] - mean[col]) ** 2 / (2 * std[col] ** 2)) / 2)
            else:
                output_values.append(1 - np.exp(-(data.iloc[i, j] - mean[col]) ** 2 / (2 * std[col] ** 2)) / 2)
        elif col in negative_features:
            if data.iloc[i, j] <= mean[col]:
                output_values.append(1 - np.exp(-(data.iloc[i, j] - mean[col]) ** 2 / (2 * std[col] ** 2)) / 2)
            else:
                output_values.append(np.exp(-(data.iloc[i, j] - mean[col]) ** 2 / (2 * std[col] ** 2)) / 2)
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
output_df.to_csv("CP10_CP8_CP26_CP22_CP24_val_dataset_log(x+1)_norm.csv", index=False)

# #
# # # # # # # # #
# # # # # #
# # # # # ################*********************3.打分********************************
# # #

import pandas as pd
import numpy as np
####    内部数据集16715个打分*******************************
dff = pd.read_csv('CP10_CP8_CP26_CP22_CP24_val_dataset_log(x+1)_norm.csv', encoding='gbk')
# 显示前几行，检查数据格式
print(dff)
df = dff.iloc[:, 10:25]

# 读取mean_feature_importance.csv文件中的mean列作为权重w
weights_df = pd.read_csv('15feature_kmeans-3-mean_feature_importance.csv')
w = weights_df['mean'].tolist()

scores = []  # 存储每个样本的score值
for i in range(len(df)):
    score = sum(w[j] * df.iloc[i, j] for j in range(len(w)))
    scores.append(score)

dff['score'] = scores  # 添加一列score
# 将结果保存到shuju_PCT_log(x+1)_norm_classified_score.csv文件中
dff.to_csv('CP10_CP8_CP26_CP22_CP24_val_dataset_log(x+1)_norm_score.csv', index=False)



# #独立验证集sci证明画图
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import numpy as np
import seaborn as sns


data = pd.read_csv('CP10_CP8_CP26_CP22_CP24_val_dataset_log(x+1)_norm_score.csv', encoding="gbk")
data = data.dropna(axis=0, how='any')
corr, p = pearsonr(data['Age'], data['score'])

print("pearson相关性系数为：", corr)
print("p值为：", p)

sns.lmplot(x="Age", y="score", data=data, ci=None,
           scatter_kws={ 'marker': 's', 'alpha': 0.7,'s':200},
           line_kws={'color': 'red'})
# 设置坐标轴标签
plt.xlabel('Age',fontsize=16)
plt.ylabel('Score',fontsize=16)
plt.legend([f'Pearson,r={corr:.3f},p={p:.3e}'],fontsize=14)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
# plt.xlabel('age',fontsize=14)
# plt.ylabel('score',fontsize=14)
# #plt.legend(fontsize=16)
# 设置图像四周边框
ax = plt.gca()
ax.spines['top'].set_visible(True)
ax.spines['right'].set_visible(True)


# 保存并显示图像
plt.savefig("CP10_CP8_CP26_CP22_CP24_val_dataset_log(x+1)_norm_score.jpeg", dpi=300, bbox_inches='tight')
plt.show()

##spearman
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import seaborn as sns

# 加载数据
data = pd.read_csv('CP10_CP8_CP26_CP22_CP24_val_dataset_log(x+1)_norm_score.csv', encoding="gbk")
data = data.dropna(axis=0, how='any')

# 计算 Spearman 相关性系数和 p 值
corr, p = spearmanr(data['Age'], data['score'])

print("Spearman 相关性系数为：", corr)
print("p值为：", p)

# 绘制散点图和回归线
sns.lmplot(x="Age", y="score", data=data, ci=None,
           scatter_kws={'marker': 's', 'alpha': 0.7, 's': 200},
           line_kws={'color': 'red'})

# 设置坐标轴标签
plt.xlabel('Age', fontsize=16)
plt.ylabel('Score', fontsize=16)

# 添加图例
plt.legend([f'Spearman, r={corr:.3f},p={p:.3e}'], fontsize=14)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)

# 设置图像四周边框
ax = plt.gca()
ax.spines['top'].set_visible(True)
ax.spines['right'].set_visible(True)

# 保存并显示图像
plt.savefig("CP10_CP8_CP26_CP22_CP24_val_dataset_log(x+1)_norm_score_spearman.jpeg", dpi=300, bbox_inches='tight')
plt.show()