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
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_dir)

import pandas as pd
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.gridspec as gridspec

# # 设置显示中文
# plt.rcParams['font.sans-serif'] = ['SimHei'] # 指定默认字体
# plt.rcParams['axes.unicode_minus']=False     # 正常显示负号

#############1.取对数并保存
# 读取数据
df = pd.read_csv("external_val_dataset_cancer.csv")
data = df.iloc[:, 4:34]  # 更新为正确的列范围，包含37个特征
# 取对数
data = np.log(data + 1)
data = pd.DataFrame(data)
data.to_csv("external_val_dataset_cancer_log(x+1).csv")

# # # # # # # #****************************2.归一化********************************
mean = {
    'Neutrophils%': 4.075655,
    'Lymphocytes%': 3.399051,
    'Monocytes%': 1.536788,
    'Eosinophils%': 1.253300,
    'Basophils%': 0.528307,
    'NLR': 1.161652,
    'MLR': 0.137667,
    'ELR': 0.111587,
    'BLR': 0.027131,
    'T_cells%': 3.161937,
    'B_cells%': 1.328570,
    'NK_cells%': 1.355406,
    'CD4+TEMRA%': 0.227075,
    'CD4+Tn%': 1.857301,
    'CD4+Tcm%': 1.723235,
    'CD4+Tem%': 0.529631,
    'Tregs%': 0.635085,
    'CD4+Tm%': 2.194935,
    'CD4+T%': 2.773500,
    'immature_NK_cells%': 0.066560,
    'Mature_NK_cells%': 1.337964,
    'B_native%': 1.003062,
    'B_memory%': 0.711850,
    'CD8+T%': 1.951184,
    'CD8+TEMRA%': 0.639668,
    'CD8+Tn%': 1.199814,
    'CD8+Tcm%': 0.567077,
    'CD8+Tem%': 0.098863,
    'CD8+Tm%': 1.358947,
    'CD4/CD8': 1.283483,
}

std = {
    'Neutrophils%': 0.286930,
    'Lymphocytes%': 0.464832,
    'Monocytes%': 0.401872,
    'Eosinophils%': 0.541468,
    'Basophils%': 0.236839,
    'NLR': 0.494238,
    'MLR': 0.098100,
    'ELR': 0.135599,
    'BLR': 0.021179,
    'T_cells%': 0.503611,
    'B_cells%': 0.443724,
    'NK_cells%': 0.507385,
    'CD4+TEMRA%': 0.322281,
    'CD4+Tn%': 0.609323,
    'CD4+Tcm%': 0.536898,
    'CD4+Tem%': 0.303649,
    'Tregs%': 0.268359,
    'CD4+Tm%': 0.543394,
    'CD4+T%': 0.529303,
    'immature_NK_cells%': 0.055785,
    'Mature_NK_cells%': 0.509632,
    'B_native%': 0.445169,
    'B_memory%': 0.307722,
    'CD8+T%': 0.529741,
    'CD8+TEMRA%': 0.578834,
    'CD8+Tn%': 0.530763,
    'CD8+Tcm%': 0.299702,
    'CD8+Tem%': 0.118347,
    'CD8+Tm%': 0.548201,
    'CD4/CD8': 0.328899,
}


# 读取数据并进行标准化
data = pd.read_csv("external_val_dataset_cancer_log(x+1).csv", encoding="gbk")
data = data.iloc[:, 1:31]  # 更新为正确的列范围，包含32个特征

# 定义正负Spearman Correlation的特征列表
positive_features = [ 'CD8+Tn%', 'B_native%', 'CD8+T%',
    'B_cells%', 'CD4+Tn%', 'B_memory%', 'Tregs%',  'T_cells%',
     'Lymphocytes%', 'immature_NK_cells%',
]#13
negative_features = ['CD8+Tcm%', 'Monocytes%', 'Neutrophils%', 'Eosinophils%', 'NLR', 'ELR',
    'CD4+Tm%', 'CD4+Tem%', 'CD4+Tcm%', 'CD4+TEMRA%',
    'Basophils%', 'MLR', 'CD8+Tm%', 'BLR',
    'CD8+TEMRA%', 'NK_cells%', 'Mature_NK_cells%',
    'CD8+Tem%', 'CD4/CD8'
]##19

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
    ID = df.iloc[i][0]  # 假设第0列是Donor
    sex = df.iloc[i][1]  # 假设第1列是Age
    age = df.iloc[i][2]  # 假设第2列是Sex
    status = df.iloc[i][3]  # 假设第3列是Diagnosis


    output.append([ID,sex , age, status] + output_values)

output_df = pd.DataFrame(output,
                         columns=["ID", "Sex", "Age", "status",] + data.columns.tolist())
output_df.to_csv("external_val_dataset_cancer_log(x+1)_norm.csv", index=False)

# #
# # # # # # # # #
# # # # # #
# # # # # ################*********************3.打分********************************
# # #

import pandas as pd
import numpy as np
####    内部数据集16715个打分*******************************
dff = pd.read_csv('external_val_dataset_cancer_log(x+1)_norm.csv', encoding='gbk')
# 显示前几行，检查数据格式
print(dff)
df = dff.iloc[:, 4:34]

# 读取mean_feature_importance.csv文件中的mean列作为权重w
weights_df = pd.read_csv('38pfeature_kmeans-3-mean_feature_importance.csv')
w = weights_df['mean'].tolist()

scores = []  # 存储每个样本的score值
for i in range(len(df)):
    score = sum(w[j] * df.iloc[i, j] for j in range(len(w)))
    scores.append(score)

dff['score'] = scores  # 添加一列score
# 将结果保存到shuju_PCT_log(x+1)_norm_classified_score.csv文件中
dff.to_csv('external_val_dataset_cancer_log(x+1)_norm_score.csv', index=False)



# #独立验证集sci证明画图--************1.Pearson********************************
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import numpy as np
import seaborn as sns


data = pd.read_csv('external_val_dataset_cancer_log(x+1)_norm_score.csv', encoding="gbk")
data = data.dropna(axis=0, how='any')
print(data['Age'].head())  # 查看前几行
print(data['score'].head())

# 检查是否存在非数值
print(data['Age'].apply(lambda x: isinstance(x, (int, float))).all())  # 如果返回 False，说明有非数值
print(data['score'].apply(lambda x: isinstance(x, (int, float))).all())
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
plt.savefig("external_val_dataset_cancer_log(x+1)_norm_score.jpeg", dpi=300, bbox_inches='tight')
plt.show()

##********************************2.spearman***********************************
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import seaborn as sns

# 加载数据
data = pd.read_csv('external_val_dataset_cancer_log(x+1)_norm_score.csv', encoding="gbk")
data = data.dropna(axis=0, how='any')
data['Age'] = pd.to_numeric(data['Age'], errors='coerce')
data['score'] = pd.to_numeric(data['score'], errors='coerce')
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
plt.savefig("external_val_dataset_cancer_log(x+1)_norm_score_spearman.jpeg", dpi=300, bbox_inches='tight')
plt.savefig("external_val_dataset_cancer_log(x+1)_norm_score_spearman.pdf", dpi=300, bbox_inches='tight')

plt.show()