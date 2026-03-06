#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: test_immunity_score.py
@time: 2022/9/21 19:02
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

# 设置显示中文
# plt.rcParams['font.sans-serif'] = ['SimHei'] # 指定默认字体
# plt.rcParams['axes.unicode_minus']=False     # 正常显示负号
# 设置字体为 Times New Roman，增大字体并加粗

# plt.rcParams['font.family'] = 'Times New Roman'
# plt.rcParams['font.size'] = 13  # 设置字体大小
# plt.rcParams['font.weight'] = 'bold'  # 设置字体加粗
#############1.取对数并保存
# 读取数据
df = pd.read_csv("Independent_verification_CP10_CP8_CP26_CP22_CP24_38feature_cancer.csv")
data = df.iloc[:, 10:48]  # 更新为正确的列范围，包含37个特征
# 取对数
data = np.log(data + 1)
data = pd.DataFrame(data)
data.to_csv("Independent_verification_CP10_CP8_CP26_CP22_CP24_38feature_cancer_log(x+1).csv")

# # # # # # # #****************************2.归一化********************************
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
    'BLR': 0.026625,
    'T_cells%': 3.187237,
    'B_cells%': 1.346472,
    'NK_cells%': 1.370587,
    'CD4+TEMRA%': 0.226425,
    'CD4+Tn%': 1.878586,
    'CD4+Tcm%': 1.747791,
    'CD4+Ttm%': 0.938180,
    'CD4+Tem%': 0.538169,
    'Tregs%': 0.645116,
    'CD4+Tm%': 2.218717,
    'CD4+T%': 2.799639,
    'immature_NK_cells%': 0.067163,
    'Mature_NK_cells%': 1.353201,
    'B_naive%': 1.024635,
    'B_memory%': 0.716330,
    'CD8+T%': 1.974179,
    'CD8+TEMRA%': 0.648294,
    'CD8+Tn%': 1.221736,
    'CD8+Tcm%': 0.570841,
    'CD8+Ttm%': 0.629024,
    'CD8+Tem%': 0.099116,
    'CD8+Tm%': 1.373775,
    'CD4/CD8': 1.282800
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
    'BLR': 0.020981,
    'T_cells%': 0.481745,
    'B_cells%': 0.434248,
    'NK_cells%': 0.513055,
    'CD4+TEMRA%': 0.318119,
    'CD4+Tn%': 0.603836,
    'CD4+Tcm%': 0.516426,
    'CD4+Ttm%': 0.358559,
    'CD4+Tem%': 0.303810,
    'Tregs%': 0.267266,
    'CD4+Tm%': 0.521856,
    'CD4+T%': 0.504933,
    'immature_NK_cells%': 0.056415,
    'Mature_NK_cells%': 0.515489,
    'B_naive%': 0.435784,
    'B_memory%': 0.303418,
    'CD8+T%': 0.509581,
    'CD8+TEMRA%': 0.585305,
    'CD8+Tn%': 0.514741,
    'CD8+Tcm%': 0.289436,
    'CD8+Ttm%': 0.320018,
    'CD8+Tem%': 0.118424,
    'CD8+Tm%': 0.542464,
    'CD4/CD8': 0.328400
}


# 读取数据并进行标准化
data = pd.read_csv("Independent_verification_CP10_CP8_CP26_CP22_CP24_38feature_cancer_log(x+1).csv", encoding="gbk")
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
output_df.to_csv("Independent_verification_CP10_CP8_CP26_CP22_CP24_38feature_cancer_log(x+1)_norm.csv", index=False)

# #
# # # # # # # # #
# # # # # #
# # # # # ################*********************3.打分********************************
# # #

import pandas as pd
import numpy as np
####    内部数据集16715个打分*******************************
dff = pd.read_csv('Independent_verification_CP10_CP8_CP26_CP22_CP24_38feature_cancer_log(x+1)_norm.csv', encoding='gbk')
# 显示前几行，检查数据格式
print(dff)
df = dff.iloc[:, 10:48]

# 读取mean_feature_importance.csv文件中的mean列作为权重w
weights_df = pd.read_csv('38pfeature_kmeans-3-mean_feature_importance.csv')
w = weights_df['mean'].tolist()

scores = []  # 存储每个样本的score值
for i in range(len(df)):
    score = sum(w[j] * df.iloc[i, j] for j in range(len(w)))
    scores.append(score)

dff['score'] = scores  # 添加一列score
# 将结果保存到shuju_PCT_log(x+1)_norm_classified_score.csv文件中
dff.to_csv('Independent_verification_CP10_CP8_CP26_CP22_CP24_38feature_cancer_log(x+1)_norm_score.csv', index=False)


#*************pearson******************************8
# #独立验证集sci证明画图
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import numpy as np
import seaborn as sns


data = pd.read_csv('Independent_verification_CP10_CP8_CP26_CP22_CP24_38feature_cancer_log(x+1)_norm_score.csv', encoding="gbk")
data = data.dropna(axis=0, how='any')
corr, p = pearsonr(data['Age'], data['score'])

print("pearson相关性系数为：", corr)
print("p值为：", p)

sns.lmplot(x="Age", y="score", data=data, ci=None,
           scatter_kws={ 'marker': 's', 'alpha': 0.7,'s':200},
           line_kws={'color': 'red'})
# 设置坐标轴标签
# plt.xlabel('age',fontsize=16, weight='bold')
# plt.ylabel('score', fontsize=16, weight='bold')
plt.xlabel('Age',fontsize=16)
plt.ylabel('Score', fontsize=16)
plt.legend([f'Pearson,r={corr:.3f},p={p:.3e}'],fontsize=12)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
# plt.xlabel('age',fontsize=14)
# plt.ylabel('score',fontsize=14)
# #plt.legend(fontsize=16)
# 设置图像四周边框
ax = plt.gca()
ax.spines['top'].set_visible(True)
ax.spines['right'].set_visible(True)


# 保存并显示图像
plt.savefig("Independent_verification_score_pearson.jpeg", dpi=300, bbox_inches='tight')
plt.savefig("Independent_verification_score_pearson.pdf", dpi=300, bbox_inches='tight')
plt.show()



#*********************************************癌症age-score相关性*************************
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import seaborn as sns

# 加载数据
data = pd.read_csv('Independent_verification_CP10_CP8_CP26_CP22_CP24_38feature_cancer_log(x+1)_norm_score.csv', encoding="gbk")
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
plt.xlabel('Age', fontsize=14)
plt.ylabel('Score', fontsize=14)

# 添加图例
plt.legend([f'Spearman, r={corr:.3f},p={p:.3e}'], fontsize=12)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

# 设置图像四周边框
ax = plt.gca()
ax.spines['top'].set_visible(True)
ax.spines['right'].set_visible(True)

# 保存并显示图像
plt.savefig("Independent_verification_score__spearman.jpeg", dpi=300, bbox_inches='tight')
plt.savefig("Independent_verification_score__spearman.pdf", dpi=300, bbox_inches='tight')
plt.show()



#********************************癌症箱线图******************************************
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import f_oneway

# 加载数据
data = pd.read_csv('Independent_verification_CP10_CP8_CP26_CP22_CP24_38feature_cancer_log(x+1)_norm_score.csv', encoding="gbk")
data = data.dropna(axis=0, how='any')

# 根据 age 分组
data['age_group'] = data['Age'].apply(lambda age: '>60' if age > 60 else '<=60')

# 提取两组数据
group_le60 = data[data['age_group'] == '<=60']['score']
group_gt60 = data[data['age_group'] == '>60']['score']

# 进行 ANOVA 检验
stat, p_value = f_oneway(group_le60, group_gt60)
p_value_text = f'ANOVA p-value: {p_value:.3e}'

# 绘制箱线图并添加统计结果
plt.figure(figsize=(8, 6))
sns.boxplot(x='age_group', y='score', data=data, showfliers=False, palette="Set2")

# 设置坐标轴标签
plt.xlabel('Age Group (years)', fontsize=16)#, weight='bold'
plt.ylabel('Score', fontsize=16)#, weight='bold'

# 添加 ANOVA p-value 标注
max_score = data['score'].max()
# 绘制横线
plt.plot([-0.2, 1.2], [max_score * 1.03, max_score * 1.03], color='black', lw=1.5)
# 绘制小竖线
plt.plot([-0.2, -0.2], [max_score * 1.02, max_score * 1.03], color='black', lw=1.5)
plt.plot([1.2, 1.2], [max_score * 1.02, max_score * 1.03], color='black', lw=1.5)
# 添加 p 值文本
plt.text(0.5, max_score * 1.05, p_value_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')

# 设置刻度字体
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)

# 设置图像边框
ax = plt.gca()

# 保存并显示图像
plt.savefig("age_group_score_analysis.jpg", dpi=300, bbox_inches='tight')
plt.savefig("age_group_score_analysis.pdf", dpi=300, bbox_inches='tight')
plt.show()

# 输出 ANOVA 结果
print(f'ANOVA test between age groups (>60years and <=60years): F statistic={stat}, p-value={p_value}')
print(p_value_text)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import f_oneway

# 加载数据
data = pd.read_csv('Independent_verification_CP10_CP8_CP26_CP22_CP24_38feature_cancer_log(x+1)_norm_score.csv', encoding="gbk")
data = data.dropna(axis=0, how='any')

# 根据 age 分为三个组
bins = [0, 40, 60, float('inf')]
labels = ['<40', '41-60', '>60']
data['age_group'] = pd.cut(data['Age'], bins=bins, labels=labels)

# 提取三组数据
group_lt40 = data[data['age_group'] == '<40']['score']
group_40_60 = data[data['age_group'] == '41-60']['score']
group_gt60 = data[data['age_group'] == '>60']['score']

# 进行 ANOVA 检验
stat, p_value = f_oneway(group_lt40, group_40_60, group_gt60)
p_value_text = f'ANOVA p-value: {p_value:.3e}'

# 绘制箱线图并添加统计结果
plt.figure(figsize=(8, 6))
sns.boxplot(x='age_group', y='score', data=data, showfliers=False, palette="Set2", order=['<40', '41-60', '>60'])

# 设置坐标轴标签
plt.xlabel('Age Group (years)', fontsize=16)#, weight='bold'
plt.ylabel('Score', fontsize=16)#, weight='bold'

# 添加 ANOVA p-value 标注
max_score = data['score'].max()
positions = [0, 1, 2]  # 箱线图的三个分组的横坐标位置
# 绘制横线
plt.plot([positions[0], positions[-1]], [max_score * 1.03, max_score * 1.03], color='black', lw=1.5)
# 绘制小竖线
plt.plot([positions[0], positions[0]], [max_score * 1.02, max_score * 1.03], color='black', lw=1.5)
plt.plot([positions[-1], positions[-1]], [max_score * 1.02, max_score * 1.03], color='black', lw=1.5)
# 添加 p 值文本
plt.text((positions[0] + positions[-1]) / 2, max_score * 1.05, p_value_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')

# 设置刻度字体
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)

# 设置图像边框
ax = plt.gca()


# 保存并显示图像
plt.savefig("age_group_score_analysis_three_groups.jpg", dpi=300, bbox_inches='tight')
plt.savefig("age_group_score_analysis_three_groups.pdf", dpi=300, bbox_inches='tight')
plt.show()

# 输出 ANOVA 结果
print(f'ANOVA test between three age groups (<40, 41-60, >60): F statistic={stat}, p-value={p_value}')
print(p_value_text)

