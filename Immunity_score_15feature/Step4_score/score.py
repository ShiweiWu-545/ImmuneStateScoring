#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: score.py
@time: 2022/10/31 10:49
"""
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_dir)
import matplotlib.pyplot as plt
# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['Times New Roman']  # 用于显示中文'SimHei',
plt.rcParams['axes.unicode_minus'] = False  # 用于显示负号
import pandas as pd
import numpy as np
####    内部数据集16715个打分*******************************
dff = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3-1.csv', encoding='gbk')
#dff=dff[dff['Disease_type'] == 'healthy']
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
dff.to_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv', index=False)


# #*****************************2.年龄与得分的均值相关性*****************************************************

# *****************************2. Age vs score******************************
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
import seaborn as sns

# Read CSV
df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv')
df = df[df['Disease_type'] == 'healthy']
print(df)
df = df.dropna(axis=0, how='any')
age_score_mean = df.groupby('Age')['score'].mean().reset_index()

print(age_score_mean)

corr_mean, p_value_mean = spearmanr(age_score_mean['Age'], age_score_mean['score'])
pearson_mean, p_value_pearson_mean = pearsonr(age_score_mean['Age'], age_score_mean['score'])

corr_original, p_value_original = spearmanr(df['Age'], df['score'])
pearson_original, p_value_pearson_original = pearsonr(df['Age'], df['score'])

print(f"Spearman correlation (Mean Data): {corr_mean}")
print(f"P-value (Mean Data): {p_value_mean}")
print(f"Spearman correlation (Original Data): {corr_original}")
print(f"P-value (Original Data): {p_value_original}")

plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
sns.scatterplot(data=df, x='Age', y='score', color='blue', label='Original Data', alpha=0.6)
sns.regplot(data=df, x='Age', y='score', scatter=False, color='blue', line_kws={"color": "blue", "lw": 2, "ls": "--"})
plt.title('Original Data with Linear Fit', fontsize=16)
plt.xlabel('Age', fontsize=14)
plt.ylabel('Score', fontsize=14)

plt.text(
    0.05,
    0.95,
    f'Spearman Corr: {corr_original:.4f}\nP-value: {p_value_original:.4e}',
    transform=plt.gca().transAxes,
    fontsize=12,
    verticalalignment='top',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.6, edgecolor='none'),
)
plt.text(
    0.05,
    0.85,
    f'Pearson Corr: {pearson_original:.4f}\nPearson P-value: {p_value_pearson_original:.4e}',
    transform=plt.gca().transAxes,
    fontsize=12,
    verticalalignment='top',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.6, edgecolor='none'),
)

plt.tick_params(axis='both', labelsize=12)

plt.subplot(1, 2, 2)
sns.scatterplot(data=age_score_mean, x='Age', y='score', color='red', label='Mean Scores', s=100, marker='X')
sns.regplot(data=age_score_mean, x='Age', y='score', scatter=False, color='red', line_kws={"color": "red", "lw": 2, "ls": "--"})
plt.title('Mean Scores by Age with Linear Fit', fontsize=16)
plt.xlabel('Age', fontsize=14)
plt.ylabel('Score', fontsize=14)
plt.legend(loc='upper right')

plt.text(
    0.05,
    0.95,
    f'Spearman Corr: {corr_mean:.4f}\nP-value: {p_value_mean:.4e}',
    transform=plt.gca().transAxes,
    fontsize=12,
    verticalalignment='top',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.6, edgecolor='none'),
)
plt.text(
    0.05,
    0.85,
    f'Pearson Corr: {pearson_mean:.4f}\nPearson P-value: {p_value_pearson_mean:.4e}',
    transform=plt.gca().transAxes,
    fontsize=12,
    verticalalignment='top',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.6, edgecolor='none'),
)

plt.tick_params(axis='both', labelsize=12)

plt.tight_layout()
plt.savefig('15feature_age_score.jpg', dpi=300)
plt.show()

age_score_mean.to_csv('15feature_kmeans3-age_score_mean.csv', index=False)

# ***************************2-1 Age vs score*******************************
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr, pearsonr

df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv')
df = df[df['Disease_type'] == 'healthy']
df = df.dropna(axis=0, how='any')

corr_original, p_value_original = spearmanr(df['Age'], df['score'])
pearson_original, p_value_pearson_original = pearsonr(df['Age'], df['score'])

plt.figure(figsize=(8, 7))

g = sns.jointplot(x='Age', y='score', data=df,
                  kind='reg',
                  truncate=False,
                  color='#6699CC',
                  height=7,
                  marginal_kws=dict(bins=25, fill=True))

g.ax_joint.text(
    0.05,
    0.95,
    f'Spearman Corr: {corr_original:.4f}\nP-value: {p_value_original:.4e}',
    transform=g.ax_joint.transAxes,
    fontsize=12,
    verticalalignment='top',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.6, edgecolor='none'),
)
g.ax_joint.text(
    0.05,
    0.85,
    f'Pearson Corr: {pearson_original:.4f}\nPearson P-value: {p_value_pearson_original:.4e}',
    transform=g.ax_joint.transAxes,
    fontsize=12,
    verticalalignment='top',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.6, edgecolor='none'),
)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
g.set_axis_labels('Age', 'Score', fontsize=16)
plt.savefig('15feature_age_score2-1.jpg', dpi=300)
plt.show()

# ***************************2-2 Age vs score*******************************
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
import seaborn as sns

df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv')
df = df[df['Disease_type'] == 'healthy']
df = df.dropna(axis=0, how='any')

age_score_mean = df.groupby('Age')['score'].mean().reset_index()
print(age_score_mean)

corr_mean, p_value_mean = spearmanr(age_score_mean['Age'], age_score_mean['score'])
pearson_mean, p_value_pearson_mean = pearsonr(age_score_mean['Age'], age_score_mean['score'])

print(f"Spearman correlation (Mean Data): {corr_mean}")
print(f"P-value (Mean Data): {p_value_mean}")

plt.figure(figsize=(8, 7))

sns.scatterplot(
    data=age_score_mean,
    x='Age',
    y='score',
    color='#1f77b4',
    label='Mean Scores',
    s=250,
    marker='o',
    alpha=0.6
)
sns.regplot(
    data=age_score_mean,
    x='Age',
    y='score',
    scatter=False,
    color='#1f77b4',
    line_kws={"color": "#1f77b4", "lw": 2, "ls": "--"}
)

plt.xlabel('Age', fontsize=16)
plt.ylabel('Score', fontsize=16)

plt.legend(loc='upper right')

plt.text(
    0.05,
    0.95,
    f'Spearman Corr: {corr_mean:.4f}\nP-value: {p_value_mean:.4e}',
    transform=plt.gca().transAxes,
    fontsize=14,
    verticalalignment='top',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.6, edgecolor='none'),
)
plt.text(
    0.05,
    0.81,
    f'Pearson Corr: {pearson_mean:.4f}\nPearson P-value: {p_value_pearson_mean:.4e}',
    transform=plt.gca().transAxes,
    fontsize=14,
    verticalalignment='top',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.6, edgecolor='none'),
)

plt.tick_params(axis='both', labelsize=14)

plt.tight_layout()
plt.savefig('15feature_age_score_mean2-2.jpg', dpi=300)
plt.show()

#age_score_mean.to_csv('15feature_kmeans3-age_score_mean.csv', index=False)
#************************************3.聚类分组得分差异性分析**********************************
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

# 读取 CSV 文件
file_path = 'CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv'
df = pd.read_csv(file_path)
df=df[df['Disease_type'] == 'healthy']
print(df)
# 查看文件的前几行，确认数据结构
print(df.head())

# 映射 category 0, 1, 2 为 'low', 'median', 'high'
category_mapping = {'group0': 'group0', 'group1': 'group1', 'group2': 'group2'}  #15feature

df['category_label'] = df['category'].map(category_mapping)
# 计算每组的中位值
median_values = df.groupby('category_label')['score'].median()
print("Median values for each group:")
print(median_values)
# 绘制箱线图，去掉异常值
plt.figure(figsize=(8, 6))  # 图形大小可以根据需要调整
sns.boxplot(x='category_label', y='score', data=df, order=['group0', 'group1', 'group2'], showfliers=False, palette="Set2")

# 设置图形标题和标签
plt.xlabel('Category', fontsize=16)  # x 轴标签字体大小
plt.ylabel('Score', fontsize=16)     # y 轴标签字体大小

# 进行 Mann-Whitney U 检验
low_scores = df[df['category_label'] == 'group0']['score']
high_scores = df[df['category_label'] == 'group1']['score']
median_scores = df[df['category_label'] == 'group2']['score']

# Mann-Whitney U 检验：low vs high
stat_low_high, p_value_low_high = mannwhitneyu(low_scores, high_scores)

# Mann-Whitney U 检验：median vs high
stat_median_high, p_value_median_high = mannwhitneyu(median_scores, high_scores)

# 输出检验结果
print(f'Mann-Whitney U test (low vs high): statistic={stat_low_high}, p-value={p_value_low_high}')
print(f'Mann-Whitney U test (median vs high): statistic={stat_median_high}, p-value={p_value_median_high}')

# 将 p 值格式化为科学计数法（小数点后 3 位）
p_value_low_high_text = f'p-value: {p_value_low_high:.3e}'
p_value_median_high_text = f'p-value: {p_value_median_high:.3e}'

# 画出箱线图后的差异性分析线条及 p 值
# 连接低（low）与高（high）之间的线条，并标注 p 值
plt.plot([0, 2], [max(df['score']) * 1.03, max(df['score']) * 1.03], color='black', lw=1.5)  # 横坐标为低和高类别的索引
plt.text(1, max(df['score']) * 1.05, p_value_low_high_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')

# 连接中（median）与高（high）之间的线条，并标注 p 值
plt.plot([1, 2], [max(df['score']) * 1.08, max(df['score']) * 1.08], color='black', lw=1.5)  # 横坐标为中和高类别的索引
plt.text(1.5, max(df['score']) * 1.10, p_value_median_high_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')

# 修正短线位置
# 低和高之间的横线加小短线
plt.plot([0, 0], [max(df['score']) * 1.01, max(df['score']) * 1.03], color='black', lw=1.5)  # 低类别左侧小短线
plt.plot([2, 2], [max(df['score']) * 1.01, max(df['score']) * 1.03], color='black', lw=1.5)  # 高类别右侧小短线

# 中和高之间的横线加小短线
plt.plot([1, 1], [max(df['score']) * 1.06, max(df['score']) * 1.08], color='black', lw=1.5)  # 中类别左侧小短线
plt.plot([2, 2], [max(df['score']) * 1.06, max(df['score']) * 1.08], color='black', lw=1.5)  # 高类别右侧小短线

# 设置坐标刻度字体大小
plt.xticks(fontsize=14)  # x 轴刻度字体大小
plt.yticks(fontsize=14)  # y 轴刻度字体大小

plt.savefig('15feature_box.jpg',dpi=300)
# 显示图形
plt.show()


#************************3-1添加三组之间的差异性结果************************
#************************************3.聚类分组得分差异性分析**********************************
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, kruskal, f_oneway

# 读取 CSV 文件
file_path = 'CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv'
df = pd.read_csv(file_path)
df = df[df['Disease_type'] == 'healthy']

# 检查数据中是否存在缺失值
print("Missing values:\n", df.isnull().sum())

# 映射 category 0, 1, 2 为 'low', 'median', 'high'
category_mapping = {'group0': 'low', 'group1': 'median', 'group2': 'high'}  # 15feature

# 检查 category 列的唯一值
print("Unique values in 'category':", df['category'].unique())

# 映射 category 到 category_label
df['category_label'] = df['category'].map(category_mapping)

# 检查映射后的 category_label 是否存在缺失值
print("Missing values in 'category_label':", df['category_label'].isnull().sum())

# 如果存在缺失值，可以删除或填充
df = df.dropna(subset=['category_label'])

# 绘制箱线图，去掉异常值
plt.figure(figsize=(8, 6))  # 图形大小可以根据需要调整
sns.boxplot(x='category_label', y='score', data=df, order=['low', 'median', 'high'], showfliers=False,
            palette="Set2")

# 设置图形标题和标签
plt.xlabel('Category', fontsize=16)  # x 轴标签字体大小
plt.ylabel('Score', fontsize=16)     # y 轴标签字体大小

# 进行 Mann-Whitney U 检验
low_scores = df[df['category_label'] == 'low']['score']
high_scores = df[df['category_label'] == 'high']['score']
median_scores = df[df['category_label'] == 'median']['score']

# Mann-Whitney U 检验：low vs high
stat_low_high, p_value_low_high = mannwhitneyu(low_scores, high_scores)

# Mann-Whitney U 检验：median vs high
stat_median_high, p_value_median_high = mannwhitneyu(median_scores, high_scores)

# 进行 ANOVA 检验
stat_ANOVA, p_value_ANOVA = f_oneway(low_scores, median_scores, high_scores)

# 输出检验结果
print(f'Mann-Whitney U test (low vs high): statistic={stat_low_high}, p-value={p_value_low_high}')
print(f'Mann-Whitney U test (median vs high): statistic={stat_median_high}, p-value={p_value_median_high}')
print(f'ANOVA test: F statistic={stat_ANOVA}, p-value={p_value_ANOVA}')

# 将 p 值格式化为科学计数法（小数点后 3 位）
p_value_low_high_text = f'p-value: {p_value_low_high:.3e}'
p_value_median_high_text = f'p-value: {p_value_median_high:.3e}'
p_value_ANOVA_text = f'ANOVA p-value: {p_value_ANOVA:.3e}'

# 画出箱线图后的差异性分析线条及 p 值
# 连接低（low）与高（high）之间的线条，并标注 p 值
plt.plot([0, 2], [max(df['score']) * 1.03, max(df['score']) * 1.03], color='black', lw=1.5)  # 横坐标为低和高类别的索引
plt.text(1, max(df['score']) * 1.05, p_value_low_high_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')

# 连接中（median）与高（high）之间的线条，并标注 p 值
plt.plot([1, 2], [max(df['score']) * 1.08, max(df['score']) * 1.08], color='black', lw=1.5)  # 横坐标为中和高类别的索引
plt.text(1.5, max(df['score']) * 1.10, p_value_median_high_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')

# 连接三组之间的线条，并标注 ANOVA 检验的 p 值
plt.plot([0, 2], [max(df['score']) * 1.15, max(df['score']) * 1.15], color='black', lw=1.5)  # 横坐标为三组的索引
plt.text(1, max(df['score']) * 1.17, p_value_ANOVA_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')

# 修正短线位置
# 低和高之间的横线加小短线
plt.plot([0, 0], [max(df['score']) * 1.01, max(df['score']) * 1.03], color='black', lw=1.5)  # 低类别左侧小短线
plt.plot([2, 2], [max(df['score']) * 1.01, max(df['score']) * 1.03], color='black', lw=1.5)  # 高类别右侧小短线

# 中和高之间的横线加小短线
plt.plot([1, 1], [max(df['score']) * 1.06, max(df['score']) * 1.08], color='black', lw=1.5)  # 中类别左侧小短线
plt.plot([2, 2], [max(df['score']) * 1.06, max(df['score']) * 1.08], color='black', lw=1.5)  # 高类别右侧小短线

# 三组之间的横线加小短线
plt.plot([0, 0], [max(df['score']) * 1.13, max(df['score']) * 1.15], color='black', lw=1.5)  # 低类别左侧小短线
plt.plot([1, 1], [max(df['score']) * 1.13, max(df['score']) * 1.15], color='black', lw=1.5)  # 中类别左侧小短线
plt.plot([2, 2], [max(df['score']) * 1.13, max(df['score']) * 1.15], color='black', lw=1.5)  # 高类别右侧小短线

# 设置坐标刻度字体大小
plt.xticks(fontsize=14)  # x 轴刻度字体大小
plt.yticks(fontsize=14)  # y 轴刻度字体大小

plt.savefig('15feature_box3-1.jpg',dpi=300)
# 显示图形
plt.show()

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import f_oneway

# 读取 CSV 文件
file_path = 'CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv'
df = pd.read_csv(file_path)
df = df[df['Disease_type'] == 'healthy']

# 检查数据中是否存在缺失值
print("Missing values:\n", df.isnull().sum())

# 映射 category 0, 1, 2 为 'low', 'median', 'high'
category_mapping = {'group0': 'low', 'group1': 'median', 'group2': 'high'}  # 15feature

# 检查 category 列的唯一值
print("Unique values in 'category':", df['category'].unique())

# 映射 category 到 category_label
df['category_label'] = df['category'].map(category_mapping)

# 检查映射后的 category_label 是否存在缺失值
print("Missing values in 'category_label':", df['category_label'].isnull().sum())

# 如果存在缺失值，可以删除或填充
df = df.dropna(subset=['category_label'])

# 绘制箱线图，去掉异常值
plt.figure(figsize=(8, 6))  # 图形大小可以根据需要调整
sns.boxplot(x='category_label', y='score', data=df, order=['low', 'median', 'high'], showfliers=False,
            palette="Set2")

# 设置图形标题和标签
plt.xlabel('Category', fontsize=16)  # x 轴标签字体大小
plt.ylabel('Score', fontsize=16)     # y 轴标签字体大小

# 提取三组的分数
low_scores = df[df['category_label'] == 'low']['score']
median_scores = df[df['category_label'] == 'median']['score']
high_scores = df[df['category_label'] == 'high']['score']

# 进行 ANOVA 检验
stat_ANOVA, p_value_ANOVA = f_oneway(low_scores, median_scores, high_scores)

# 输出检验结果
print(f'ANOVA test: F statistic={stat_ANOVA}, p-value={p_value_ANOVA}')

# 将 p 值格式化为科学计数法（小数点后 3 位）
p_value_ANOVA_text = f'ANOVA p-value: {p_value_ANOVA:.3e}'

# 连接三组之间的线条，并标注 ANOVA 检验的 p 值
plt.plot([0, 2], [max(df['score']) * 1.03, max(df['score']) * 1.03], color='black', lw=1.5)  # 横坐标为三组的索引
plt.text(1, max(df['score']) * 1.05, p_value_ANOVA_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')

# 修正短线位置
# 三组之间的横线加小短线
plt.plot([0, 0], [max(df['score']) * 1.01, max(df['score']) * 1.03], color='black', lw=1.5)  # 低类别左侧小短线
plt.plot([1, 1], [max(df['score']) * 1.01, max(df['score']) * 1.03], color='black', lw=1.5)  # 中类别左侧小短线
plt.plot([2, 2], [max(df['score']) * 1.01, max(df['score']) * 1.03], color='black', lw=1.5)  # 高类别右侧小短线

# 设置坐标刻度字体大小
plt.xticks(fontsize=14)  # x 轴刻度字体大小
plt.yticks(fontsize=14)  # y 轴刻度字体大小

plt.savefig('15feature_box3-1-1.jpg',dpi=300)
# 显示图形
plt.show()

##**************************************low median high*****************************************
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import f_oneway

# 读取 CSV 文件
file_path = 'CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv'
df = pd.read_csv(file_path)
df = df[df['Disease_type'] == 'healthy']

# 映射 category 0, 1, 2 为 'low', 'median', 'high'
category_mapping = {'group0': 'low', 'group1': 'median', 'group2': 'high'}  #15feature

df['category_label'] = df['category'].map(category_mapping)

# 绘制箱线图，去掉异常值
plt.figure(figsize=(8, 6))  # 图形大小可以根据需要调整
sns.boxplot(x='category_label', y='score', data=df, order=['low', 'median', 'high'], showfliers=False,
            palette="Set2")

# 设置图形标题和标签
plt.xlabel('Immune Status', fontsize=16)  # x 轴标签字体大小
plt.ylabel('Score', fontsize=16)     # y 轴标签字体大小

# 提取数据
low_scores = df[df['category_label'] == 'low']['score']
median_scores = df[df['category_label'] == 'median']['score']
high_scores = df[df['category_label'] == 'high']['score']

# 进行 ANOVA 检验
stat_ANOVA, p_value_ANOVA = f_oneway(low_scores, median_scores, high_scores)

# 输出检验结果
print(f'ANOVA test: F statistic={stat_ANOVA}, p-value={p_value_ANOVA}')
# 将 p 值格式化为科学计数法（小数点后 3 位）
p_value_ANOVA_text = f'ANOVA p-value: {p_value_ANOVA:.3e}'

# 连接三组之间的线条，并标注 ANOVA 检验的 p 值
plt.plot([0, 2], [max(df['score']) * 1.03, max(df['score']) * 1.03], color='black', lw=1.5)  # 横坐标为三组的索引
plt.text(1, max(df['score']) * 1.05, p_value_ANOVA_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')

# 修正短线位置
plt.plot([0, 0], [max(df['score']) * 1.01, max(df['score']) * 1.03], color='black', lw=1.5)  # 低类别左侧小短线
plt.plot([1, 1], [max(df['score']) * 1.01, max(df['score']) * 1.03], color='black', lw=1.5)  # 中类别左侧小短线
plt.plot([2, 2], [max(df['score']) * 1.01, max(df['score']) * 1.03], color='black', lw=1.5)  # 高类别右侧小短线

# 设置坐标刻度字体大小
plt.xticks(fontsize=14)  # x 轴刻度字体大小
plt.yticks(fontsize=14)  # y 轴刻度字体大小

plt.savefig('15feature_low_median_high_ANOVA.jpg',dpi=300)
# 显示图形
plt.show()















# #**************4.Healthy与cancer组score的差异性分析*************************
# import pandas as pd
# import seaborn as sns
# import matplotlib.pyplot as plt
# from scipy.stats import mannwhitneyu
#
# # 读取 CSV 文件
# file_path = 'CP10_CP8_CP26_15feature_log(x+1)_norm_classified-EM-GMM-3_score.csv'
# df = pd.read_csv(file_path)
#
# # 确保 'Disease_type' 列包含 'epithelial' 和 'SARCOMA' 类别
# print(df['Disease_type'].unique())
#
# # 将 'epithelial' 和 'SARCOMA' 合并为 'other' 类别
# df['Disease_type'] = df['Disease_type'].replace(['epithelial', 'SARCOMA'], 'disease')
#
# # 筛选出 'Disease_type' 为 'healthy' 的数据和其他类别的数据
# healthy_df = df[df['Disease_type'] == 'healthy']
# other_df = df[df['Disease_type'] == 'disease']
#
# # 绘制箱线图，选择一个科研论文常用的色调
# plt.figure(figsize=(8, 6))
# sns.boxplot(x='Disease_type', y='score', data=df, order=['healthy', 'disease'], showfliers=False,
#             palette="Set2")  # 选择一个适合科研的颜色调色板
#
# # 设置图形标题和标签
# plt.xlabel('Disease Type', fontsize=18)#, weight='bold'
# plt.ylabel('Score', fontsize=18)
#
# # 进行 Mann-Whitney U 检验
# healthy_scores = healthy_df['score']
# other_scores = other_df['score']
#
# # Mann-Whitney U 检验：healthy vs other
# stat, p_value = mannwhitneyu(healthy_scores, other_scores)
#
# # 输出检验结果
# print(f'Mann-Whitney U test (healthy vs disease): statistic={stat}, p-value={p_value}')
#
# # 将 p 值格式化为科学计数法（小数点后 3 位）
# p_value_text = f'p-value: {p_value:.3e}'
#
# # 画出箱线图后的差异性分析线条及 p 值
# plt.plot([0, 1], [max(df['score']) * 1.03, max(df['score']) * 1.03], color='black', lw=1.5)
# plt.text(0.5, max(df['score']) * 1.04, p_value_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')
#
# # 设置纵坐标刻度间隔为 0.1
# plt.yticks(fontsize=16)
# plt.gca().yaxis.set_major_locator(plt.MultipleLocator(0.1))  # 设置刻度间隔为0.1
# # 低和高之间的横线加小短线
# plt.plot([0, 0], [max(df['score']) * 1.01, max(df['score']) * 1.03], color='black', lw=1.5)  # 低类别左侧小短线
# plt.plot([1, 1], [max(df['score']) * 1.01, max(df['score']) * 1.03], color='black', lw=1.5)  # 高类别右侧小短线
#
# # 设置坐标刻度字体大小并加粗
# plt.xticks(fontsize=16)
# plt.yticks(fontsize=16)#, weight='bold'
#
# # 保存图像
# plt.savefig('disease_type_box.jpg',dpi=300)
#
# # 显示图像
# plt.show()
