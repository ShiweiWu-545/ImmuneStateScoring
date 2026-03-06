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
dff.to_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv', index=False)


# #*****************************2.年龄与得分的均值相关性*****************************************************
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
import seaborn as sns

# 读取CSV文件
df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv')
df=df[df['Disease_type'] == 'healthy']
# 显示前几行，检查数据格式
print(df)
df = df.dropna(axis=0, how='any')
# 按照Age列进行分组，并计算每个年龄对应的score列的均值
age_score_mean = df.groupby('Age')['score'].mean().reset_index()

# 输出每个年龄对应的均值分数
print(age_score_mean)

# 计算Spearman相关性（均值数据）
corr_mean, p_value_mean = spearmanr(age_score_mean['Age'], age_score_mean['score'])
pearson_mean, p_value_pearson_mean = pearsonr(age_score_mean['Age'], age_score_mean['score'])

# 计算Spearman相关性（原始数据）
corr_original, p_value_original = spearmanr(df['Age'], df['score'])
pearson_original, p_value_pearson_original = pearsonr(df['Age'], df['score'])

# 输出Spearman相关系数和p值
print(f"Spearman correlation (Mean Data): {corr_mean}")
print(f"P-value (Mean Data): {p_value_mean}")
print(f"Spearman correlation (Original Data): {corr_original}")
print(f"P-value (Original Data): {p_value_original}")

# 创建图形窗口
plt.figure(figsize=(14, 6))

# 1. 原始数据散点图和线性拟合线
plt.subplot(1, 2, 1)  # 第一列图
sns.scatterplot(data=df, x='Age', y='score', color='blue', label='Original Data', alpha=0.6)
sns.regplot(data=df, x='Age', y='score', scatter=False, color='blue', line_kws={"color": "blue", "lw": 2, "ls": "--"})
plt.title('Original Data with Linear Fit', fontsize=16)
plt.xlabel('Age', fontsize=14)
plt.ylabel('Score', fontsize=14)

# 添加Spearman相关系数和p值的标注到原始数据图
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

# 设置坐标轴刻度字体大小
plt.tick_params(axis='both', labelsize=12)

# 2. 均值数据散点图和线性拟合线
plt.subplot(1, 2, 2)  # 第二列图
sns.scatterplot(data=age_score_mean, x='Age', y='score', color='red', label='Mean Scores', s=100, marker='X')
sns.regplot(data=age_score_mean, x='Age', y='score', scatter=False, color='red', line_kws={"color": "red", "lw": 2, "ls": "--"})
plt.title('Mean Scores by Age with Linear Fit', fontsize=16)
plt.xlabel('Age', fontsize=14)
plt.ylabel('Score', fontsize=14)

# 设置图例位置为右上角
plt.legend(loc='upper right')

# 添加Spearman相关系数和p值的标注到均值数据图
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

# 设置坐标轴刻度字体大小
plt.tick_params(axis='both', labelsize=12)

# 调整布局，防止图像重叠
plt.tight_layout()
plt.savefig('kmeans-38feature_age_score.jpg',dpi=300, bbox_inches='tight')
plt.savefig('kmeans-38feature_age_score.pdf',dpi=300, bbox_inches='tight')
# 显示图形
plt.show()

# 如果需要将均值结果保存为新的CSV文件
age_score_mean.to_csv('38pfeature_kmeans3-age_score_mean.csv', index=False)

#***************************2-1年龄与score（所有值）****************************************
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr, pearsonr
import matplotlib.pyplot as plt

# 读取CSV文件
df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv')
df = df[df['Disease_type'] == 'healthy']
df = df.dropna(axis=0, how='any')

# 计算Spearman相关性（原始数据）
corr_original, p_value_original = spearmanr(df['Age'], df['score'])
pearson_original, p_value_pearson_original = pearsonr(df['Age'], df['score'])

# 创建图形窗口
plt.figure(figsize=(7, 7))

# 绘制联合图，包含散点图和线性回归最佳拟合线，以及边缘直方图
g = sns.jointplot(x='Age', y='score', data=df,
                  kind='reg',  # 指定绘制回归线
                  truncate=False,  # 确保回归线覆盖整个数据范围
                  color='#6699CC',  # 指定颜色  #89CFF0淡蓝色  #6699CC蓝灰色
                  height=7,  # 图形高度
                  marginal_kws=dict(bins=25, fill=True))  # 边缘直方图参数

# 添加Spearman相关系数和p值的标注到图形
g.ax_joint.text(
    0.05,
    0.95,
    f'Spearman Corr: {corr_original:.4f}\nP-value: {p_value_original:.4e}',
    transform=g.ax_joint.transAxes,
    fontsize=14,
    verticalalignment='top',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.6, edgecolor='none'),
)
g.ax_joint.text(
    0.05,
    0.85,
    f'Pearson Corr: {pearson_original:.4f}\nPearson P-value: {p_value_pearson_original:.4e}',
    transform=g.ax_joint.transAxes,
    fontsize=14,
    verticalalignment='top',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.6, edgecolor='none'),
)
# 设置坐标刻度字体大小
plt.xticks(fontsize=14)  # x 轴刻度字体大小
plt.yticks(fontsize=14)  # y 轴刻度字体大小
# 设置x轴和y轴标签及其字体大小
g.set_axis_labels("Age", "Score", fontsize=16)  # 设置xlabel和ylabel以及字体大小
# 显示图形
plt.savefig('kmeans-38feature_age_score2-1.jpg',dpi=300, bbox_inches='tight')
plt.savefig('kmeans-38feature_age_score2-1.pdf',dpi=300, bbox_inches='tight')
plt.show()
#***************************2-2年龄与score（均值）****************************************
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
import seaborn as sns

# 读取CSV文件
df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv')
df = df[df['Disease_type'] == 'healthy']
df = df.dropna(axis=0, how='any')

# 按照Age列进行分组，并计算每个年龄对应的score列的均值
age_score_mean = df.groupby('Age')['score'].mean().reset_index()

# 输出每个年龄对应的均值分数
print(age_score_mean)

# 计算Spearman相关性（均值数据）
corr_mean, p_value_mean = spearmanr(age_score_mean['Age'], age_score_mean['score'])
pearson_mean, p_value_pearson_mean = pearsonr(age_score_mean['Age'], age_score_mean['score'])

# 输出Spearman相关系数和p值
print(f"Spearman correlation (Mean Data): {corr_mean}")
print(f"P-value (Mean Data): {p_value_mean}")

# 创建图形窗口
plt.figure(figsize=(8, 7))  # 调整图大小

# 设置背景样式
#sns.set(style='whitegrid')

# 绘制均值数据散点图和线性拟合线
sns.scatterplot(
    data=age_score_mean,
    x='Age',
    y='score',
    color='#1f77b4',  # 使用深蓝色
    label='Mean Scores',
    s=250,            # 点的大小
    marker='o',       # 使用圆圈作为标记
    alpha=0.6         # 设置透明度
)
sns.regplot(
    data=age_score_mean,
    x='Age',
    y='score',
    scatter=False,
    color='#1f77b4',
    line_kws={"color": "#1f77b4", "lw": 2, "ls": "--"}
)

# 添加标题和标签
#plt.title('Mean Scores by Age with Linear Fit', fontsize=16)
plt.xlabel('Age', fontsize=16)
plt.ylabel('Score', fontsize=16)

# 设置图例位置为右上角
plt.legend(loc='upper right')

# 添加Spearman相关系数和p值的标注到均值数据图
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
    0.85,
    f'Pearson Corr: {pearson_mean:.4f}\nPearson P-value: {p_value_pearson_mean:.4e}',
    transform=plt.gca().transAxes,
    fontsize=14,
    verticalalignment='top',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.6, edgecolor='none'),
)

# 设置坐标轴刻度字体大小
plt.tick_params(axis='both', labelsize=14)

# 显示图形
plt.tight_layout()
plt.savefig('38feature_age_score_mean2-2.jpg',dpi=300, bbox_inches='tight')
plt.savefig('38feature_age_score_mean2-2.pdf',dpi=300, bbox_inches='tight')
plt.show()


# ***************************2-3年龄与score（所有值）****************************************
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr
import matplotlib.pyplot as plt

# 读取CSV文件
df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv')
df = df[df['Disease_type'] == 'healthy']
df = df.dropna(axis=0, how='any')

# 计算Pearson相关性（原始数据）
corr_original, p_value_original = pearsonr(df['Age'], df['score'])

# 创建图形窗口
plt.figure(figsize=(7, 7))

# 绘制联合图，包含散点图和线性回归最佳拟合线，以及边缘直方图
g = sns.jointplot(x='Age', y='score', data=df,
                  kind='reg',  # 指定绘制回归线
                  truncate=False,  # 确保回归线覆盖整个数据范围
                  color='#6699CC',  # 指定颜色  #89CFF0淡蓝色  #6699CC蓝灰色
                  height=7,  # 图形高度
                  marginal_kws=dict(bins=25, fill=True))  # 边缘直方图参数

# 添加Pearson相关系数和p值的标注到图形
g.ax_joint.text(0.05, 0.95, f'Pearson Corr: {corr_original:.4f}', transform=g.ax_joint.transAxes, fontsize=14, verticalalignment='top')
g.ax_joint.text(0.05, 0.90, f'P-value: {p_value_original:.4e}', transform=g.ax_joint.transAxes, fontsize=14, verticalalignment='top')
# 设置坐标刻度字体大小
plt.xticks(fontsize=14)  # x 轴刻度字体大小
plt.yticks(fontsize=14)  # y 轴刻度字体大小
# 设置x轴和y轴标签及其字体大小
g.set_axis_labels("Age", "Score", fontsize=16)  # 设置xlabel和ylabel以及字体大小
# 显示图形
plt.savefig('kmeans-38feature_age_score2-3.jpg', dpi=300, bbox_inches='tight')
plt.savefig('kmeans-38feature_age_score2-3.pdf', dpi=300, bbox_inches='tight')
plt.show()

# ***************************2-4年龄与score（均值）Pearson****************************************
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import seaborn as sns

# 读取CSV文件
df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv')
df = df[df['Disease_type'] == 'healthy']
df = df.dropna(axis=0, how='any')

# 按照Age列进行分组，并计算每个年龄对应的score列的均值
age_score_mean = df.groupby('Age')['score'].mean().reset_index()

# 输出每个年龄对应的均值分数
print(age_score_mean)

# 计算Pearson相关性（均值数据）
corr_mean, p_value_mean = pearsonr(age_score_mean['Age'], age_score_mean['score'])

# 输出Pearson相关系数和p值
print(f"Pearson correlation (Mean Data): {corr_mean}")
print(f"P-value (Mean Data): {p_value_mean}")

# 创建图形窗口
plt.figure(figsize=(8, 7))  # 调整图大小

# 设置背景样式
# sns.set(style='whitegrid')

# 绘制均值数据散点图和线性拟合线
sns.scatterplot(
    data=age_score_mean,
    x='Age',
    y='score',
    color='#1f77b4',  # 使用深蓝色
    label='Mean Scores',
    s=250,            # 点的大小
    marker='o',       # 使用圆圈作为标记
    alpha=0.6         # 设置透明度
)
sns.regplot(
    data=age_score_mean,
    x='Age',
    y='score',
    scatter=False,
    color='#1f77b4',
    line_kws={"color": "#1f77b4", "lw": 2, "ls": "--"}
)

# 添加标题和标签
# plt.title('Mean Scores by Age with Linear Fit', fontsize=16)
plt.xlabel('Age', fontsize=16)
plt.ylabel('Score', fontsize=16)

# 设置图例位置为右上角
plt.legend(loc='upper right')

# 添加Pearson相关系数和p值的标注到均值数据图
plt.text(
    0.05, 0.95,
    f'Pearson Corr: {corr_mean:.4f}',
    transform=plt.gca().transAxes,
    fontsize=14,
    verticalalignment='top'
    # ,bbox=dict(facecolor='white', alpha=0.7)  # 添加背景框，提高可读性
)
plt.text(
    0.05, 0.88,
    f'P-value: {p_value_mean:.4e}',
    transform=plt.gca().transAxes,
    fontsize=14,
    verticalalignment='top',
    # bbox=dict(facecolor='white', alpha=0.7)
)

# 设置坐标轴刻度字体大小
plt.tick_params(axis='both', labelsize=14)

# 显示图形
plt.tight_layout()
plt.savefig('38feature_age_score_mean2-4.jpg', dpi=300, bbox_inches='tight')
plt.savefig('38feature_age_score_mean2-4.pdf', dpi=300, bbox_inches='tight')
plt.show()

#************************************3.聚类分组得分差异性分析**********************************
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

# 读取 CSV 文件
file_path = 'CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv'
df = pd.read_csv(file_path)
#df=df[df['Disease_type'] == 'healthy']
#print(df)
# 查看文件的前几行，确认数据结构
#print(df.head())

# 映射 category 0, 1, 2 为 'low', 'median', 'high'
category_mapping = {'group0': 'low', 'group1': 'median', 'group2': 'high'}#31feature

df['category_label'] = df['category'].map(category_mapping)

# 绘制箱线图，去掉异常值
plt.figure(figsize=(8, 6))  # 图形大小可以根据需要调整
sns.boxplot(x='category_label', y='score', data=df, order=['low', 'median', 'high'], showfliers=False, palette="Set2")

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

plt.savefig('kmeans-38feature_box.jpg',dpi=300, bbox_inches='tight')
plt.savefig('kmeans-38feature_box.pdf',dpi=300, bbox_inches='tight')
# 显示图形
plt.show()


#************************3-1添加三组之间的差异性结果************************
#************************************3.聚类分组得分差异性分析**********************************
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, kruskal,f_oneway

# 读取 CSV 文件
file_path = 'CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv'
df = pd.read_csv(file_path)
# df = df[df['Disease_type'] == 'healthy']
# print(df)
# # 查看文件的前几行，确认数据结构
# print(df.head())

# 映射 category 0, 1, 2 为 'low', 'median', 'high'
category_mapping = {'group0': 'group0', 'group1': 'group1', 'group2': 'group2'} # 31feature
df['category_label'] = df['category'].map(category_mapping)

# 绘制箱线图，去掉异常值
plt.figure(figsize=(8, 6))  # 图形大小可以根据需要调整
sns.boxplot(x='category_label', y='score', data=df, order=['group0', 'group1', 'group2'], showfliers=False,
            palette="Set2")

# 设置图形标题和标签
plt.xlabel('Category', fontsize=16)  # x 轴标签字体大小
plt.ylabel('Score', fontsize=16)     # y 轴标签字体大小

# 进行 Mann-Whitney U 检验
low_scores = df[df['category_label'] == 'group0']['score']
high_scores = df[df['category_label'] == 'group2']['score']
median_scores = df[df['category_label'] == 'group1']['score']

# Mann-Whitney U 检验：low vs high
stat_low_high, p_value_low_high = mannwhitneyu(low_scores, high_scores)

# Mann-Whitney U 检验：median vs high
stat_median_high, p_value_median_high = mannwhitneyu(median_scores, high_scores)

# # 进行 Kruskal-Wallis 检验
# stat_kruskal, p_value_kruskal = kruskal(low_scores, median_scores, high_scores)

# 进行 ANOVA 检验
stat_ANOVA, p_value_ANOVA = f_oneway(low_scores, median_scores, high_scores)

# 输出检验结果
print(f'Mann-Whitney U test (low vs high): statistic={stat_low_high}, p-value={p_value_low_high}')
print(f'Mann-Whitney U test (median vs high): statistic={stat_median_high}, p-value={p_value_median_high}')
#print(f'Kruskal-Wallis test: statistic={stat_kruskal}, p-value={p_value_kruskal}')
print(f'ANOVA test: F statistic={stat_ANOVA}, p-value={p_value_ANOVA}')
# 将 p 值格式化为科学计数法（小数点后 3 位）
p_value_low_high_text = f'p-value: {p_value_low_high:.3e}'
p_value_median_high_text = f'p-value: {p_value_median_high:.3e}'
#p_value_kruskal_text = f'p-value: {p_value_kruskal:.3e}'
p_value_ANOVA_text = f'ANOVA p-value: {p_value_ANOVA:.3e}'

# 画出箱线图后的差异性分析线条及 p 值
# 连接低（low）与高（high）之间的线条，并标注 p 值
plt.plot([0, 2], [max(df['score']) * 1.03, max(df['score']) * 1.03], color='black', lw=1.5)  # 横坐标为低和高类别的索引
plt.text(1, max(df['score']) * 1.05, p_value_low_high_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')

# 连接中（median）与高（high）之间的线条，并标注 p 值
plt.plot([1, 2], [max(df['score']) * 1.08, max(df['score']) * 1.08], color='black', lw=1.5)  # 横坐标为中和高类别的索引
plt.text(1.5, max(df['score']) * 1.10, p_value_median_high_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')

# 连接三组之间的线条，并标注 Kruskal-Wallis 检验的 p 值
plt.plot([0, 2], [max(df['score']) * 1.15, max(df['score']) * 1.15], color='black', lw=1.5)  # 横坐标为三组的索引
#plt.text(1, max(df['score']) * 1.17, p_value_kruskal_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')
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

plt.savefig('kmeans-38feature_box3-1.jpg',dpi=300, bbox_inches='tight')
plt.savefig('kmeans-38feature_box3-1.pdf',dpi=300, bbox_inches='tight')
# 显示图形
plt.show()

#*******************************low median high************************
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, kruskal, f_oneway

# 读取 CSV 文件
file_path = 'CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv'
df = pd.read_csv(file_path)
# df = df[df['Disease_type'] == 'healthy']
# print(df)
# # 查看文件的前几行，确认数据结构
# print(df.head())

# 映射 category 0, 1, 2 为 'high', 'median', 'low'
category_mapping = {'group0': 'low', 'group1': 'median', 'group2': 'high'}  # 31feature
df['category_label'] = df['category'].map(category_mapping)

# 绘制箱线图，去掉异常值
plt.figure(figsize=(8, 6))  # 图形大小可以根据需要调整
sns.boxplot(x='category_label', y='score', data=df, order=['low', 'median', 'high'], showfliers=False,
            palette="Set2")

# 设置图形标题和标签
plt.xlabel('Category', fontsize=16)  # x 轴标签字体大小
plt.ylabel('Score', fontsize=16)     # y 轴标签字体大小

# 进行 Mann-Whitney U 检验
high_scores = df[df['category_label'] == 'high']['score']
low_scores = df[df['category_label'] == 'low']['score']
median_scores = df[df['category_label'] == 'median']['score']

# Mann-Whitney U 检验：low vs high
stat_low_high, p_value_low_high = mannwhitneyu(low_scores, high_scores)

# Mann-Whitney U 检验：median vs high
stat_median_high, p_value_median_high = mannwhitneyu(median_scores, high_scores)

# 进行 Kruskal-Wallis 检验
# stat_kruskal, p_value_kruskal = kruskal(low_scores, median_scores, high_scores)

# 进行 ANOVA 检验
stat_ANOVA, p_value_ANOVA = f_oneway(low_scores, median_scores, high_scores)

# 输出检验结果
print(f'Mann-Whitney U test (low vs high): statistic={stat_low_high}, p-value={p_value_low_high}')
print(f'Mann-Whitney U test (median vs high): statistic={stat_median_high}, p-value={p_value_median_high}')
# print(f'Kruskal-Wallis test: statistic={stat_kruskal}, p-value={p_value_kruskal}')
print(f'ANOVA test: F statistic={stat_ANOVA}, p-value={p_value_ANOVA}')
# 将 p 值格式化为科学计数法（小数点后 3 位）
p_value_low_high_text = f'p-value: {p_value_low_high:.3e}'
p_value_median_high_text = f'p-value: {p_value_median_high:.3e}'
# p_value_kruskal_text = f'p-value: {p_value_kruskal:.3e}'
p_value_ANOVA_text = f'ANOVA p-value: {p_value_ANOVA:.3e}'

# 画出箱线图后的差异性分析线条及 p 值
# 连接低（low）与高（high）之间的线条，并标注 p 值
plt.plot([0, 2], [max(df['score']) * 1.03, max(df['score']) * 1.03], color='black', lw=1.5)  # 横坐标为低和高类别的索引
plt.text(1, max(df['score']) * 1.05, p_value_low_high_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')

# 连接中（median）与高（high）之间的线条，并标注 p 值
plt.plot([1, 2], [max(df['score']) * 1.08, max(df['score']) * 1.08], color='black', lw=1.5)  # 横坐标为中和高类别的索引
plt.text(1.5, max(df['score']) * 1.10, p_value_median_high_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')

# 连接三组之间的线条，并标注 Kruskal-Wallis 检验的 p 值
plt.plot([0, 2], [max(df['score']) * 1.15, max(df['score']) * 1.15], color='black', lw=1.5)  # 横坐标为三组的索引
# plt.text(1, max(df['score']) * 1.17, p_value_kruskal_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')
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

plt.savefig('kmeans-38feature_high_median_low.jpg',dpi=300, bbox_inches='tight')
plt.savefig('kmeans-38feature_high_median_low.pdf',dpi=300, bbox_inches='tight')
# 显示图形
plt.show()


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import f_oneway

# 读取 CSV 文件
file_path = 'CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3_score.csv'
df = pd.read_csv(file_path)
# df = df[df['Disease_type'] == 'healthy']

# 映射 category 0, 1, 2 为 'high', 'median', 'low'
category_mapping = {'group0': 'low', 'group1': 'median', 'group2': 'high'}  # 31feature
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

# 连接三组之间的线条，并标注 Kruskal-Wallis 检验的 p 值
plt.plot([0, 2], [max(df['score']) * 1.03, max(df['score']) * 1.03], color='black', lw=1.5)  # 横坐标为三组的索引
plt.text(1, max(df['score']) * 1.05, p_value_ANOVA_text, horizontalalignment='center', verticalalignment='center', fontsize=14, color='black')#,fontweight='bold'

# 修正短线位置
plt.plot([0, 0], [max(df['score']) * 1.01, max(df['score']) * 1.03], color='black', lw=1.5)  # 低类别左侧小短线
plt.plot([1, 1], [max(df['score']) * 1.01, max(df['score']) * 1.03], color='black', lw=1.5)  # 中类别左侧小短线
plt.plot([2, 2], [max(df['score']) * 1.01, max(df['score']) * 1.03], color='black', lw=1.5)  # 高类别右侧小短线

# 设置坐标刻度字体大小
plt.xticks(fontsize=14)  # x 轴刻度字体大小
plt.yticks(fontsize=14)  # y 轴刻度字体大小

plt.savefig('kmeans-38feature_high_median_low_ANOVA.jpg',dpi=300, bbox_inches='tight')
plt.savefig('kmeans-38feature_high_median_low_ANOVA.pdf',dpi=300, bbox_inches='tight')
# 显示图形
plt.show()