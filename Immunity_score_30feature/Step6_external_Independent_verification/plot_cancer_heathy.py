#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: plot_cancer_heathy.py
@time: 2025/1/22 14:50
"""
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_dir)

# #********************************4.不分年龄段（Cancer与Healthy）两个箱线图********************************
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

# 读取 CSV 文件
file_path = 'Val_healthy_cancer_score2.csv'
df = pd.read_csv(file_path)

# 提取数据
healthy_scores = df[df['status'] == 'Healthy']['score']
cancer_scores = df[df['status'] == 'Cancer']['score']
print(healthy_scores.describe())  # 查看健康组数据的基本统计信息
print(cancer_scores.describe())   # 查看癌症组数据的基本统计信息
# 进行 Mann-Whitney U 检验
stat, p_value = mannwhitneyu(healthy_scores, cancer_scores)
p_value_text = f'Mann-Whitney U test p-value: {p_value:.3e}'

# 绘制箱线图并添加统计结果
plt.figure(figsize=(8, 6))
sns.boxplot(x='status', y='score', data=df, showfliers=False, palette="Set2")

# 设置图形标题和标签
plt.xlabel('Group', fontsize=16)
plt.ylabel('Score', fontsize=16)

# 添加统计结果标注
max_score = df['score'].max()
# 绘制横线
plt.plot([0, 1], [max_score * 1.03, max_score * 1.03], color='black', lw=1.5)
# 绘制小竖线
plt.plot([0, 0], [max_score * 1.02, max_score * 1.03], color='black', lw=1.5)
plt.plot([1, 1], [max_score * 1.02, max_score * 1.03], color='black', lw=1.5)
# 添加 p 值文本
plt.text(0.5, max_score * 1.05, p_value_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')

# 设置纵坐标刻度间隔为 0.1
plt.gca().yaxis.set_major_locator(plt.MultipleLocator(0.1))  # 设置刻度间隔为0.1

# 获取当前的 x 轴刻度标签
xtick_labels = plt.gca().get_xticklabels()
# 将标签名称首字母大写
new_x_labels = [label.get_text().capitalize() for label in xtick_labels]
plt.gca().set_xticklabels(new_x_labels, fontsize=14)  # 设置新的标签名称并调整字体大小

# 打印修改后的标签名称以验证
print("Modified x-axis labels:", new_x_labels)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
# 保存图像
plt.savefig('38feature_immunity_score_cancer-healthy_diff.jpg')
plt.savefig('38feature_immunity_score_cancer-healthy_diff.pdf')
# 显示图像
plt.show()
# 输出检验结果
print(f'Mann-Whitney U test (healthy vs cancer): statistic={stat}, p-value={p_value}')



import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import f_oneway  # 用于 ANOVA 检验

# 读取 CSV 文件
file_path = 'Val_healthy_cancer_score2.csv'
df = pd.read_csv(file_path)

# 提取数据
healthy_scores = df[df['status'] == 'Healthy']['score']
cancer_scores = df[df['status'] == 'Cancer']['score']
print(healthy_scores.describe())  # 查看健康组数据的基本统计信息
print(cancer_scores.describe())   # 查看癌症组数据的基本统计信息

# 进行 ANOVA 检验
f_stat, p_value = f_oneway(healthy_scores, cancer_scores)
p_value_text = f'ANOVA test p-value: {p_value:.3e}'

# 绘制箱线图并添加统计结果
plt.figure(figsize=(8, 6))
sns.boxplot(x='status', y='score', data=df, showfliers=False, palette="Set2")

# 设置图形标题和标签
plt.xlabel('Group', fontsize=16)
plt.ylabel('Score', fontsize=16)

# 添加统计结果标注
max_score = df['score'].max()
# 绘制横线
plt.plot([0, 1], [max_score * 1.03, max_score * 1.03], color='black', lw=1.5)
# 绘制小竖线
plt.plot([0, 0], [max_score * 1.02, max_score * 1.03], color='black', lw=1.5)
plt.plot([1, 1], [max_score * 1.02, max_score * 1.03], color='black', lw=1.5)
# 添加 p 值文本
plt.text(0.5, max_score * 1.05, p_value_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')

# 设置纵坐标刻度间隔为 0.1
plt.gca().yaxis.set_major_locator(plt.MultipleLocator(0.1))  # 设置刻度间隔为0.1

# 获取当前的 x 轴刻度标签
xtick_labels = plt.gca().get_xticklabels()
# 将标签名称首字母大写
new_x_labels = [label.get_text().capitalize() for label in xtick_labels]
plt.gca().set_xticklabels(new_x_labels, fontsize=14)  # 设置新的标签名称并调整字体大小

# 打印修改后的标签名称以验证
print("Modified x-axis labels:", new_x_labels)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
# 保存图像
plt.savefig('38feature_immunity_score_cancer-healthy_diff_ANOVA.jpg')
plt.savefig('38feature_immunity_score_cancer-healthy_diff_ANOVA.pdf')
# 显示图像
plt.show()
# 输出检验结果
print(f'ANOVA test (healthy vs cancer): F-statistic={f_stat:.3f}, p-value={p_value}')




#******************************两种cancer箱线图******************************
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

# 读取 CSV 文件
file_path = 'Val_cancer_score2.csv'
df = pd.read_csv(file_path)

# 提取数据
Malignant_Cancer_scores = df[df['status'] == 'Malignant Cancer']['score']
cancer_scores = df[df['status'] == 'Cancer']['score']
print(Malignant_Cancer_scores.describe())  # 查看健康组数据的基本统计信息
print(cancer_scores.describe())   # 查看癌症组数据的基本统计信息
# 进行 Mann-Whitney U 检验
stat, p_value = mannwhitneyu(Malignant_Cancer_scores, cancer_scores)
p_value_text = f'Mann-Whitney U test p-value: {p_value:.3e}'

# 绘制箱线图并添加统计结果
plt.figure(figsize=(8, 6))
sns.boxplot(x='status', y='score', data=df, showfliers=False, palette="Set2")

# 设置图形标题和标签
plt.xlabel('Group', fontsize=16)
plt.ylabel('Score', fontsize=16)

# 添加统计结果标注
max_score = df['score'].max()
# 绘制横线
plt.plot([0, 1], [max_score * 1.03, max_score * 1.03], color='black', lw=1.5)
# 绘制小竖线
plt.plot([0, 0], [max_score * 1.02, max_score * 1.03], color='black', lw=1.5)
plt.plot([1, 1], [max_score * 1.02, max_score * 1.03], color='black', lw=1.5)
# 添加 p 值文本
plt.text(0.5, max_score * 1.05, p_value_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')

# 设置纵坐标刻度间隔为 0.1
plt.gca().yaxis.set_major_locator(plt.MultipleLocator(0.1))  # 设置刻度间隔为0.1

# 获取当前的 x 轴刻度标签
xtick_labels = plt.gca().get_xticklabels()
# 将标签名称首字母大写
new_x_labels = [label.get_text().capitalize() for label in xtick_labels]
plt.gca().set_xticklabels(new_x_labels, fontsize=14)  # 设置新的标签名称并调整字体大小

# 打印修改后的标签名称以验证
print("Modified x-axis labels:", new_x_labels)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
# 保存图像
plt.savefig('38feature_immunity_score_cancer_diff.jpg')
plt.savefig('38feature_immunity_score_cancer_diff.pdf')
# 显示图像
plt.show()
# 输出检验结果
print(f'Mann-Whitney U test (Malignant_Cancer vs cancer): statistic={stat}, p-value={p_value}')



import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import f_oneway  # 用于 ANOVA 检验

# 读取 CSV 文件
file_path = 'Val_cancer_score2.csv'
df = pd.read_csv(file_path)

# 提取数据
Malignant_Cancer_scores = df[df['status'] == 'Malignant Cancer']['score']
cancer_scores = df[df['status'] == 'Cancer']['score']
print(Malignant_Cancer_scores.describe())  # 查看健康组数据的基本统计信息
print(cancer_scores.describe())   # 查看癌症组数据的基本统计信息

# 进行 ANOVA 检验
f_stat, p_value = f_oneway(Malignant_Cancer_scores, cancer_scores)
p_value_text = f'ANOVA test p-value: {p_value:.3e}'

# 绘制箱线图并添加统计结果
plt.figure(figsize=(8, 6))
sns.boxplot(x='status', y='score', data=df, showfliers=False, palette="Set2")

# 设置图形标题和标签
plt.xlabel('Group', fontsize=16)
plt.ylabel('Score', fontsize=16)

# 添加统计结果标注
max_score = df['score'].max()
# 绘制横线
plt.plot([0, 1], [max_score * 1.03, max_score * 1.03], color='black', lw=1.5)
# 绘制小竖线
plt.plot([0, 0], [max_score * 1.02, max_score * 1.03], color='black', lw=1.5)
plt.plot([1, 1], [max_score * 1.02, max_score * 1.03], color='black', lw=1.5)
# 添加 p 值文本
plt.text(0.5, max_score * 1.05, p_value_text, horizontalalignment='center', verticalalignment='center', fontsize=16, color='black')

# 设置纵坐标刻度间隔为 0.1
plt.gca().yaxis.set_major_locator(plt.MultipleLocator(0.1))  # 设置刻度间隔为0.1

# 获取当前的 x 轴刻度标签
xtick_labels = plt.gca().get_xticklabels()
# 将标签名称首字母大写
new_x_labels = [label.get_text().capitalize() for label in xtick_labels]
plt.gca().set_xticklabels(new_x_labels, fontsize=14)  # 设置新的标签名称并调整字体大小

# 打印修改后的标签名称以验证
print("Modified x-axis labels:", new_x_labels)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
# 保存图像
plt.savefig('38feature_immunity_score_cancer_diff_ANOVA.jpg')
plt.savefig('38feature_immunity_score_cancer_diff_ANOVA.pdf')
# 显示图像
plt.show()
# 输出检验结果
print(f'ANOVA test (Malignant Cancer vs cancer): F-statistic={f_stat:.3f}, p-value={p_value}')