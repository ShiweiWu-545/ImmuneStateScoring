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
#********************************1.Healthy与8种癌症***************************
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu

# # 设置字体为 Times New Roman，增大字体并加粗
# plt.rcParams['font.family'] = 'Times New Roman'
# plt.rcParams['font.size'] = 13  # 设置字体大小
# plt.rcParams['font.weight'] = 'bold'  # 设置字体加粗

# 读取数据
data = pd.read_csv('Val_healthy_cancer_score.csv')

# 绘制箱线图
plt.figure(figsize=(9, 6))
sns.boxplot(
    x='Disease_group',
    y='score',
    data=data,
    order=['HEALTHY', 'SKIN', 'COLORECTAL', 'BREAST', 'SARCOMA', 'PROSTATE', 'LUNG', 'PANCREAS', 'NO'],
    palette="Set2",
    showfliers=False
)

# 设置标题、x轴和y轴标签
plt.xlabel('Disease Group', fontsize=16)  # 设置x轴标签字体大小和加粗, weight='bold'
plt.ylabel('Score', fontsize=16)  # 设置y轴标签字体大小和加粗, weight='bold'

# 手动设置x轴刻度标签
xtick_labels = ['Healthy', 'Skin', 'Colorectal', 'Breast', 'Sarcoma', 'Prostate', 'Lung', 'Pancreas', 'No']
plt.xticks(ticks=range(len(xtick_labels)), labels=xtick_labels, fontsize=14)

plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()

# 差异性分析：Mann-Whitney U检验
healthy_scores = data[data['Disease_group'] == 'HEALTHY']['score']

disease_groups = ['HEALTHY', 'SKIN', 'COLORECTAL', 'BREAST', 'PROSTATE', 'SARCOMA', 'LUNG', 'PANCREAS', 'NO']
for group in disease_groups:
    group_scores = data[data['Disease_group'] == group]['score']

    # 进行Mann-Whitney U检验
    u_stat, p_value = mannwhitneyu(healthy_scores, group_scores, alternative='greater')

    # 打印结果
    print(f'Comparison between HEALTHY and {group}:')
    print(f'U-statistic: {u_stat:.4f}, P-value: {p_value:.4e}')
    print('---------------------------')

#*************************2.Healthy与所有癌症的差异性加NO（符号*  ns）***************************
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu

# 读取数据
data = pd.read_csv('Val_healthy_cancer_score.csv')

# 差异性分析：Mann-Whitney U检验
healthy_scores = data[data['Disease_group'] == 'HEALTHY']['score']
disease_groups = ['SKIN', 'COLORECTAL', 'BREAST', 'PROSTATE', 'SARCOMA', 'LUNG', 'PANCREAS', 'NO']
p_values = []

# 对 HEALTHY 与其他组进行比较
for group in disease_groups:
    group_scores = data[data['Disease_group'] == group]['score']

    # 进行 Mann-Whitney U 检验
    u_stat, p_value = mannwhitneyu(healthy_scores, group_scores, alternative='greater')
    p_values.append(p_value)

    # 打印结果，首字母大写
    print(f'Comparison between Healthy and {group.capitalize()}:')
    print(f'U-statistic: {u_stat:.4f}, P-value: {p_value:.4e}')
    print('---------------------------')

# 绘制箱线图
plt.figure(figsize=(9, 6))
sns.boxplot(x='Disease_group', y='score', data=data,
            order=['HEALTHY'] + disease_groups, palette="Set2", showfliers=False)

# 设置标题，x 轴和 y 轴标签
plt.xlabel('Disease Group', fontsize=16)
plt.ylabel('Score', fontsize=16)

# 手动设置 x 轴刻度标签为首字母大写
xtick_labels = ['Healthy'] + [group.capitalize() for group in disease_groups]
plt.xticks(ticks=range(len(xtick_labels)), labels=xtick_labels, fontsize=14)

# 获取 y 轴的最大值用于绘图
y_max = data['score'].max()
y_offset = 0.01 * (y_max - data['score'].min())  # 显著性线的高度偏移

# 添加显著性标记和连接线
for i, group in enumerate(disease_groups):
    x1 = 0  # 'HEALTHY' 组的 x 位置
    x2 = i + 1  # 每个组的 x 位置，'HEALTHY' 后的每个组依次排列
    p_value = p_values[i]

    # 计算显著性符号
    if p_value < 0.0001:
        sig = '****'
    elif p_value < 0.001:
        sig = '***'
    elif p_value < 0.01:
        sig = '**'
    elif p_value < 0.05:
        sig = '*'
    else:
        sig = 'ns'  # 不显著的情况

    # 绘制连接线，仅连接 'HEALTHY' 和每个其他组之间
    plt.plot([x1, x2], [y_max + y_offset, y_max + y_offset], color='black')

    # 在连接线上添加 p-value 符号
    plt.text((x1 + x2) / 2, y_max + y_offset + 0.01, sig, ha='center', va='bottom', fontsize=14)

    # 增加 y_offset，使后续的线不重叠
    y_offset += 0.05

# 调整 y 轴刻度字体大小
plt.yticks(fontsize=14)
plt.tight_layout()


# 保存和显示图表
plt.savefig('healthy_cancer.pdf')
plt.savefig('healthy_cancer.jpg')
plt.show()


# ##*************************3.健康人与癌症病人的差异性**************************8
# # #**************.Healthy与cancer组score的差异性分析（分三个年龄段）*************************

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

# 读取 CSV 文件
file_path = 'Val_healthy_cancer_score.csv'
df = pd.read_csv(file_path)

# 将 'epithelial' 和 'sarcoma' 合并为 'disease' 类别
df['Disease_type'] = df['Disease_type'].replace(['epithelial', 'sarcoma'], 'Cancer')
df['Disease_type'] = df['Disease_type'].replace(['healthy'], 'Healthy')
# 确保 'Disease_type' 列包含 'healthy' 和 'disease' 类别
print(df['Disease_type'].unique())

# 添加年龄分组信息
age_bins = [15, 40, 60, 100]  # 定义年龄分组
age_labels = [ '<40', '41-60', '>60']  # 定义年龄标签
df['Age_group'] = pd.cut(df['Age'], bins=age_bins, labels=age_labels, right=False)

# 绘制箱线图，选择一个科研论文常用的色调
# 绘制箱线图
plt.figure(figsize=(8, 6))
sns.boxplot(x='Age_group', y='score', hue='Disease_type', data=df, order=age_labels, showfliers=False, palette="Set2")

# 添加 p_value
for i, age_group in enumerate(age_labels):
    plt.plot([i, i], [min(df['score']), max(df['score']) * 1.1], color='black', lw=1.5)  # 调整横线范围
    # 筛选数据
    healthy_scores = df[(df['Disease_type'] == 'Healthy') & (df['Age_group'] == age_group)]['score']
    cancer_scores = df[(df['Disease_type'] == 'Cancer') & (df['Age_group'] == age_group)]['score']

    if len(healthy_scores) > 0 and len(cancer_scores) > 0:
        # Mann-Whitney U 检验
        stat, p_value = mannwhitneyu(healthy_scores, cancer_scores)
        # 显示所有 p_value
        p_value_text = f'p-value: {p_value:.3e}'
        plt.text(i, max(df['score']) * 1.1, p_value_text, horizontalalignment='center', verticalalignment='center',
                 fontsize=14, color='black')

# 设置纵坐标刻度间隔为 0.1
plt.gca().yaxis.set_major_locator(plt.MultipleLocator(0.1))
plt.xlabel('Age Group', fontsize=16)
plt.ylabel('Score', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(loc='lower left')

# 保存图像并显示
plt.savefig('38feature_immunity_score_age_group-cancer-healthy15-40-60.jpg')
plt.savefig('38feature_immunity_score_age_group-cancer-healthy15-40-60.pdf')
plt.show()


#********************************4.不分年龄段（Cancer与Healthy）两个箱线图********************************
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

# 读取 CSV 文件
file_path = 'Val_healthy_cancer_score.csv'
df = pd.read_csv(file_path)

# 将 'epithelial' 和 'sarcoma' 合并为 'cancer' 类别
df['Disease_type'] = df['Disease_type'].replace(['epithelial', 'sarcoma'], 'cancer')

# 确保 'Disease_type' 列包含 'healthy' 和 'cancer' 类别
print(df['Disease_type'].unique())

# 提取数据
healthy_scores = df[df['Disease_type'] == 'healthy']['score']
cancer_scores = df[df['Disease_type'] == 'cancer']['score']

# 进行 Mann-Whitney U 检验
stat, p_value = mannwhitneyu(healthy_scores, cancer_scores)
p_value_text = f'p-value: {p_value:.3e}'

# 绘制箱线图并添加统计结果
plt.figure(figsize=(8, 6))
sns.boxplot(x='Disease_type', y='score', data=df, showfliers=False, palette="Set2")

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



##*************************5.['epithelial', 'sarcoma'，Healthy]三组差异性******************
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

#***************数据处理****************************
# 读取 CSV 文件
file_path = 'Val_healthy_cancer_score.csv'
df = pd.read_csv(file_path)

# 确保 'Disease_type' 列包含 'healthy', 'epithelial' 和 'sarcoma' 类别
print(df['Disease_type'].unique())

#***************统计检验**********************************
# 提取三类别的 score 数据
healthy_scores = df[df['Disease_type'] == 'healthy']['score']
epithelial_scores = df[df['Disease_type'] == 'epithelial']['score']
sarcoma_scores = df[df['Disease_type'] == 'sarcoma']['score']

# 进行 Mann-Whitney U 检验
# 健康与上皮癌 (healthy vs epithelial)
stat_he, p_value_he = mannwhitneyu(healthy_scores, epithelial_scores)
p_value_text_he = f'p-value: {p_value_he:.3e}'

# 健康与肉瘤 (healthy vs sarcoma)
stat_hs, p_value_hs = mannwhitneyu(healthy_scores, sarcoma_scores)
p_value_text_hs = f'p-value: {p_value_hs:.3e}'

# 上皮癌与肉瘤 (epithelial vs sarcoma)
stat_es, p_value_es = mannwhitneyu(epithelial_scores, sarcoma_scores)
p_value_text_es = f'p-value: {p_value_es:.3e}'

#*********************绘图（p_value）***************************************
# 绘制箱线图
plt.figure(figsize=(8, 6))
sns.boxplot(x='Disease_type', y='score', data=df, showfliers=False, palette="Set2")

# 获取最大的 score 值以确定横线和 p 值标注的位置
max_score = df['score'].max()

# 调整横线的位置，增加间距
line_y_positions = [max_score * 1.05, max_score * 1.10, max_score * 1.15]

# 健康与上皮癌
plt.plot([0, 1], [line_y_positions[0]] * 2, color='black')
# 调整小竖线的起始点高度
plt.plot([0, 0], [line_y_positions[0] * 0.99, line_y_positions[0]], color='black')  # 竖线变短
plt.plot([1, 1], [line_y_positions[0] * 0.99, line_y_positions[0]], color='black')
plt.text(0.5, line_y_positions[0] * 1.02, p_value_text_he, horizontalalignment='center', fontsize=14)

# 健康与肉瘤
plt.plot([0, 2], [line_y_positions[1]] * 2, color='black')
# 调整小竖线的起始点高度
plt.plot([0, 0], [line_y_positions[1] * 0.99, line_y_positions[1]], color='black')  # 竖线变短
plt.plot([2, 2], [line_y_positions[1] * 0.99, line_y_positions[1]], color='black')
plt.text(1.0, line_y_positions[1] * 1.02, p_value_text_hs, horizontalalignment='center', fontsize=14)

# 上皮癌与肉瘤
plt.plot([1, 2], [line_y_positions[2]] * 2, color='black')
# 调整小竖线的起始点高度
plt.plot([1, 1], [line_y_positions[2] * 0.99, line_y_positions[2]], color='black')  # 竖线变短
plt.plot([2, 2], [line_y_positions[2] * 0.99, line_y_positions[2]], color='black')
plt.text(1.5, line_y_positions[2] * 1.02, p_value_text_es, horizontalalignment='center', fontsize=14)

# 设置视觉效果
#plt.ylim(0, df['score'].max() * 1.15)
plt.gca().yaxis.set_major_locator(plt.MultipleLocator(0.1))
plt.xlabel('Group', fontsize=16)
plt.ylabel('Score', fontsize=16)

# 修改 x 轴刻度名称首字母大写
# 获取当前的 x 轴刻度标签
xtick_labels = plt.gca().get_xticklabels()
# 将标签名称首字母大写，其余字母小写
new_x_labels = [label.get_text().capitalize() for label in xtick_labels]
plt.gca().set_xticklabels(new_x_labels, fontsize=14)  # 设置新的标签名称并调整字体大小

# 打印修改后的标签名称以验证
print("Modified x-axis labels:", new_x_labels)

plt.yticks(fontsize=14)

# 保存图像
plt.savefig('38feature_immunity_score_diff——cancer3.jpg')
plt.savefig('38feature_immunity_score_diff——cancer3.pdf')
# 显示图像
plt.show()

#*******************************6.p-value符号*********************
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

# 1. 数据处理
file_path = 'Val_healthy_cancer_score.csv'
df = pd.read_csv(file_path)

# 确保 'Disease_type' 列包含 'healthy', 'epithelial' 和 'sarcoma' 类别
print(df['Disease_type'].unique())

# 2. 统计检验
# 提取三类别的 score 数据
groups = {
    'healthy': df[df['Disease_type'] == 'healthy']['score'],
    'epithelial': df[df['Disease_type'] == 'epithelial']['score'],
    'sarcoma': df[df['Disease_type'] == 'sarcoma']['score']
}

# 计算显著性符号函数
def get_significance_p(p_value):
    if p_value < 0.0001:
        return '****'
    elif p_value < 0.001:
        return '***'
    elif p_value < 0.01:
        return '**'
    elif p_value < 0.05:
        return '*'
    else:
        return 'ns'  # 不显著

# Mann-Whitney U 检验
tests = [
    ('healthy vs epithelial', groups['healthy'], groups['epithelial']),
    ('healthy vs sarcoma', groups['healthy'], groups['sarcoma']),
    ('epithelial vs sarcoma', groups['epithelial'], groups['sarcoma'])
]

results = {}
for name, group1, group2 in tests:
    stat, p_value = mannwhitneyu(group1, group2)
    results[name] = {
        'statistic': stat,
        'p_value': p_value,
        'significance': get_significance_p(p_value)
    }

# 输出检验结果
for name, result in results.items():
    print(f"{name}: statistic={result['statistic']}, p-value={result['p_value']:.3e} ({result['significance']})")

# 3. 绘图
plt.figure(figsize=(8, 6))
sns.boxplot(x='Disease_type', y='score', data=df, showfliers=False, palette="Set2")

# 获取最大的 score 值以确定横线和 p 值标注的位置
max_score = df['score'].max()

# 调整横线的位置，增加间距
line_y_positions = [max_score * 1.05, max_score * 1.10, max_score * 1.15]

# 健康与上皮癌
plt.plot([0, 1], [line_y_positions[0]] * 2, color='black')
# 缩短竖线
plt.plot([0, 0], [line_y_positions[0] * 0.99, line_y_positions[0]], color='black')
plt.plot([1, 1], [line_y_positions[0] * 0.99, line_y_positions[0]], color='black')
plt.text(0.5, line_y_positions[0], results['healthy vs epithelial']['significance'],
         horizontalalignment='center', fontsize=14)

# 健康与肉瘤
plt.plot([0, 2], [line_y_positions[1]] * 2, color='black')
# 缩短竖线
plt.plot([0, 0], [line_y_positions[1] * 0.99, line_y_positions[1]], color='black')
plt.plot([2, 2], [line_y_positions[1] * 0.99, line_y_positions[1]], color='black')
plt.text(1.0, line_y_positions[1], results['healthy vs sarcoma']['significance'],
         horizontalalignment='center', fontsize=14)

# 上皮癌与肉瘤
plt.plot([1, 2], [line_y_positions[2]] * 2, color='black')
# 缩短竖线
plt.plot([1, 1], [line_y_positions[2] * 0.99, line_y_positions[2]], color='black')
plt.plot([2, 2], [line_y_positions[2] * 0.99, line_y_positions[2]], color='black')
plt.text(1.5, line_y_positions[2], results['epithelial vs sarcoma']['significance'],
         horizontalalignment='center', fontsize=14)

# 设置视觉效果
#plt.ylim(0, df['score'].max() * 1.15)
plt.gca().yaxis.set_major_locator(plt.MultipleLocator(0.1))  # 设置刻度间隔为0.1
plt.xlabel('Group', fontsize=16)
plt.ylabel('Score', fontsize=16)

# 修改 x 轴刻度名称首字母大写
# 获取当前的 x 轴刻度标签
xtick_labels = plt.gca().get_xticklabels()
# 将标签名称首字母大写，其余字母小写
new_x_labels = [label.get_text().capitalize() for label in xtick_labels]
plt.gca().set_xticklabels(new_x_labels, fontsize=14)  # 设置新的标签名称并调整字体大小

# 修改之后的标签名称
print("Modified x-axis labels:", new_x_labels)

# 保存图像
plt.savefig('38feature_immunity_score_diff_cancer3_sign.jpg')
plt.savefig('38feature_immunity_score_diff_cancer3_sign.pdf')
# 显示图像
plt.show()

















#
# import pandas as pd
# import seaborn as sns
# import matplotlib.pyplot as plt
# from scipy.stats import mannwhitneyu
#
# # 读取 CSV 文件
# file_path = 'CP10_CP8_CP26_31pfeature_log(x+1)_norm_healthy_cancer_score.csv'
# df = pd.read_csv(file_path)
#
# # 将 'epithelial' 和 'sarcoma' 合并为 'disease' 类别
# df['Disease_type'] = df['Disease_type'].replace(['epithelial', 'sarcoma'], 'disease')
#
# # 确保 'Disease_type' 列包含 'healthy' 和 'disease' 类别
# print(df['Disease_type'].unique())
#
# # 添加年龄分组信息
# age_bins = [15, 40, 60, 100]  # 定义年龄分组
# age_labels = ['<40', '41-60', '>60']  # 定义年龄标签
# df['Age_group'] = pd.cut(df['Age'], bins=age_bins, labels=age_labels, right=False)
#
# # 绘制箱线图，选择一个科研论文常用的色调
# plt.figure(figsize=(8, 6))
# sns.boxplot(x='Age_group', y='score', hue='Disease_type', data=df, order=age_labels, showfliers=False, palette="Set2")
#
# # 设置图形标题和标签
# plt.xlabel('Age Group', fontsize=18)
# plt.ylabel('Score', fontsize=18)
#
# # 将图例放在图像的外侧
# plt.legend(title='Disease Type', loc='upper left', bbox_to_anchor=(1, 1), fontsize=14)
#
# # 进行 Mann-Whitney U 检验
# for age_group in age_labels:
#     healthy_scores = df[(df['Disease_type'] == 'healthy') & (df['Age_group'] == age_group)]['score']
#     disease_scores = df[(df['Disease_type'] == 'disease') & (df['Age_group'] == age_group)]['score']
#
#     if len(healthy_scores) > 0 and len(disease_scores) > 0:
#         # Mann-Whitney U 检验：healthy vs disease
#         stat, p_value = mannwhitneyu(healthy_scores, disease_scores)
#
#         # 输出检验结果
#         print(f'Mann-Whitney U test ({age_group} years): statistic={stat}, p-value={p_value}')
#
# # 将 p 值格式化为科学计数法（小数点后 3 位）
# # 画出箱线图后的差异性分析线条及 p 值
# for i, age_group in enumerate(age_labels):
#     plt.plot([i, i], [min(df['score']), max(df['score']) * 1.03], color='black', lw=1.5)
#     # 假设我们只显示p值小于0.05的结果
#     if df[(df['Age_group'] == age_group) & (df['Disease_type'] == 'healthy')].shape[0] > 0 and \
#             df[(df['Age_group'] == age_group) & (df['Disease_type'] == 'disease')].shape[0] > 0:
#         stat, p_value = mannwhitneyu(df[(df['Age_group'] == age_group) & (df['Disease_type'] == 'healthy')]['score'],
#                                      df[(df['Age_group'] == age_group) & (df['Disease_type'] == 'disease')]['score'])
#         if p_value < 0.05:
#             p_value_text = f'p-value: {p_value:.3e}'
#             plt.text(i, max(df['score']) * 1.04, p_value_text, horizontalalignment='center', verticalalignment='center',
#                      fontsize=12, color='black')
#
# # 设置纵坐标刻度间隔为 0.1
# plt.yticks(fontsize=16)
# plt.gca().yaxis.set_major_locator(plt.MultipleLocator(0.1))  # 设置刻度间隔为0.1
#
# # 设置坐标刻度字体大小并加粗
# plt.xticks(fontsize=16)
# plt.yticks(fontsize=16)
#
# # 保存图像
# plt.savefig('31pfeature_immunity_score_age_group1.jpg')
#
# # 显示图像
# plt.show()






