#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: Downsample_relative.py
@time: 2025/2/20 21:29
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Data")
DATA_0_DIR = os.path.join(DATA_DIR, "0")
DATA_1_DIR = os.path.join(DATA_DIR, "1")
###########################1.CP10******************************
###########################1.选取5000个样本******************************
import pandas as pd
# 文件路径
file_path1 = os.path.join(DATA_0_DIR, "DBG788_CP10.csv")
file_path2 = os.path.join(DATA_1_DIR, "DBG463_CP10.csv")
# 读取数据
data1 = pd.read_csv(file_path1)
data2 = pd.read_csv(file_path2)
# 标签列
label_col = data1.columns[-1]
# 确定总样本数
# 确定总样本数
total_sample_size1 = 5000  # DBG463 的采样数目
total_sample_size2 = 5000  # DBG788 的采样数目

# 计算每个标签的比例
def calculate_proportions(data, label_col):
    label_counts = data[label_col].value_counts()
    total_counts = label_counts.sum()
    proportions = label_counts / total_counts
    return proportions
# 计算每个标签的比例
proportions1 = calculate_proportions(data1, label_col)
proportions2 = calculate_proportions(data2, label_col)
# 确保两个数据集中标签集合相同
common_labels = proportions1.index.intersection(proportions2.index)
# 根据比例计算每个标签需要的样本数量
def calculate_sample_sizes(proportions, total_sample_size):
    sample_sizes = (proportions * total_sample_size).round().astype(int)
    return sample_sizes
# 计算每个标签需要的样本数量
sample_sizes1 = calculate_sample_sizes(proportions1, total_sample_size1)
sample_sizes2 = calculate_sample_sizes(proportions2, total_sample_size2)
# 随机采样函数
def sample_data(data, label_col, sample_sizes):
    sampled_data = []
    for label, size in sample_sizes.items():
        label_data = data[data[label_col] == label]
        if len(label_data) > 0:
            sampled_label_data = label_data.sample(n=size, random_state=42)
            sampled_data.append(sampled_label_data)
    return pd.concat(sampled_data)
# 进行采样
sampled_data1 = sample_data(data1, label_col, sample_sizes1)
sampled_data2 = sample_data(data2, label_col, sample_sizes2)
# 保存采样后的数据
output_path1 = os.path.join(DATA_0_DIR, "DBG788_CP10_sampled.csv")
output_path2 = os.path.join(DATA_1_DIR, "DBG463_CP10_sampled.csv")
sampled_data1.to_csv(output_path1, index=False)
sampled_data2.to_csv(output_path2, index=False)

print(f'Sampled data saved to {output_path1} and {output_path2}')


# 添加ID列并合并数据
# 为每个数据集添加ID列
sampled_data1['ID'] = 'Healthy'
sampled_data2['ID'] = 'Cancer'

# 合并数据
merged_data = pd.concat([sampled_data1, sampled_data2], ignore_index=True)

# 调整列顺序，将ID列放在第一列
columns = ['ID'] + [col for col in merged_data.columns if col != 'ID']
merged_data = merged_data[columns]

# 去掉Time列
if 'Time' in merged_data.columns:
    merged_data.drop(columns=['Time'], inplace=True)

# 保存合并后的数据
merged_output_path = os.path.join(DATA_DIR, "CP10_sampled.csv")
merged_data.to_csv(merged_output_path, index=False)

print(f'Merged data saved to {merged_output_path}')

###########################2.CP8-CD4+T******************************
###########################1.选取5000个样本******************************
import pandas as pd
# 文件路径
file_path1 = os.path.join(DATA_0_DIR, "DBG788_CP8.csv")
file_path2 = os.path.join(DATA_1_DIR, "DBG463_CP8.csv")
# 读取数据
data1 = pd.read_csv(file_path1)
data2 = pd.read_csv(file_path2)
# 标签列
label_col = data1.columns[-1]
# 确定总样本数
total_sample_size1 = 5000  #  DBG788的采样数目
total_sample_size2 = 100  # DBG463 的采样数目

# 计算每个标签的比例
def calculate_proportions(data, label_col):
    label_counts = data[label_col].value_counts()
    total_counts = label_counts.sum()
    proportions = label_counts / total_counts
    return proportions
# 计算每个标签的比例
proportions1 = calculate_proportions(data1, label_col)
proportions2 = calculate_proportions(data2, label_col)
# 确保两个数据集中标签集合相同
common_labels = proportions1.index.intersection(proportions2.index)
# 根据比例计算每个标签需要的样本数量
def calculate_sample_sizes(proportions, total_sample_size):
    sample_sizes = (proportions * total_sample_size).round().astype(int)
    return sample_sizes
# 计算每个标签需要的样本数量
sample_sizes1 = calculate_sample_sizes(proportions1, total_sample_size1)
sample_sizes2 = calculate_sample_sizes(proportions2, total_sample_size2)
# 随机采样函数
def sample_data(data, label_col, sample_sizes):
    sampled_data = []
    for label, size in sample_sizes.items():
        label_data = data[data[label_col] == label]
        if len(label_data) > 0:
            sampled_label_data = label_data.sample(n=size, random_state=42)
            sampled_data.append(sampled_label_data)
    return pd.concat(sampled_data)
# 进行采样
sampled_data1 = sample_data(data1, label_col, sample_sizes1)
sampled_data2 = sample_data(data2, label_col, sample_sizes2)
# 保存采样后的数据
output_path1 = os.path.join(DATA_0_DIR, "DBG788_CP8_sampled.csv")
output_path2 = os.path.join(DATA_1_DIR, "DBG463_CP8_sampled.csv")
sampled_data1.to_csv(output_path1, index=False)
sampled_data2.to_csv(output_path2, index=False)

print(f'Sampled data saved to {output_path1} and {output_path2}')


# 添加ID列并合并数据
# 为每个数据集添加ID列
sampled_data1['ID'] = 'Healthy'
sampled_data2['ID'] = 'Cancer'

# 合并数据
merged_data = pd.concat([sampled_data1, sampled_data2], ignore_index=True)

# 调整列顺序，将ID列放在第一列
columns = ['ID'] + [col for col in merged_data.columns if col != 'ID']
merged_data = merged_data[columns]

# 去掉Time列
if 'Time' in merged_data.columns:
    merged_data.drop(columns=['Time'], inplace=True)

# 保存合并后的数据
merged_output_path = os.path.join(DATA_DIR, "CP8_sampled.csv")
merged_data.to_csv(merged_output_path, index=False)

print(f'Merged data saved to {merged_output_path}')

###########################3.CP22---B******************************
###########################1.选取5000个样本******************************
import pandas as pd
# 文件路径
file_path1 = os.path.join(DATA_0_DIR, "DBG788_CP22.csv")
file_path2 = os.path.join(DATA_1_DIR, "DBG463_CP22.csv")
# 读取数据
data1 = pd.read_csv(file_path1)
data2 = pd.read_csv(file_path2)
# 标签列
label_col = data1.columns[-1]
# 确定总样本数
total_sample_size1 = 500  #  DBG788的采样数目
total_sample_size2 = 10  # DBG463 的采样数目
# 计算每个标签的比例
def calculate_proportions(data, label_col):
    label_counts = data[label_col].value_counts()
    total_counts = label_counts.sum()
    proportions = label_counts / total_counts
    return proportions
# 计算每个标签的比例
proportions1 = calculate_proportions(data1, label_col)
proportions2 = calculate_proportions(data2, label_col)
# 确保两个数据集中标签集合相同
common_labels = proportions1.index.intersection(proportions2.index)
# 根据比例计算每个标签需要的样本数量
def calculate_sample_sizes(proportions, total_sample_size):
    sample_sizes = (proportions * total_sample_size).round().astype(int)
    return sample_sizes
# 计算每个标签需要的样本数量
sample_sizes1 = calculate_sample_sizes(proportions1, total_sample_size1)
sample_sizes2 = calculate_sample_sizes(proportions2, total_sample_size2)
# 随机采样函数
def sample_data(data, label_col, sample_sizes):
    sampled_data = []
    for label, size in sample_sizes.items():
        label_data = data[data[label_col] == label]
        if len(label_data) > 0:
            sampled_label_data = label_data.sample(n=size, random_state=42)
            sampled_data.append(sampled_label_data)
    return pd.concat(sampled_data)
# 进行采样
sampled_data1 = sample_data(data1, label_col, sample_sizes1)
sampled_data2 = sample_data(data2, label_col, sample_sizes2)
# 保存采样后的数据
output_path1 = os.path.join(DATA_0_DIR, "DBG788_CP22_sampled.csv")
output_path2 = os.path.join(DATA_1_DIR, "DBG463_CP22_sampled.csv")
sampled_data1.to_csv(output_path1, index=False)
sampled_data2.to_csv(output_path2, index=False)

print(f'Sampled data saved to {output_path1} and {output_path2}')

# 添加ID列并合并数据
# 为每个数据集添加ID列
sampled_data1['ID'] = 'Healthy'
sampled_data2['ID'] = 'Cancer'

# 合并数据
merged_data = pd.concat([sampled_data1, sampled_data2], ignore_index=True)

# 调整列顺序，将ID列放在第一列
columns = ['ID'] + [col for col in merged_data.columns if col != 'ID']
merged_data = merged_data[columns]

# 去掉Time列
if 'Time' in merged_data.columns:
    merged_data.drop(columns=['Time'], inplace=True)

# 保存合并后的数据
merged_output_path = os.path.join(DATA_DIR, "CP22_sampled.csv")
merged_data.to_csv(merged_output_path, index=False)

print(f'Merged data saved to {merged_output_path}')


###########################4.CP24--CD8+******************************
###########################1.选取5000个样本******************************
import pandas as pd
# 文件路径
file_path1 = os.path.join(DATA_0_DIR, "DBG788_CP24.csv")
file_path2 = os.path.join(DATA_1_DIR, "DBG463_CP24.csv")
# 读取数据
data1 = pd.read_csv(file_path1)
data2 = pd.read_csv(file_path2)
# 标签列
label_col = data1.columns[-1]
# 确定总样本数
total_sample_size1 = 15800  #  DBG788的采样数目
total_sample_size2 = 500  # DBG463 的采样数目
# 计算每个标签的比例
def calculate_proportions(data, label_col):
    label_counts = data[label_col].value_counts()
    total_counts = label_counts.sum()
    proportions = label_counts / total_counts
    return proportions
# 计算每个标签的比例
proportions1 = calculate_proportions(data1, label_col)
proportions2 = calculate_proportions(data2, label_col)
# 确保两个数据集中标签集合相同
common_labels = proportions1.index.intersection(proportions2.index)
# 根据比例计算每个标签需要的样本数量
def calculate_sample_sizes(proportions, total_sample_size):
    sample_sizes = (proportions * total_sample_size).round().astype(int)
    return sample_sizes
# 计算每个标签需要的样本数量
sample_sizes1 = calculate_sample_sizes(proportions1, total_sample_size1)
sample_sizes2 = calculate_sample_sizes(proportions2, total_sample_size2)
# 随机采样函数
def sample_data(data, label_col, sample_sizes):
    sampled_data = []
    for label, size in sample_sizes.items():
        label_data = data[data[label_col] == label]
        if len(label_data) > 0:
            sampled_label_data = label_data.sample(n=size, random_state=42)
            sampled_data.append(sampled_label_data)
    return pd.concat(sampled_data)
# 进行采样
sampled_data1 = sample_data(data1, label_col, sample_sizes1)
sampled_data2 = sample_data(data2, label_col, sample_sizes2)
# 保存采样后的数据
output_path1 = os.path.join(DATA_0_DIR, "DBG788_CP24_sampled.csv")
output_path2 = os.path.join(DATA_1_DIR, "DBG463_CP24_sampled.csv")
sampled_data1.to_csv(output_path1, index=False)
sampled_data2.to_csv(output_path2, index=False)

print(f'Sampled data saved to {output_path1} and {output_path2}')


# 添加ID列并合并数据
# 为每个数据集添加ID列
sampled_data1['ID'] = 'Healthy'
sampled_data2['ID'] = 'Cancer'

# 合并数据
merged_data = pd.concat([sampled_data1, sampled_data2], ignore_index=True)

# 调整列顺序，将ID列放在第一列
columns = ['ID'] + [col for col in merged_data.columns if col != 'ID']
merged_data = merged_data[columns]

# 去掉Time列
if 'Time' in merged_data.columns:
    merged_data.drop(columns=['Time'], inplace=True)

# 保存合并后的数据
merged_output_path = os.path.join(DATA_DIR, "CP24_sampled.csv")
merged_data.to_csv(merged_output_path, index=False)

print(f'Merged data saved to {merged_output_path}')

###########################5.CP26--NK ******************************
###########################1.选取5000个样本******************************
import pandas as pd
# 文件路径
file_path1 = os.path.join(DATA_0_DIR, "DBG788_CP26.csv")
file_path2 = os.path.join(DATA_1_DIR, "DBG463_CP26.csv")
# 读取数据
data1 = pd.read_csv(file_path1)
data2 = pd.read_csv(file_path2)
# 标签列
label_col = data1.columns[-1]
# 确定总样本数
total_sample_size1 = 1200  #  DBG788的采样数目
total_sample_size2 = 100  # DBG463 的采样数目
# 计算每个标签的比例
def calculate_proportions(data, label_col):
    label_counts = data[label_col].value_counts()
    total_counts = label_counts.sum()
    proportions = label_counts / total_counts
    return proportions
# 计算每个标签的比例
proportions1 = calculate_proportions(data1, label_col)
proportions2 = calculate_proportions(data2, label_col)
# 确保两个数据集中标签集合相同
common_labels = proportions1.index.intersection(proportions2.index)
# 根据比例计算每个标签需要的样本数量
def calculate_sample_sizes(proportions, total_sample_size):
    sample_sizes = (proportions * total_sample_size).round().astype(int)
    return sample_sizes
# 计算每个标签需要的样本数量
sample_sizes1 = calculate_sample_sizes(proportions1, total_sample_size1)
sample_sizes2 = calculate_sample_sizes(proportions2, total_sample_size2)
# 随机采样函数
def sample_data(data, label_col, sample_sizes):
    sampled_data = []
    for label, size in sample_sizes.items():
        label_data = data[data[label_col] == label]
        if len(label_data) > 0:
            sampled_label_data = label_data.sample(n=size, random_state=42)
            sampled_data.append(sampled_label_data)
    return pd.concat(sampled_data)
# 进行采样
sampled_data1 = sample_data(data1, label_col, sample_sizes1)
sampled_data2 = sample_data(data2, label_col, sample_sizes2)
# 保存采样后的数据
output_path1 = os.path.join(DATA_0_DIR, "DBG788_CP26_sampled.csv")
output_path2 = os.path.join(DATA_1_DIR, "DBG463_CP26_sampled.csv")
sampled_data1.to_csv(output_path1, index=False)
sampled_data2.to_csv(output_path2, index=False)

print(f'Sampled data saved to {output_path1} and {output_path2}')

# 添加ID列并合并数据
# 为每个数据集添加ID列
sampled_data1['ID'] = 'Healthy'
sampled_data2['ID'] = 'Cancer'

# 合并数据
merged_data = pd.concat([sampled_data1, sampled_data2], ignore_index=True)

# 调整列顺序，将ID列放在第一列
columns = ['ID'] + [col for col in merged_data.columns if col != 'ID']
merged_data = merged_data[columns]

# 去掉time列
if 'Time' in merged_data.columns:
    merged_data.drop(columns=['Time'], inplace=True)

# 保存合并后的数据
merged_output_path = os.path.join(DATA_DIR, "CP26_sampled.csv")
merged_data.to_csv(merged_output_path, index=False)

print(f'Merged data saved to {merged_output_path}')
