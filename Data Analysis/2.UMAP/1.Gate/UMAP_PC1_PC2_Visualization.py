#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: UMAP_PC1_PC2_Visualization.py
@time: 2025/2/20 17:06
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

def plot_umap(data, label_palette, title, save_path):
    plt.figure(figsize=(12, 8))
    unique_labels = data['label'].unique()
    for label_value in unique_labels:
        subset = data[data['label'] == label_value]
        plt.scatter(subset['UMAP_1'], subset['UMAP_2'],
                    color=[label_palette[label_value]],
                    marker='o',
                    label=f'{label_value}',
                    alpha=0.9)

    plt.title(title, fontsize=16)
    plt.xlabel('UMAP Component 1', fontsize=14)
    plt.ylabel('UMAP Component 2', fontsize=14)
    plt.tick_params(axis='both', labelsize=12)
    plt.legend(title='Label', fontsize=12, ncol=1)
    plt.savefig(save_path, dpi=300)
    plt.show()

# 文件夹路径
base_dir = os.path.dirname(os.path.abspath(__file__))
folder_path = os.path.join(base_dir, "UMAP_Result")

# 需要读取的文件名列表
file_names = [
    'CP8_umap_result.csv',
    'CP10_umap_result.csv',
    'CP22_umap_result.csv',
    'CP24_umap_result.csv',
    'CP26_umap_result.csv'
]

# 读取所有文件并存储到一个列表中
all_data = []
for file_name in file_names:
    file_path = os.path.join(folder_path, file_name)
    data = pd.read_csv(file_path)
    all_data.append(data)

# 合并所有数据
merged_data = pd.concat(all_data, ignore_index=True)
merged_output_path = os.path.join(folder_path, "merged_umap_result.csv")
merged_data.to_csv(merged_output_path, index=False)
print(f'Merged data saved to {merged_output_path}')

# 创建全局颜色映射
unique_labels = merged_data['label'].unique()
label_palette = sns.color_palette("tab10", len(unique_labels))
label_palette = dict(zip(unique_labels, label_palette))  # 标签到颜色的映射 tab10 colorblind husl

# 可视化健康人和癌症患者的数据
# 健康人
healthy_data = merged_data[merged_data['ID'] == 'Healthy']
plot_umap(
    data=healthy_data,
    label_palette=label_palette,
    title='UMAP Visualization of Healthy Individuals',
    save_path=os.path.join(folder_path, "healthy_umap.png")
)

# 癌症患者
cancer_data = merged_data[merged_data['ID'] == 'Cancer']
plot_umap(
    data=cancer_data,
    label_palette=label_palette,
    title='UMAP Visualization of Cancer Patients',
    save_path=os.path.join(folder_path, "cancer_umap.png")
)
