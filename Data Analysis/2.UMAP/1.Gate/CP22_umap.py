#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: downsample_umap.py
@time: 2025/2/20 10:11
"""
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_dir)
# # #*************************2.umap可视化(CP22-7标签)****************************
# # #*************************1.Label无占比 umap可视化(CP22-8标签)****************************
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import umap
from sklearn.preprocessing import StandardScaler

data_dir = os.path.join(current_dir, 'Data')
figures_dir = os.path.join(data_dir, 'Figures', 'CP22')
umap_result_dir = os.path.join(current_dir, 'UMAP_Result')
os.makedirs(figures_dir, exist_ok=True)
os.makedirs(umap_result_dir, exist_ok=True)

def compute_umap(features_transformed):
    umap_model = umap.UMAP(n_components=2, n_neighbors=10, min_dist=0.1, metric='euclidean', random_state=42)
    #umap_model = umap.UMAP(n_components=2, n_neighbors=50, min_dist=0.5, metric='euclidean', random_state=42)
    return umap_model.fit_transform(features_transformed)

def plot_umap(reduced_features, data, label_palette, title, save_path, xlim=None, ylim=None):
    plt.figure(figsize=(12, 8))
    unique_labels = data['label'].unique()
    for label_value in unique_labels:
        subset = data[data['label'] == label_value]
        valid_indices = [idx for idx in subset.index if idx < len(reduced_features)]
        if valid_indices:
            plt.scatter(reduced_features[valid_indices, 0], reduced_features[valid_indices, 1],
                        color=[label_palette[label_value]],  # 确保颜色是单一值的列表
                        marker='o',
                        label=f'{label_value}',
                        alpha=0.9)

    plt.title(title, fontsize=16)
    plt.xlabel('UMAP Component 1', fontsize=14)
    plt.ylabel('UMAP Component 2', fontsize=14)
    plt.tick_params(axis='both', labelsize=12)
    plt.legend( title='Label', fontsize=12, ncol=1)#loc='upper left',
    if xlim is not None and ylim is not None:
        plt.xlim(xlim)
        plt.ylim(ylim)
    plt.savefig(save_path, dpi=300)
    plt.show()

# 读取数据
file_path = os.path.join(data_dir, 'CP22_sampled.csv')
data = pd.read_csv(file_path)
# 将小于零的数设置为1
features = data.iloc[:, 1:-1]  # 从第二列到倒数第二列
features = features.applymap(lambda x: 1 if x < 0 else x)
#features_transformed = np.arcsinh(features)
features_transformed = features
# 特征标准化
scaler = StandardScaler()
features_transformed = scaler.fit_transform(features_transformed)
# 计算UMAP
reduced_features = compute_umap(features_transformed)
# 创建色板
unique_labels = data['label'].unique()
label_palette = sns.color_palette("tab10", len(unique_labels))
label_palette = dict(zip(unique_labels, label_palette))  # 标签到颜色的映射husl

# 将降维后的结果与原始数据的ID和label列合并到一个DataFrame中
umap_result = pd.DataFrame(reduced_features, columns=["UMAP_1", "UMAP_2"])
umap_result["ID"] = data["ID"]
umap_result["label"] = data["label"]

# 保存降维后的结果到CSV文件
umap_result.to_csv(os.path.join(umap_result_dir, "CP22_umap_result.csv"), index=False)

# # 计算统一的坐标范围
x_min, x_max = reduced_features[:, 0].min(), reduced_features[:, 0].max()
y_min, y_max = reduced_features[:, 1].min(), reduced_features[:, 1].max()
xlim = (x_min, x_max)
ylim = (y_min, y_max)

# 绘制每个ID的图
id_values = data['ID'].unique()
for id_value in id_values:
    subset_data = data[data['ID'] == id_value]
    plot_umap(reduced_features, subset_data,
              label_palette=label_palette,
              title=f'UMAP with {id_value}',
              save_path=os.path.join(figures_dir, f'umap_with_{id_value}.png'),
              xlim=xlim, ylim=ylim)#
    plot_umap(reduced_features, subset_data,
              label_palette=label_palette,
              title=f'UMAP with {id_value}',
              save_path=os.path.join(figures_dir, f'umap_with_{id_value}.pdf'),
              xlim=xlim, ylim=ylim)#
#
#

#*************************************2.Label有占比***********************************
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import umap
from sklearn.preprocessing import StandardScaler


def compute_umap(features_transformed):
    umap_model = umap.UMAP(n_components=2, n_neighbors=10, min_dist=0.1, metric='euclidean', random_state=42)
    return umap_model.fit_transform(features_transformed)


def plot_umap(reduced_features, data, label_palette, total_counts, title, save_path, xlim=None, ylim=None):
    plt.figure(figsize=(12, 8))
    unique_labels = data['label'].unique()
    legend_handles = []
    legend_labels = []

    for label_value in unique_labels:
        subset = data[data['label'] == label_value]
        valid_indices = [idx for idx in subset.index if idx < len(reduced_features)]
        if valid_indices:
            plt.scatter(reduced_features[valid_indices, 0], reduced_features[valid_indices, 1],
                        color=[label_palette[label_value]],
                        marker='o',
                        alpha=0.9)

            count = len(subset)
            percentage = round((count / total_counts) * 100, 2)
            legend_label = f'{label_value} ({percentage}%)'
            legend_labels.append(legend_label)
            legend_handles.append(plt.Line2D([0], [0], marker='o', color=label_palette[label_value], markersize=10, linestyle='none'))

    plt.title(title, fontsize=16)
    plt.xlabel('UMAP Component 1', fontsize=14)
    plt.ylabel('UMAP Component 2', fontsize=14)
    plt.tick_params(axis='both', labelsize=12)

    plt.legend(legend_handles, legend_labels, title='Label', fontsize=12, ncol=1, loc='upper left',
               bbox_to_anchor=(1.01, 1))

    if xlim is not None and ylim is not None:
        plt.xlim(xlim)
        plt.ylim(ylim)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()


# 读取数据
file_path = os.path.join(data_dir, 'CP22_sampled.csv')
data = pd.read_csv(file_path)

# 将小于零的数设置为1
features = data.iloc[:, 1:-1]
features = features.applymap(lambda x: 1 if x < 0 else x)
# features_transformed = np.arcsinh(features)
features_transformed = features

# 特征标准化
scaler = StandardScaler()
features_transformed = scaler.fit_transform(features_transformed)

# 计算UMAP
reduced_features = compute_umap(features_transformed)

# 创建色板
unique_labels = data['label'].unique()
label_palette = sns.color_palette("tab10", len(unique_labels))
label_palette = dict(zip(unique_labels, label_palette))

# 总数据量
total_counts = len(data)

# 绘制每个ID的图
id_values = data['ID'].unique()
for id_value in id_values:
    subset_data = data[data['ID'] == id_value]
    plot_umap(reduced_features, subset_data,
              label_palette=label_palette,
              total_counts=len(subset_data),  # 这里传入每个ID下的数据总量
              title=f'UMAP with {id_value}',
              save_path=os.path.join(figures_dir, f'umap_with_{id_value}.png'),
              xlim=xlim, ylim=ylim)
    plot_umap(reduced_features, subset_data,
              label_palette=label_palette,
              total_counts=len(subset_data),  # 这里传入每个ID下的数据总量
              title=f'UMAP with {id_value}',
              save_path=os.path.join(figures_dir, f'umap_with_{id_value}.pdf'),
              xlim=xlim, ylim=ylim)


