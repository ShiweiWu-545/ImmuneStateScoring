#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: MarkerColor.py
@time: 2024/9/13 22:33
"""

# ###*********************************1.原始图*********************************
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# import umap
# from sklearn.preprocessing import StandardScaler
#
#
# def compute_umap(features_transformed):
#     umap_model = umap.UMAP(n_components=2, n_neighbors=10, min_dist=0.1, metric='euclidean', random_state=42)
#     return umap_model.fit_transform(features_transformed)
#
#
# def plot_umap(reduced_features, data, label_palette, title, save_path, save_path1, xlim=None, ylim=None):
#     plt.figure(figsize=(12, 8))
#     unique_labels = data['label'].unique()
#     for label_value in unique_labels:
#         subset = data[data['label'] == label_value]
#         valid_indices = [idx for idx in subset.index if idx < len(reduced_features)]
#         if valid_indices:
#             plt.scatter(reduced_features[valid_indices, 0], reduced_features[valid_indices, 1],
#                         color=[label_palette[label_value]],
#                         marker='o',
#                         label=f'{label_value}',
#                         alpha=0.9)
#     plt.title(title, fontsize=16)
#     plt.xlabel('UMAP_1', fontsize=14)
#     plt.ylabel('UMAP_2', fontsize=14)
#     plt.tick_params(axis='both', labelsize=12)
#     plt.legend(title='Label', fontsize=12, ncol=1)
#     if xlim is not None and ylim is not None:
#         plt.xlim(xlim)
#         plt.ylim(ylim)
#     plt.savefig(save_path, dpi=300)
#     plt.savefig(save_path1, dpi=300)
#     plt.show()
#
#
# # 读取数据
# file_path = r'data\\export_IAT-01_sampled-s.csv'
# data = pd.read_csv(file_path)
# # 将小于零的数设置为1
# features = data.iloc[:, 1:-1]  # 从第二列到倒数第二列
# features = features.applymap(lambda x: 1 if x < 0 else x)
# # 映射特征名称
# # 特征标准化
# scaler = StandardScaler()
# features_transformed = scaler.fit_transform(features)
# # 计算UMAP
# reduced_features = compute_umap(features_transformed)
# # 创建色板
# unique_labels = data['label'].unique()
# label_palette = sns.color_palette("husl", len(unique_labels))
# label_palette = dict(zip(unique_labels, label_palette))  # 标签到颜色的映射
# # 绘制每个ID的图
# id_values = data['ID'].unique()
# for id_value in id_values:
#     subset_data = data[data['ID'] == id_value]
#     plot_umap(reduced_features, subset_data,
#               label_palette=label_palette,
#               title=f'UMAP with {id_value}',
#               save_path=f'data\\\figures\\6labels\\umap_with_{id_value}.png',
#               save_path1=f'data\\\figures\\6labels\\umap_with_{id_value}.pdf'
#               )


#******************************************2.Marker颜色深浅（12个特征）****************************************************
import pandas as pd
import umap
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.preprocessing import StandardScaler
import os

# 读取数据
file_path = r'data\\export_IAT-03_sampled-s.csv'
df = pd.read_csv(file_path)
# 创建自定义渐变色映射
colors = ['blue', 'yellow', 'orange', 'red']
n_bins = 100  # 使用100个颜色等级
cmap_name = 'red_to_blue'
cm = LinearSegmentedColormap.from_list(cmap_name, colors, N=n_bins)

data = df.iloc[:, 1:-1]  # 从第二列到倒数第二列
# 将小于零的数设置为1
features = data.applymap(lambda x: 1 if x < 0 else x)
# 特征标准化
scaler = StandardScaler()
transformed_data = scaler.fit_transform(features)

# UMAP降维
###1号
#umap_model = umap.UMAP(n_components=2, n_neighbors=10, min_dist=0.1, metric='euclidean', random_state=42)
##2
umap_model = umap.UMAP(n_components=2, n_neighbors=10, min_dist=0.1, metric='euclidean', random_state=42)
umap_result = umap_model.fit_transform(transformed_data)

# 将降维结果放入DataFrame中
umap_df = pd.DataFrame(data=umap_result, columns=['UMAP1', 'UMAP2'])

# 根据ID分组
grouped = df.groupby('ID')
# 确保保存图像的目录存在
figures_path = r'data\\figures\6labels'
os.makedirs(figures_path, exist_ok=True)
# 提取ID和label列
ids_labels = df[['ID', 'label']]
# 设定列名和相应的标题映射
column_title_mapping = {
    # 'SSC-H': 'SSC',
    # 'FSC-H': 'FSC',
    'Super Bright 436-A': 'CD10',
    'Pacific Blue-A': 'CD5',
    'eFluor 506-A': 'FVD',
    'BV650-A': 'CD38',
    'BV711-A': 'CD16',
    'BV785-A': 'CD45',
    'FITC-A': 'CD19',
    'PE-A': 'CD24',
    'PE-eFluor 610-A': 'CD20',
    'PerCP-Cy5.5-A': 'CD3',
    'PE-Cy7-A': 'CD27',
    'Alexa Fluor 647-A': 'CD56'
}
# 提取marker列的名称（假设第一行是列名）
marker_names = list(column_title_mapping.keys())
# 选择数值型数据列
df_features = df[marker_names]
for id_value, group in grouped:
    # 获取当前ID的UMAP数据和marker数据
    group_umap = umap_df.loc[group.index]

    # 创建图形
    #fig, axes = plt.subplots(nrows=2, ncols=7, figsize=(28, 6))
    fig, axes = plt.subplots(nrows=3, ncols=4, figsize=(16, 9))
    axes = axes.flatten()
    # ## 初始化标准化器
    # #scaler = StandardScaler()
    # for i, marker in enumerate(marker_names):
    #     ax = axes[i]
    #     # 将小于零的值替换为1
    #     #group[marker] = np.where(group[marker] < 0, 1, group[marker])
    #     # 标准化数据
    #     #standardized_values = scaler.fit_transform(group[[marker]])
    #     #standardized_values = group[[marker]]
    #     # 使用标准化后的值定义颜色
    #     scatter = ax.scatter(group_umap['UMAP1'], group_umap['UMAP2'], c=group[marker], cmap=cm, s=10,
    #                          edgecolor='none')
    #     # 添加colorbar
    #     cbar = plt.colorbar(scatter, ax=ax, orientation='vertical', aspect=10, shrink=0.8, pad=0.1, format='%.1f')#%.1e
    #
    #     # 标记图上的marker
    #     ax.set_xlabel('UMAP_1')
    #     ax.set_ylabel('UMAP_2')
    #     # 增大刻度字体
    #     ax.tick_params(axis='both', labelsize=12)
    #     # 在图中添加文本
    #     ax.text(0.8, 0.9, column_title_mapping[marker], transform=ax.transAxes, ha='center', va='center', fontsize=14,
    #             fontweight='bold')
    ##标准化颜色柱（标准化0-1）
    for i, marker in enumerate(marker_names):
        ax = axes[i]
        # 将小于零的值替换为1
        marker_data = np.where(group[marker] < 0, 1, group[marker])
        # 标准化到0-1
        normalized_values = (marker_data - marker_data.min()) / (marker_data.max() - marker_data.min())
        # 使用标准化后的值定义颜色
        scatter = ax.scatter(group_umap['UMAP1'], group_umap['UMAP2'], c=normalized_values, cmap=cm, s=10,
                             edgecolor='none', vmin=0, vmax=1)
        # 添加colorbar
        cbar = plt.colorbar(scatter, ax=ax, orientation='vertical', aspect=10, shrink=0.8, pad=0.1, format='%.1f')
        #cbar.set_label(marker)
        # 其他图形设置保持不变
        ax.set_xlabel('UMAP_1')
        ax.set_ylabel('UMAP_2')
        ax.tick_params(axis='both', labelsize=12)
        ax.text(0.8, 0.9, column_title_mapping[marker], transform=ax.transAxes, ha='center', va='center', fontsize=14,
                fontweight='bold')
    # # 标准化颜色柱（z-score）
    # for i, marker in enumerate(marker_names):
    #     ax = axes[i]
    #     # 计算z-score
    #     marker_data = group[marker]
    #     mean = marker_data.mean()
    #     std = marker_data.std()
    #     z_scores = (marker_data - mean) / std
    #     # 使用z-score定义颜色
    #     scatter = ax.scatter(group_umap['UMAP1'], group_umap['UMAP2'], c=z_scores, cmap=cm, s=10,
    #                          edgecolor='none', vmin=z_scores.min(), vmax=z_scores.max())
    #     # 添加colorbar
    #     cbar = plt.colorbar(scatter, ax=ax, orientation='vertical', aspect=10, shrink=0.8, pad=0.1, format='%.1f')
    #     # 其他图形设置保持不变
    #     ax.set_xlabel('UMAP_1')
    #     ax.set_ylabel('UMAP_2')
    #     ax.tick_params(axis='both', labelsize=12)
    #     ax.text(0.8, 0.9, column_title_mapping[marker], transform=ax.transAxes, ha='center', va='center', fontsize=14,
    #             fontweight='bold')
    # 调整布局
    plt.tight_layout()
    # 保存图像
    fig_save_path = os.path.join(figures_path, f'UMAP_{id_value}.png')
    plt.savefig(fig_save_path)
    fig_save_path1 = os.path.join(figures_path, f'UMAP_{id_value}.pdf')
    plt.savefig(fig_save_path1)
    plt.show()
    plt.close()  # 关闭图形以节省内存



#*******************************3.Marker颜色深浅（18个特征）******************************************************
# import pandas as pd
# import umap
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.preprocessing import StandardScaler
#
# # 读取数据
# file_path = r'data\\export_IAT-03_sampled-s.csv'
# df = pd.read_csv(file_path)
#
# # 提取ID和label列
# ids_labels = df[['ID', 'label']]
# # 提取marker列的名称（假设第一行是列名）
# marker_names = df.columns[1:-1]  # 假设从第二列开始到倒数第二列是marker
# # 选择数值型数据列
# df_features = df[marker_names]
#
# # 将小于零的数设置为1
# features = df_features.applymap(lambda x: 1 if x < 0 else x)
# # 特征标准化
# scaler = StandardScaler()
# transformed_data = scaler.fit_transform(features)
#
# # UMAP降维
# umap_model = umap.UMAP(n_components=2, n_neighbors=10, min_dist=0.1, metric='euclidean', random_state=42)
# umap_result = umap_model.fit_transform(transformed_data)
#
# # 将降维结果放入DataFrame中
# umap_df = pd.DataFrame(data=umap_result, columns=['UMAP1', 'UMAP2'])
#
# # 根据ID分组
# grouped = df.groupby('ID')
#
# for id_value, group in grouped:
#     # 获取当前ID的UMAP数据和marker数据
#     group_umap = umap_df.loc[group.index]
#     # 创建图形
#     fig, axes = plt.subplots(nrows=3, ncols=6, figsize=(24, 12))
#     axes = axes.flatten()
#
#     for i, marker in enumerate(marker_names):
#         ax = axes[i]
#         # 根据marker的表达量定义颜色
#         scatter = ax.scatter(group_umap['UMAP1'], group_umap['UMAP2'], c=group[marker], cmap='cividis', s=10,
#                              edgecolor='none')
#         # 添加colorbar
#         cbar = plt.colorbar(scatter, ax=ax, orientation='vertical')
#         cbar.set_label(marker)
#         # 标记图上的marker
#         ax.set_title(f'{marker}')
#         ax.set_xlabel('UMAP Dimension 1')
#         ax.set_ylabel('UMAP Dimension 2')
#         ax.grid(True)
#
#     # 调整布局
#     plt.tight_layout()
#     # 保存图像
#     fig_save_path = f'data\\\figures\\6labels\\UMAP_{id_value}.png'
#     plt.savefig(fig_save_path)
#     plt.show()
#     plt.close()  # 关闭图形以节省内存