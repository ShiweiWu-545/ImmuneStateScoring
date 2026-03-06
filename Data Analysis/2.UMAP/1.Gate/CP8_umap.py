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

# # #*************************1.Label鏃犲崰姣?umap鍙鍖?CP8-8鏍囩)****************************
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import umap
from sklearn.preprocessing import StandardScaler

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
                        color=[label_palette[label_value]],  # 纭繚棰滆壊鏄崟涓€鍊肩殑鍒楄〃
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

# 璇诲彇鏁版嵁
file_path = r'Data Analysis\2.UMAP\1.Gate\Data\CP8_sampled.csv'
data = pd.read_csv(file_path)
# 灏嗗皬浜庨浂鐨勬暟璁剧疆涓?
features = data.iloc[:, 1:-1]  # 浠庣浜屽垪鍒板€掓暟绗簩鍒?
features = features.applymap(lambda x: 1 if x < 0 else x)
#features_transformed = np.arcsinh(features)
features_transformed = features
# 鐗瑰緛鏍囧噯鍖?
scaler = StandardScaler()
features_transformed = scaler.fit_transform(features_transformed)
# 璁＄畻UMAP
reduced_features = compute_umap(features_transformed)
# 鍒涘缓鑹叉澘
unique_labels = data['label'].unique()
label_palette = sns.color_palette("tab10", len(unique_labels))
label_palette = dict(zip(unique_labels, label_palette))  # 鏍囩鍒伴鑹茬殑鏄犲皠husl

# 灏嗛檷缁村悗鐨勭粨鏋滀笌鍘熷鏁版嵁鐨処D鍜宭abel鍒楀悎骞跺埌涓€涓狣ataFrame涓?
umap_result = pd.DataFrame(reduced_features, columns=["UMAP_1", "UMAP_2"])
umap_result["ID"] = data["ID"]
umap_result["label"] = data["label"]

# 淇濆瓨闄嶇淮鍚庣殑缁撴灉鍒癈SV鏂囦欢
umap_result.to_csv("UMAP_Result\\CP8_umap_result.csv", index=False)

# # 璁＄畻缁熶竴鐨勫潗鏍囪寖鍥?
x_min, x_max = reduced_features[:, 0].min(), reduced_features[:, 0].max()
y_min, y_max = reduced_features[:, 1].min(), reduced_features[:, 1].max()
xlim = (x_min, x_max)
ylim = (y_min, y_max)

# 缁樺埗姣忎釜ID鐨勫浘
id_values = data['ID'].unique()
for id_value in id_values:
    subset_data = data[data['ID'] == id_value]
    plot_umap(reduced_features, subset_data,
              label_palette=label_palette,
              title=f'UMAP with {id_value}',
              save_path=f'Data\\Figures\\CP8\\umap_with_{id_value}.png',
              xlim=xlim, ylim=ylim)#
    plot_umap(reduced_features, subset_data,
              label_palette=label_palette,
              title=f'UMAP with {id_value}',
              save_path=f'Data\\Figures\\CP8\\umap_with_{id_value}.pdf',
              xlim=xlim, ylim=ylim)#
#
#

#*************************************2.Label鏈夊崰姣?**********************************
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


# 璇诲彇鏁版嵁
file_path = r'Data Analysis\2.UMAP\1.Gate\Data\CP8_sampled.csv'
data = pd.read_csv(file_path)

# 灏嗗皬浜庨浂鐨勬暟璁剧疆涓?
features = data.iloc[:, 1:-1]
features = features.applymap(lambda x: 1 if x < 0 else x)
# features_transformed = np.arcsinh(features)
features_transformed = features

# 鐗瑰緛鏍囧噯鍖?
scaler = StandardScaler()
features_transformed = scaler.fit_transform(features_transformed)

# 璁＄畻UMAP
reduced_features = compute_umap(features_transformed)

# 鍒涘缓鑹叉澘
unique_labels = data['label'].unique()
label_palette = sns.color_palette("tab10", len(unique_labels))
label_palette = dict(zip(unique_labels, label_palette))

# 鎬绘暟鎹噺
total_counts = len(data)

# 缁樺埗姣忎釜ID鐨勫浘
id_values = data['ID'].unique()
for id_value in id_values:
    subset_data = data[data['ID'] == id_value]
    plot_umap(reduced_features, subset_data,
              label_palette=label_palette,
              total_counts=len(subset_data),  # 杩欓噷浼犲叆姣忎釜ID涓嬬殑鏁版嵁鎬婚噺
              title=f'UMAP with {id_value}',
              save_path=f'Data\\Figures\\CP8\\umap_with_{id_value}.png',
              xlim=xlim, ylim=ylim)
    plot_umap(reduced_features, subset_data,
              label_palette=label_palette,
              total_counts=len(subset_data),  # 杩欓噷浼犲叆姣忎釜ID涓嬬殑鏁版嵁鎬婚噺
              title=f'UMAP with {id_value}',
              save_path=f'Data\\Figures\\CP8\\umap_with_{id_value}.pdf',
              xlim=xlim, ylim=ylim)


