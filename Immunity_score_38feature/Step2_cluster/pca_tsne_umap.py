#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: pca_tsne_umap.py
@time: 2025/2/18 22:13
"""
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_dir)

# ***********************2.绘制聚类结果图（可视化）***********************************
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
import pandas as pd

# 读取聚类结果
df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3.csv')

# 获取类别和特征矩阵
labels = df['category'].values
Y = df.iloc[:,10:48]  # 假设特征列在 CSV 文件中，排除 'category' 列
print(Y)
# 1. PCA 可视化
pca = PCA(n_components=2)  # 降到2维便于可视化
pca_result = pca.fit_transform(Y)

plt.figure(figsize=(8, 6))
for i in range(len(set(labels))):  # 假设 K 为类别数目
    plt.scatter(pca_result[labels == i, 0], pca_result[labels == i, 1], label=f'group {i}')
plt.title('K-means Clustering with PCA')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend()
plt.savefig('pca.jpg')
plt.savefig('pca.pdf')
plt.show()

# 2. t-SNE 可视化
tsne = TSNE(n_components=2, perplexity=50, random_state=0)
tsne_result = tsne.fit_transform(Y)

plt.figure(figsize=(8, 6))
for i in range(len(set(labels))):
    plt.scatter(tsne_result[labels == i, 0], tsne_result[labels == i, 1], label=f'group {i}')
plt.title('K-means Clustering with t-SNE')
plt.xlabel('t-SNE Component 1')
plt.ylabel('t-SNE Component 2')
plt.legend()
plt.savefig('tsne.jpg')
plt.savefig('tsne.pdf')
plt.show()

# 3. UMAP 可视化
umap_reducer = umap.UMAP(min_dist=0.01, random_state=0)
umap_result = umap_reducer.fit_transform(Y)

plt.figure(figsize=(8, 6))
for i in range(len(set(labels))):
    plt.scatter(umap_result[labels == i, 0], umap_result[labels == i, 1], label=f'group {i}')
plt.title('K-means Clustering with UMAP')
plt.xlabel('UMAP Component 1')
plt.ylabel('UMAP Component 2')
plt.legend()
plt.savefig('umap.jpg')
plt.savefig('umap.pdf')
plt.show()

# 4. 绘制三合一图表
fig, axes = plt.subplots(1, 3, figsize=(24, 6))  # 总宽度为24，高度为6

# 1. PCA 可视化
pca = PCA(n_components=2)
pca_result = pca.fit_transform(Y)
for i in range(len(set(labels))):
    axes[0].scatter(pca_result[labels == i, 0], pca_result[labels == i, 1], label=f'group {i}')
axes[0].set_title('K-means Clustering with PCA')
axes[0].set_xlabel('Principal Component 1')
axes[0].set_ylabel('Principal Component 2')
axes[0].legend()

# 2. t-SNE 可视化
tsne = TSNE(n_components=2, perplexity=50, random_state=0)
tsne_result = tsne.fit_transform(Y)
for i in range(len(set(labels))):
    axes[1].scatter(tsne_result[labels == i, 0], tsne_result[labels == i, 1], label=f'group {i}')
axes[1].set_title('K-means Clustering with t-SNE')
axes[1].set_xlabel('t-SNE Component 1')
axes[1].set_ylabel('t-SNE Component 2')
axes[1].legend()

# 3. UMAP 可视化
umap_reducer = umap.UMAP(min_dist=0.01, random_state=0)
umap_result = umap_reducer.fit_transform(Y)
for i in range(len(set(labels))):
    axes[2].scatter(umap_result[labels == i, 0], umap_result[labels == i, 1], label=f'group {i}')
axes[2].set_title('K-means Clustering with UMAP')
axes[2].set_xlabel('UMAP Component 1')
axes[2].set_ylabel('UMAP Component 2')
axes[2].legend()

# 调整子图之间的间距
plt.tight_layout()
plt.savefig('umap_tsne_pca.jpg',dpi=300)
plt.savefig('umap_tsne_pca.pdf')
plt.show()


# # 创建一个 1 行 3 列的子图
# fig, axes = plt.subplots(1, 3, figsize=(24, 6))  # 总宽度为 24，高度为 6
#
# # 1. PCA 可视化
# pca = PCA(n_components=2)  # 降到2维便于可视化
# pca_result = pca.fit_transform(Y)
# for i in range(K):
#     axes[0].scatter(pca_result[labels == i, 0], pca_result[labels == i, 1], label=f'group {i}')
# axes[0].set_title('K-means Clustering with PCA')
# axes[0].set_xlabel('Principal Component 1')
# axes[0].set_ylabel('Principal Component 2')
# axes[0].legend()
#
# # 2. t-SNE 可视化
# tsne = TSNE(n_components=2, perplexity=50, random_state=0)
# tsne_result = tsne.fit_transform(Y)
# for i in range(K):
#     axes[1].scatter(tsne_result[labels == i, 0], tsne_result[labels == i, 1], label=f'group {i}')
# axes[1].set_title('K-means Clustering with t-SNE')
# axes[1].set_xlabel('t-SNE Component 1')
# axes[1].set_ylabel('t-SNE Component 2')
# axes[1].legend()
#
# # 3. UMAP 可视化
# umap_reducer = umap.UMAP(min_dist=0.01, random_state=0)
# umap_result = umap_reducer.fit_transform(Y)
# for i in range(K):
#     axes[2].scatter(umap_result[labels == i, 0], umap_result[labels == i, 1], label=f'group {i}')
# axes[2].set_title('K-means Clustering with UMAP')
# axes[2].set_xlabel('UMAP Component 1')
# axes[2].set_ylabel('UMAP Component 2')
# axes[2].legend()
#
# # 调整子图之间的间距
# plt.tight_layout()
# plt.savefig('umap_tsne_pca.jpg', dpi=300, bbox_inches='tight')
# plt.savefig('umap_tsne_pca.pdf', dpi=300, bbox_inches='tight')
# plt.show()