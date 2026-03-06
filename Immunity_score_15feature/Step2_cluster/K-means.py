#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: K-means.py
@time: 2024/12/5 19:46
"""
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_dir)
#*************************1.直接聚类数量制定***********************
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

# # 读取数据集
# df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm.csv', encoding='gbk')  # P10_CP8_log(x+1)_norm.csv
# data = df.iloc[:, 10:25]  # 假设数据从第10列到第25列
# numeric_columns = data.select_dtypes(include=[np.number]).columns
# data = data[numeric_columns]  # 只选择数值型数据
#
# DEBUG = True
#
# def debug(*args, **kwargs):
#     global DEBUG
#     if DEBUG:
#         print(*args, **kwargs)
#
# np.random.seed(0)
#
# # K-means算法
# # def KMeans_clustering(Y, K, times):
# #     # 初始化K-means模型
# #     kmeans = KMeans(n_clusters=K, n_init=10, max_iter=times, random_state=0)
# #     # 拟合模型并预测类别
# #     kmeans.fit(Y)
# #     labels = kmeans.labels_
# #     centroids = kmeans.cluster_centers_
# #     debug(f"Cluster centroids:\n{centroids}")
# #     # 计算聚类结果的轮廓系数
# #     silhouette = silhouette_score(Y, labels)
# #     debug(f"Silhouette score: {silhouette}")
# #     # 返回聚类结果和质心
# #     return labels, centroids
#
# def KMeans_clustering(Y, K, times):
#     kmeans = KMeans(n_clusters=K, n_init=20, max_iter=200, tol=1e-5)#, random_state=0
#     kmeans.fit(Y)
#     labels = kmeans.labels_
#     centroids = kmeans.cluster_centers_
#     debug(f"Cluster centroids:\n{centroids}")
#     silhouette = silhouette_score(Y, labels)
#     debug(f"Silhouette score: {silhouette}")
#     return labels, centroids
#
# # 数据
# Y = data
# matY = np.matrix(Y, copy=True)
#
# # 模型个数，即聚类的类别个数
# K = 3
#
# # 计算K-means聚类
# labels, centroids = KMeans_clustering(matY, K, 100)
#
# # 将分类结果整合到原始数据中
# df['category'] = labels
# df.to_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3.csv', index=False)  # 保存分类结果

#*************************1.直接聚类数量制定(加上簇内平方和CSS)***********************
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

# 读取数据集
df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm.csv', encoding='gbk')  # P10_CP8_log(x+1)_norm.csv
data = df.iloc[:, 10:25]  # 假设数据从第10列到第25列
numeric_columns = data.select_dtypes(include=[np.number]).columns
data = data[numeric_columns]  # 只选择数值型数据

DEBUG = True

def debug(*args, **kwargs):
    global DEBUG
    if DEBUG:
        print(*args, **kwargs)

np.random.seed(0)

# K-means算法
def KMeans_clustering(Y, K, times):
    Y = np.asarray(Y)
    kmeans = KMeans(n_clusters=K, n_init=20, max_iter=times, tol=1e-5, random_state=0)
    kmeans.fit(Y)
    labels = kmeans.labels_
    centroids = kmeans.cluster_centers_
    debug(f"Cluster centroids:\n{centroids}")
    silhouette = silhouette_score(Y, labels)
    debug(f"Silhouette score: {silhouette}")
    return labels, centroids, kmeans.inertia_

# 数据
Y = data
matY = np.asarray(Y)

# 模型个数，即聚类的类别个数
K = 3

# 记录每次迭代的簇内平方和
inertia_history = []

# 模拟多次 K-means 迭代，记录簇内平方和
for iteration in range(1, 21):  # 假设运行 20 次迭代
    kmeans = KMeans(n_clusters=K, n_init=20, max_iter=iteration, tol=1e-5, random_state=0)
    kmeans.fit(Y)
    inertia_history.append(kmeans.inertia_)

# 绘制簇内平方和随迭代次数的变化
plt.figure(figsize=(8, 6))
plt.plot(range(1, 21), inertia_history, marker='o', linestyle='-', color='b')
#plt.title('Inertia (Cluster Sum of Squares) vs. Iterations')
plt.xlabel('Iteration',fontsize=14)
plt.ylabel('Inertia',fontsize=14)
# 设置坐标刻度字体大小
plt.xticks(fontsize=14)  # x 轴刻度字体大小
plt.yticks(fontsize=14)  # y 轴刻度字体大小
#plt.grid(True)
plt.savefig('total_CSS.pdf', dpi=300, bbox_inches='tight')
plt.savefig('total_CSS.jpg', dpi=300, bbox_inches='tight')
plt.show()

# 计算最终的 K-means 聚类结果
labels, centroids, final_inertia = KMeans_clustering(matY, K, 100)

# 将分类结果整合到原始数据中
df['category'] = labels
#df.to_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3.csv', index=False)  # 保存分类结果










# ***********************2.绘制聚类结果图（可视化）***********************************
#1.tsne可视化pca
pca = PCA(n_components=2)  # 降到2维便于可视化
pca_result = pca.fit_transform(Y)

plt.figure(figsize=(8, 6))
for i in range(K):
    plt.scatter(pca_result[labels == i, 0], pca_result[labels == i, 1], label=f'group {i+1}')
#plt.scatter(centroids[:, 0], centroids[:, 1], s=300, c='red', marker='X', label='Centroids')  # 绘制质心
plt.title('K-means Clustering with PCA')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend()
plt.savefig('K-means_Clustering with PCA.jpg')
plt.savefig('K-means_Clustering with PCA.pdf')
plt.show()

#2.tsne可视化
tsne = TSNE(n_components=2, perplexity=50, random_state=0)
tsne_result = tsne.fit_transform(Y)
plt.figure(figsize=(8, 6))
for i in range(K):
    plt.scatter(tsne_result[labels == i, 0], tsne_result[labels == i, 1], label=f'group {i+1}')
plt.title('K-means Clustering with t-SNE')
plt.xlabel('t-SNE Component 1')
plt.ylabel('t-SNE Component 2')
plt.legend()
plt.savefig('K-means_Clustering with t-SNE.jpg')
plt.savefig('K-means_Clustering with t-SNE.pdf')
plt.show()

#3.umap可视化
umap_reducer = umap.UMAP(min_dist=0.01, random_state=0)
umap_result = umap_reducer.fit_transform(Y)
plt.figure(figsize=(8, 6))
for i in range(K):
    plt.scatter(umap_result[labels == i, 0], umap_result[labels == i, 1], label=f'group {i+1}')
plt.title('K-means Clustering with UMAP')
plt.xlabel('UMAP Component 1')
plt.ylabel('UMAP Component 2')
plt.legend()
plt.savefig('K-means_Clustering with UMAP.jpg')
plt.savefig('K-means_Clustering with UMAP.pdf')
plt.show()

#***********************4.三个图合并************************
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

# 假设 Y 是数据，K 是聚类数，labels 是每个样本的聚类标签

# 创建一个1行3列的布局
fig, axes = plt.subplots(1, 3, figsize=(24, 6))  # 设定一个 1x3 的子图布局

# 1. PCA可视化
pca = PCA(n_components=2)  # 降到2维便于可视化
pca_result = pca.fit_transform(Y)

for i in range(K):
    axes[0].scatter(pca_result[labels == i, 0], pca_result[labels == i, 1], label=f'group {i+1}')
axes[0].set_title('K-means Clustering with PCA')
axes[0].set_xlabel('Principal Component 1')
axes[0].set_ylabel('Principal Component 2')
axes[0].legend()

# 2. t-SNE可视化
tsne = TSNE(n_components=2, perplexity=50, random_state=0)
tsne_result = tsne.fit_transform(Y)

for i in range(K):
    axes[1].scatter(tsne_result[labels == i, 0], tsne_result[labels == i, 1], label=f'group {i+1}')
axes[1].set_title('K-means Clustering with t-SNE')
axes[1].set_xlabel('t-SNE Component 1')
axes[1].set_ylabel('t-SNE Component 2')
axes[1].legend()

# 3. UMAP可视化
umap_reducer = umap.UMAP(min_dist=0.01, random_state=0)
umap_result = umap_reducer.fit_transform(Y)

for i in range(K):
    axes[2].scatter(umap_result[labels == i, 0], umap_result[labels == i, 1], label=f'group {i+1}')
axes[2].set_title('K-means Clustering with UMAP')
axes[2].set_xlabel('UMAP Component 1')
axes[2].set_ylabel('UMAP Component 2')
axes[2].legend()

# 调整布局，防止重叠
plt.tight_layout()

# 保存图片
plt.savefig('K-means_Clustering_Merged.jpg')
plt.savefig('K-means_Clustering_Merged.pdf')

# 显示合并后的图
plt.show()
