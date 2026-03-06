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

# #*************************1.直接聚类数量制定(没有簇内平方和CSS)***********************
# from sklearn.metrics import silhouette_score
# from sklearn.cluster import KMeans
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from sklearn.decomposition import PCA
# from sklearn.manifold import TSNE
# import umap
#
# # 读取数据集
# df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm.csv', encoding='gbk')  # P10_CP8_log(x+1)_norm.csv
# data = df.iloc[:, 10:48]  # 假设数据从第10列到第25列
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
#     kmeans = KMeans(n_clusters=K, n_init=20, max_iter=200, tol=1e-5, random_state=0)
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
#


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
data = df.iloc[:, 10:48]  # 假设数据从第10列到第25列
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
matY = np.asarray(Y, dtype=float)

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
df.to_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3.csv', index=False)  # 保存分类结果

#
# # ***********************2.绘制聚类结果图（可视化）***********************************
# #1.tsne可视化pca
# pca = PCA(n_components=2)  # 降到2维便于可视化
# pca_result = pca.fit_transform(Y)
#
# plt.figure(figsize=(8, 6))
# for i in range(K):
#     plt.scatter(pca_result[labels == i, 0], pca_result[labels == i, 1], label=f'group {i}')
# #plt.scatter(centroids[:, 0], centroids[:, 1], s=300, c='red', marker='X', label='Centroids')  # 绘制质心
# plt.title('K-means Clustering with PCA')
# plt.xlabel('Principal Component 1')
# plt.ylabel('Principal Component 2')
# plt.legend()
# plt.savefig('pca.jpg', dpi=300, bbox_inches='tight')
# plt.savefig('pca.pdf', dpi=300, bbox_inches='tight')
# plt.show()
#
# #2.tsne可视化
# tsne = TSNE(n_components=2, perplexity=50, random_state=0)
# tsne_result = tsne.fit_transform(Y)
# plt.figure(figsize=(8, 6))
# for i in range(K):
#     plt.scatter(tsne_result[labels == i, 0], tsne_result[labels == i, 1], label=f'group {i}')
# plt.title('K-means Clustering with t-SNE')
# plt.xlabel('t-SNE Component 1')
# plt.ylabel('t-SNE Component 2')
# plt.legend()
# plt.savefig('tsne.jpg', dpi=300, bbox_inches='tight')
# plt.savefig('tsne.pdf', dpi=300, bbox_inches='tight')
# plt.show()
#
# #3.umap可视化
# umap_reducer = umap.UMAP(min_dist=0.01, random_state=0)
# umap_result = umap_reducer.fit_transform(Y)
# plt.figure(figsize=(8, 6))
# for i in range(K):
#     plt.scatter(umap_result[labels == i, 0], umap_result[labels == i, 1], label=f'group {i}')
# plt.title('K-means Clustering with UMAP')
# plt.xlabel('UMAP Component 1')
# plt.ylabel('UMAP Component 2')
# plt.legend()
# plt.savefig('umap.jpg', dpi=300, bbox_inches='tight')
# plt.savefig('umap.pdf', dpi=300, bbox_inches='tight')
# plt.show()
#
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














# 可视化聚类结果 (PCA降维到2D进行可视化)
# # PCA降维到2维
# pca = PCA(n_components=2)
# Y_pca = pca.fit_transform(Y)
#
# # t-SNE降维到2维
# tsne = TSNE(n_components=2, random_state=42)
# Y_tsne = tsne.fit_transform(Y)
#
# # UMAP降维到2维
# umap_model = umap.UMAP(n_components=2, random_state=42)
# Y_umap = umap_model.fit_transform(Y)
#
# # 创建图形对象
# fig, axs = plt.subplots(1, 3, figsize=(18, 6))
#
# # PCA可视化
# scatter_pca = axs[0].scatter(Y_pca[:, 0], Y_pca[:, 1], c=labels, cmap='viridis', marker='o')
# axs[0].set_title("PCA")
# axs[0].set_xlabel("PCA Component 1")
# axs[0].set_ylabel("PCA Component 2")
#
#
# # t-SNE可视化
# scatter_tsne = axs[1].scatter(Y_tsne[:, 0], Y_tsne[:, 1], c=labels, cmap='viridis', marker='o')
# axs[1].set_title("t-SNE")
# axs[1].set_xlabel("t-SNE Component 1")
# axs[1].set_ylabel("t-SNE Component 2")
#
#
# # UMAP可视化
# scatter_umap = axs[2].scatter(Y_umap[:, 0], Y_umap[:, 1], c=labels, cmap='viridis', marker='o')
# axs[2].set_title("UMAP")
# axs[2].set_xlabel("UMAP Component 1")
# axs[2].set_ylabel("UMAP Component 2")
#
#
# # 显示图形
# plt.tight_layout()
# plt.savefig('KMeans_visual_plot.jpg', dpi=300, bbox_inches='tight')
# plt.savefig('KMeans_visual_plot.pdf', dpi=300, bbox_inches='tight')
# plt.show()

# # ##***************************************2.添加三个评估指标*****************************
# from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
# from sklearn.cluster import KMeans
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
#
# # 读取数据集
# df = pd.read_csv('CP10_CP8_CP26_31pfeature_log(x+1)_norm.csv', encoding='gbk')  # P10_CP8_log(x+1)_norm.csv
# data = df.iloc[:, 10:41]  # 假设数据从第10列到第25列
# numeric_columns = data.select_dtypes(include=[np.number]).columns
# data = data[numeric_columns]  # 只选择数值型数据
#
# DEBUG = True
#
#
# def debug(*args, **kwargs):
#     global DEBUG
#     if DEBUG:
#         print(*args, **kwargs)
#
#
# np.random.seed(0)
#
#
# # K-means算法
# def KMeans_clustering(Y, K, times):
#     # 初始化K-means模型
#     kmeans = KMeans(n_clusters=K, n_init=10, max_iter=times, random_state=0)
#     # 拟合模型并预测类别
#     kmeans.fit(Y)
#     labels = kmeans.labels_
#     centroids = kmeans.cluster_centers_
#     debug(f"Cluster centroids:\n{centroids}")
#
#     # 计算聚类结果的轮廓系数
#     silhouette = silhouette_score(Y, labels)
#     debug(f"Silhouette score: {silhouette}")
#
#     # 计算Calinski-Harabasz index
#     calinski = calinski_harabasz_score(Y, labels)
#     debug(f"Calinski-Harabasz score: {calinski}")
#
#     # 计算Davies-Bouldin index
#     davies = davies_bouldin_score(Y, labels)
#     debug(f"Davies-Bouldin score: {davies}")
#
#     # 返回聚类结果、质心、轮廓系数、Calinski-Harabasz index和Davies-Bouldin index
#     return labels, centroids, silhouette, calinski, davies
#
#
# # 数据
# Y = data
# matY = np.matrix(Y, copy=True)
#
# # 存储不同K值下的指标
# silhouette_scores = []
# calinski_scores = []
# davies_scores = []
#
# # 遍历K值从2到10
# for K in range(2, 11):
#     labels, centroids, silhouette, calinski, davies = KMeans_clustering(matY, K, 100)
#     silhouette_scores.append(silhouette)
#     calinski_scores.append(calinski)
#     davies_scores.append(davies)
#
# # 绘制各个指标与K值的关系图
# plt.figure(figsize=(10, 12))
#
# # 绘制轮廓系数
# plt.subplot(3, 1, 1)
# plt.plot(range(2, 11), silhouette_scores, marker='o')
# plt.xlabel('Number of Clusters (K)', fontsize=14)
# plt.ylabel('Silhouette Score', fontsize=14)
# plt.title('Silhouette Score for Different K Values', fontsize=16)
#
# # 绘制Calinski-Harabasz Index
# plt.subplot(3, 1, 2)
# plt.plot(range(2, 11), calinski_scores, marker='o', color='g')
# plt.xlabel('Number of Clusters (K)', fontsize=14)
# plt.ylabel('Calinski-Harabasz Index', fontsize=14)
# plt.title('Calinski-Harabasz Index for Different K Values', fontsize=16)
#
# # 绘制Davies-Bouldin Index
# plt.subplot(3, 1, 3)
# plt.plot(range(2, 11), davies_scores, marker='o', color='r')
# plt.xlabel('Number of Clusters (K)', fontsize=14)
# plt.ylabel('Davies-Bouldin Index', fontsize=14)
# plt.title('Davies-Bouldin Index for Different K Values', fontsize=16)
#
# # 调整布局，避免重叠
# plt.tight_layout()
# plt.xticks(fontsize=12)
# plt.yticks(fontsize=12)
#
# # 保存图像
# plt.savefig('Clustering_Indices.jpg', dpi=300, bbox_inches='tight')
# plt.savefig('Clustering_Indices.pdf', dpi=300, bbox_inches='tight')
# plt.show()
#
# # 输出最优K值对应的轮廓系数、Calinski-Harabasz Index和Davies-Bouldin Index
# best_k = np.argmax(silhouette_scores) + 2  # 因为range从2开始
# best_silhouette = silhouette_scores[best_k - 2]
# best_calinski = calinski_scores[best_k - 2]
# best_davies = davies_scores[best_k - 2]
#
# print(
#     f"Best K: {best_k} with silhouette score: {best_silhouette}, Calinski-Harabasz score: {best_calinski}, Davies-Bouldin score: {best_davies}")
#
# # 使用最佳K值进行最终聚类
# labels, centroids, silhouette, calinski, davies = KMeans_clustering(matY, best_k, 100)
#
# # 将分类结果整合到原始数据中
# df['category'] = labels
# df.to_csv('CP10_CP8_CP26_31pfeature_log(x+1)_norm_classified_best_kmeans.csv', index=False)  # 保存分类结果
#
#

