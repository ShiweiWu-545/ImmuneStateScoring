#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: Evalution_K.py
@time: 2024/12/5 16:29
"""
from sklearn.cluster import KMeans
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

# 读取数据集
df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm.csv', encoding='gbk')
data = df.iloc[:, 10:25]  # 假设数据从第10列到第40列
numeric_columns = data.select_dtypes(include=[np.number]).columns
data = data[numeric_columns]  # 只选择数值型数据

# 初始化存储轮廓系数的列表
silhouette_scores = []
calinski_scores = []
davies_scores = []

# 从2到10聚类数
for K in range(2, 11):
    # 使用KMeans进行聚类
    kmeans = KMeans(n_clusters=K, random_state=0)
    kmeans.fit(data)

    # 获取聚类标签
    labels = kmeans.labels_

    # 计算轮廓系数
    silhouette = silhouette_score(data, labels)
    silhouette_scores.append(silhouette)

    # 计算Calinski-Harabasz index
    calinski = calinski_harabasz_score(data, labels)
    calinski_scores.append(calinski)

    # 计算Davies-Bouldin index
    davies = davies_bouldin_score(data, labels)
    davies_scores.append(davies)

    # 打印每个K值的指标
    print(
        f"K={K}, Silhouette score={silhouette:.4f}, Calinski-Harabasz score={calinski:.4f}, Davies-Bouldin score={davies:.4f}")

# 绘制轮廓系数随K变化的图
plt.figure(figsize=(10, 6))
plt.subplot(3, 1, 1)
plt.plot(range(2, 11), silhouette_scores, marker='o', color='b')
plt.xlabel('Number of Clusters (K)', fontsize=12)
plt.ylabel('Silhouette Score', fontsize=12)
plt.title('Silhouette Score for Different K Values', fontsize=14)

# 绘制Calinski-Harabasz Index随K变化的图
plt.subplot(3, 1, 2)
plt.plot(range(2, 11), calinski_scores, marker='o', color='g')
plt.xlabel('Number of Clusters (K)', fontsize=12)
plt.ylabel('Calinski-Harabasz Index', fontsize=12)
plt.title('Calinski-Harabasz Index for Different K Values', fontsize=14)

# 绘制Davies-Bouldin Index随K变化的图
plt.subplot(3, 1, 3)
plt.plot(range(2, 11), davies_scores, marker='o', color='r')
plt.xlabel('Number of Clusters (K)', fontsize=12)
plt.ylabel('Davies-Bouldin Index', fontsize=12)
plt.title('Davies-Bouldin Index for Different K Values', fontsize=14)

# 调整坐标轴刻度字体大小
plt.tight_layout()
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)

# 保存图像
plt.savefig('train_dataset_k-means_Clustering_Indices.tif', dpi=300)
plt.savefig('train_dataset_k-means_Clustering_Indices.pdf', dpi=300)
plt.show()



#**************************2.EM-GMM***********************************
from sklearn.cluster import KMeans
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

# 读取数据集
df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm.csv', encoding='gbk')
data = df.iloc[:, 10:25]  # 假设数据从第10列到第25列
numeric_columns = data.select_dtypes(include=[np.number]).columns
data = data[numeric_columns]  # 只选择数值型数据

DEBUG = True


def debug(*args, **kwargs):
    global DEBUG
    if DEBUG:
        print(*args, **kwargs)


np.random.seed(0)


# 定义高斯分布概率密度函数
def phi(Y, mu_k, cov_k):
    norm = multivariate_normal(mean=mu_k, cov=cov_k)
    return norm.pdf(Y)


# E步：计算响应度矩阵
def getExpectation(Y, mu, cov, alpha):
    N = Y.shape[0]
    K = alpha.shape[0]
    gamma = np.mat(np.zeros((N, K)))
    prob = np.zeros((N, K))

    for k in range(K):
        prob[:, k] = phi(Y, mu[k], cov[k])

    prob = np.mat(prob)

    for k in range(K):
        gamma[:, k] = alpha[k] * prob[:, k]

    for i in range(N):
        gamma[i, :] /= np.sum(gamma[i, :])  # 归一化

    return gamma


# M步：最大化步骤，更新模型参数
def maximize(Y, gamma):
    N, D = Y.shape
    K = gamma.shape[1]
    mu = np.zeros((K, D))
    cov = []
    alpha = np.zeros(K)

    for k in range(K):
        Nk = np.nansum(gamma[:, k])  # 响应度之和
        mu[k, :] = np.sum(np.multiply(Y, gamma[:, k]), axis=0) / Nk  # 更新均值
        cov_k = (Y - mu[k]).T @ np.multiply((Y - mu[k]), gamma[:, k]) / Nk  # 更新协方差
        cov.append(cov_k)
        alpha[k] = Nk / N  # 更新模型的权重

    cov = np.array(cov)
    return mu, cov, alpha


# 初始化参数
def init_params(shape, K):
    N, D = shape
    mu = np.random.rand(K, D)
    cov = np.array([np.eye(D)] * K)
    alpha = np.array([1.0 / K] * K)
    debug("Parameters initialized.")
    return mu, cov, alpha


# GMM-EM 算法
def GMM_EM(Y, K, times):
    Y = Y  # 如果需要归一化，可以在这里加上归一化代码
    # Y = scale_data(Y)
    mu, cov, alpha = init_params(Y.shape, K)

    log_likelihoods = []  # 用于存储每次迭代的对数似然度

    for i in range(times):
        # E步：计算响应度矩阵
        gamma = getExpectation(Y, mu, cov, alpha)

        # M步：更新模型参数
        mu, cov, alpha = maximize(Y, gamma)

        # 计算当前模型的对数似然度，并保存
        log_likelihood_value = log_likelihood(Y, mu, cov, alpha)
        log_likelihoods.append(log_likelihood_value)
        debug(f"Iteration {i+1}, log-likelihood: {log_likelihood_value}")

    debug("{sep} Result {sep}".format(sep="-" * 20))
    debug("mu:", mu, "cov:", cov, "alpha:", alpha, sep="\n")

    # 绘制对数似然度变化曲线
    plt.plot(log_likelihoods)
    plt.xlabel('Iterations')
    plt.ylabel('Log-Likelihood')
    plt.title('Log-Likelihood Convergence')
    plt.grid(True)
    plt.savefig('train_dataset_Log-Likelihood.tif', dpi=300)
    plt.savefig('train_dataset_Log-Likelihood.pdf', dpi=300)
    plt.show()
    return mu, cov, alpha


# 计算对数似然度
def log_likelihood(Y, mu, cov, alpha):
    N = Y.shape[0]
    K = alpha.shape[0]
    likelihood = 0

    for i in range(N):
        prob = 0
        for k in range(K):
            prob += alpha[k] * phi(Y[i], mu[k], cov[k])
        likelihood += np.log(prob)

    return likelihood


# 数据
Y = data
matY = np.matrix(Y, copy=True)

# 循环计算k值从2到10的聚类效果评估指标
for K in range(2, 11):
    # 计算 GMM 模型参数
    mu, cov, alpha = GMM_EM(matY, K, 50)

    # 根据 GMM 模型，对样本数据进行聚类，一个模型对应一个类别
    N = Y.shape[0]
    gamma = getExpectation(matY, mu, cov, alpha)

    # 对每个样本，求响应度最大的模型下标，作为其类别标识
    category = gamma.argmax(axis=1).flatten().tolist()[0]

    # 计算聚类效果评估指标
    sil_score = silhouette_score(Y, category)
    calinski_harabasz = calinski_harabasz_score(Y, category)
    davies_bouldin = davies_bouldin_score(Y, category)

    print(f"K = {K}")
    print(f"Silhouette Score: {sil_score:.4f}")
    print(f"Calinski-Harabasz Index: {calinski_harabasz:.4f}")
    print(f"Davies-Bouldin Index: {davies_bouldin:.4f}")
    print("-" * 40)

