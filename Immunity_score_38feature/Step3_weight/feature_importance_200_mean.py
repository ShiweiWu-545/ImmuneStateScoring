#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: feature_importance_200_mean.py
@time: 2025/4/9 22:22
"""
# 导入必要的库
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
from scipy import interp
import seaborn as sns

# 加载数据
df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3-1.csv', encoding='gbk')

# 定义特征列和标签列
col = [
    "WBC", "Neutrophils", "Lymphocytes", "Monocytes", "Eosinophils", "Basophils",
    "Neutrophils%", "Lymphocytes%", "Monocytes%", "Eosinophils%", "Basophils%",
    "NLR", "MLR", "ELR", "BLR",
    "T_cells%", "B_cells%", "NK_cells%",
    "CD4+TEMRA%", "CD4+Tn%", "CD4+Tcm%", "CD4+Ttm%", "CD4+Tem%", "Tregs%",
    "CD4+Tm%", "CD4+T%",
    "immature_NK_cells%", "Mature_NK_cells%", "B_naive%", "B_memory%",
    "CD8+T%", "CD8+TEMRA%", "CD8+Tn%", "CD8+Tcm%", "CD8+Ttm%", "CD8+Tem%", "CD8+Tm%",
    "CD4/CD8"
]

X = df[col].values
Y = df.iloc[:, -1].values

# 初始化存储特征重要性的列表
lightgbm_importances = []
rf_importances = []
xgb_importances = []

# 循环1000次
for i in range(1000):
    # 划分训练集和测试集
    x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=i)

    # LightGBM
    gbm = lgb.LGBMClassifier(num_leaves=31, learning_rate=0.1, n_estimators=40,max_bin=256,max_depth=-1)#num_leaves=31, learning_rate=0.9, n_estimators=40, max_bin=256, max_depth=5
    gbm.fit(x_train, y_train)
    booster = gbm.booster_
    importance = booster.feature_importance(importance_type='split')
    total_sum = np.sum(importance)
    importance = importance / total_sum  # 归一化
    lightgbm_importances.append(importance)

    # 随机森林
    forest = RandomForestClassifier(n_estimators=100,
    random_state=0,
    n_jobs=-1)#n_estimators=100, random_state=i, n_jobs=-1, max_depth=10
    forest.fit(x_train, y_train)
    importances = forest.feature_importances_
    importances = importances / np.sum(importances)  # 归一化
    rf_importances.append(importances)

    # XGBoost
    xgb_model = xgb.XGBClassifier(learning_rate=0.5, n_estimators=40, max_depth=3)#learning_rate=0.05, n_estimators=100, max_depth=3
    xgb_model.fit(x_train, y_train)
    importances = xgb_model.get_booster().get_score(importance_type='weight')
    feature_names = {f'f{i}': col[i] for i in range(len(col))}
    importances = {feature_names[k]: v for k, v in importances.items()}
    all_importances = {feature: 0 for feature in col}
    for key, value in importances.items():
        all_importances[key] = value
    importances = np.array(list(all_importances.values()))
    importances = importances / np.sum(importances)  # 归一化
    xgb_importances.append(importances)

# 计算均值
lightgbm_mean_importance = np.mean(lightgbm_importances, axis=0)
rf_mean_importance = np.mean(rf_importances, axis=0)
xgb_mean_importance = np.mean(xgb_importances, axis=0)

# 保存结果
feature_importance = pd.DataFrame({
    'feature_name': col,
    'LightGBM': lightgbm_mean_importance,
    'RandomForest': rf_mean_importance,
    'XGBoost': xgb_mean_importance,
    'mean': (lightgbm_mean_importance + rf_mean_importance + xgb_mean_importance) / 3
})

feature_importance.to_csv('38pfeature_kmeans-3-mean_feature_importance.csv', index=False)
print("Mean feature importance saved to 38pfeature_kmeans-3-mean_feature_importance.csv")