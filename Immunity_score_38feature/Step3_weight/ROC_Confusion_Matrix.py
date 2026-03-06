#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: ROC_Confusion_Matrix.py
@time: 2025/2/8 22:36
"""

import numpy as np
import seaborn as sns
import lightgbm as lgb
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import pandas as pd
from sklearn import metrics
from lightgbm.sklearn import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_curve, auc, confusion_matrix
from sklearn.preprocessing import label_binarize
from sklearn.multiclass import OneVsRestClassifier

# 加载数据
df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3-1.csv', encoding='gbk')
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

# 二值化标签
Y_binarized = label_binarize(Y, classes=np.unique(Y))
n_classes = Y_binarized.shape[1]

# 划分训练集和测试集
x_train, x_test, y_train, y_test = train_test_split(X, Y_binarized, test_size=0.2)

# 创建模型
clf_lgb = OneVsRestClassifier(LGBMClassifier())
clf_rf = OneVsRestClassifier(RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1))
clf_xgb = OneVsRestClassifier(XGBClassifier(n_estimators=100))

# 训练模型
clf_lgb.fit(x_train, y_train)
clf_rf.fit(x_train, y_train)
clf_xgb.fit(x_train, y_train)

# 预测概率
y_score_lgb = clf_lgb.predict_proba(x_test)
y_score_rf = clf_rf.predict_proba(x_test)
y_score_xgb = clf_xgb.predict_proba(x_test)

# 计算ROC曲线和AUC
fpr = dict()
tpr = dict()
roc_auc = dict()

# 初始化字典
for i in range(n_classes):
    fpr[i] = dict()
    tpr[i] = dict()
    roc_auc[i] = dict()

# 计算每个模型的ROC曲线和AUC
for i in range(n_classes):
    fpr[i]['LightGBM'], tpr[i]['LightGBM'], _ = roc_curve(y_test[:, i], y_score_lgb[:, i])
    roc_auc[i]['LightGBM'] = auc(fpr[i]['LightGBM'], tpr[i]['LightGBM'])

    fpr[i]['Randforest'], tpr[i]['Randforest'], _ = roc_curve(y_test[:, i], y_score_rf[:, i])
    roc_auc[i]['Randforest'] = auc(fpr[i]['Randforest'], tpr[i]['Randforest'])

    fpr[i]['XGBoost'], tpr[i]['XGBoost'], _ = roc_curve(y_test[:, i], y_score_xgb[:, i])
    roc_auc[i]['XGBoost'] = auc(fpr[i]['XGBoost'], tpr[i]['XGBoost'])

# 绘制ROC-AUC曲线
# 绘制ROC-AUC曲线
def plot_roc_curves(fpr, tpr, roc_auc, model_name, colors):
    plt.figure(figsize=(8, 6))
    for i in range(n_classes):
        plt.plot(fpr[i][model_name], tpr[i][model_name], color=colors[i], lw=2,
                 label='group {0} (area = {1:0.2f})'.format(i, roc_auc[i][model_name]))
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=14)
    plt.ylabel('True Positive Rate', fontsize=14)
    plt.title(f'ROC-AUC for {model_name}', fontsize=16)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.legend(loc="lower right", fontsize=12)
    plt.show()

# 绘制每个模型的ROC曲线
plot_roc_curves(fpr, tpr, roc_auc, 'LightGBM', colors=['#FFA500', '#FF69B4', '#000080'])
plot_roc_curves(fpr, tpr, roc_auc, 'Randforest', colors=['#FFA500', '#FF69B4', '#000080'])
plot_roc_curves(fpr, tpr, roc_auc, 'XGBoost', colors=['#FFA500', '#FF69B4', '#000080'])

# 绘制混淆矩阵
# 绘制混淆矩阵
def plot_confusion_matrix(y_test, y_pred, title):
    cm = confusion_matrix(np.argmax(y_test, axis=1), np.argmax(y_pred, axis=1))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', annot_kws={"size": 14})
    plt.xlabel('Predicted', fontsize=14)
    plt.ylabel('True', fontsize=14)
    plt.title(title, fontsize=16)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.show()

# 预测结果
y_pred_lgb = clf_lgb.predict(x_test)
y_pred_rf = clf_rf.predict(x_test)
y_pred_xgb = clf_xgb.predict(x_test)

# 绘制混淆矩阵
plot_confusion_matrix(y_test, y_pred_lgb, 'Confusion Matrix for LightGBM')
plot_confusion_matrix(y_test, y_pred_rf, 'Confusion Matrix for RandomForest')
plot_confusion_matrix(y_test, y_pred_xgb, 'Confusion Matrix for XGBoost')

from sklearn.metrics import precision_score, recall_score, f1_score


def evaluate_model(y_true, y_pred, model_name):
    # 将二值化标签转换为类别标签
    y_true_labels = np.argmax(y_true, axis=1)
    y_pred_labels = np.argmax(y_pred, axis=1)

    # 计算指标
    precision = precision_score(y_true_labels, y_pred_labels, average='macro')
    recall = recall_score(y_true_labels, y_pred_labels, average='macro')
    f1 = f1_score(y_true_labels, y_pred_labels, average='macro')
    accuracy = accuracy_score(y_true_labels, y_pred_labels)

    # 打印结果
    print(f"Model: {model_name}")
    print(f"  Precision (Macro): {precision:.4f}")
    print(f"  Recall (Macro): {recall:.4f}")
    print(f"  F1-score (Macro): {f1:.4f}")
    print(f"  Accuracy: {accuracy:.4f}\n")


# 对每个模型调用评估函数
evaluate_model(y_test, y_pred_lgb, "LightGBM")
evaluate_model(y_test, y_pred_rf, "RandomForest")
evaluate_model(y_test, y_pred_xgb, "XGBoost")