#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: best_parms.py
@time: 2025/3/21 10:19
"""
import numpy as np
from lightgbm import plot_importance
import seaborn as sns
import lightgbm as lgb
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import pandas as pd
from sklearn import metrics
from lightgbm.sklearn import LGBMClassifier
from sklearn.metrics import accuracy_score
import joblib
from sklearn.ensemble import RandomForestClassifier
from xgboost.sklearn import XGBClassifier
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.model_selection import RandomizedSearchCV
# # 加载数据,
# ----数据加载------
df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3-1.csv',encoding='gbk')
#df = pd.DataFrame(data)
#df = df.dropna(axis=0, how='any')
#31指标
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
#取得特征
X = df[col].values
#取得标签
Y = df.iloc[:,-1].values
#标准化（三平台模型已经标准化）

#划分训练集
x_train,x_test,y_train,y_test = train_test_split(X, Y, test_size=0.2,random_state=42)

# 创建模型，训练模型
#31指标
x = [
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
# 完整优化方案（包含参数调优和模型比较）
# 定义参数搜索空间
def model_tuning(X, Y):
    # LightGBM参数网格
    lgb_params = {
        'learning_rate': [0.01,0.05, 0.1, 0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1],
        'n_estimators': [30,40,50, 100, 200],
        'num_leaves': [31, 63, 127],
        'max_depth': [3, 5, 7]
    }

    # 随机森林参数网格
    rf_params = {
        'n_estimators': [30,40,50,100, 200],
        'max_depth': [1, 3,5,7, 10]
    }

    # XGBoost参数网格
    xgb_params = {
        'learning_rate': [0.01,0.05, 0.1, 0.2,0.3,0.4,0.5],
        'n_estimators': [30,40,50, 100, 200],
        'max_depth': [1,3, 5, 7]
    }

    # 初始化模型
    models = {
        'LightGBM': (lgb.LGBMClassifier(n_jobs=-1, random_state=0), lgb_params),
        'RandomForest': (RandomForestClassifier(random_state=0, n_jobs=-1), rf_params),
        'XGBoost': (xgb.XGBClassifier(n_jobs=-1, random_state=0), xgb_params)
    }

    best_params = {}
    best_scores = {}

    # 遍历模型进行参数搜索
    for name, (model, params) in models.items():
        gsearch = GridSearchCV(
            estimator=model,
            param_grid=params,
            scoring='accuracy',
            cv=5,
            n_jobs=-1,
            verbose=1
        )
        gsearch.fit(X, Y)

        best_params[name] = gsearch.best_params_
        best_scores[name] = gsearch.best_score_

        print(f"{name}最佳参数：{gsearch.best_params_}")
        print(f"{name}最佳得分：{gsearch.best_score_:.4f}\n")

    return best_params, best_scores


# 执行参数调优
best_params, best_scores = model_tuning(X, Y)

# 使用最优参数进行交叉验证比较
plt.figure(figsize=(10, 6))

# 定义最优模型
# 增加早停机制（以LightGBM为例）
lgb_best = lgb.LGBMClassifier(**best_params['LightGBM'])
# lgb_best.fit(
#     X_train, y_train,
#     eval_set=[(X_valid, y_valid)],
#     early_stopping_rounds=20,
#     verbose=False
# )
rf_best = RandomForestClassifier(**best_params['RandomForest'])
xgb_best = xgb.XGBClassifier(**best_params['XGBoost'])

# 交叉验证并绘制结果
for model, name, color in zip(
        [lgb_best, rf_best, xgb_best],
        ['LightGBM', 'RandomForest', 'XGBoost'],
        ['dodgerblue', 'orangered', 'green']
):
    scores = cross_val_score(model, X, Y, cv=10)
    plt.plot(range(1, 11), scores,
             label=f"{name} (avg={np.mean(scores):.3f})",
             color=color, linestyle='-',
             linewidth=2, alpha=0.6, marker='o', markersize=8)

plt.title("Optimized Models Comparison (10-Fold CV)")
plt.ylabel("Accuracy Score")
plt.xlabel("Fold Number")
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig("optimized_models_comparison.jpeg", dpi=300)
plt.show()

# 输出最优参数
print("\n最佳参数组合：")
for name, params in best_params.items():
    print(f"{name}:")
    for k, v in params.items():
        print(f"  {k}: {v}")
    print()
