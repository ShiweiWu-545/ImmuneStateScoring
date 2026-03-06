#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: 随机森林——LightGBM.py
@time: 2022/10/31 10:27
"""
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_dir)
# #**************************************1.LightGBM***************************************************************
# # 导入必要的库
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn import metrics
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from itertools import cycle
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
import numpy as np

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

# 划分训练集和测试集
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0)

# 创建并训练LightGBM模型
gbm = lgb.LGBMClassifier(num_leaves=31, learning_rate=0.9, n_estimators=40, max_bin=256, max_depth=5)
gbm.fit(x_train, y_train, feature_name=col)

# 保存模型
joblib.dump(gbm, 'LightGBM_model.pkl')

# 测试集预测
y_pred = gbm.predict(x_test, num_iteration=gbm.best_iteration_)

# 模型评估
print('The accuracy of the classify on training set is:', metrics.accuracy_score(y_train, gbm.predict(x_train)))
print('The accuracy of the classify on test set is:', metrics.accuracy_score(y_test, y_pred))

# 混淆矩阵
result = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(result)

# 绘制混淆矩阵
ConfusionMatrixDisplay.from_estimator(gbm, x_test, y_test, cmap=plt.cm.Blues)
plt.savefig("Confusion_matrix_LightGBM.jpeg", bbox_inches='tight', dpi=300)
plt.savefig("Confusion_matrix_LightGBM.pdf", bbox_inches='tight', dpi=300)
plt.show()

ConfusionMatrixDisplay.from_estimator(gbm, x_test, y_test, cmap=plt.cm.Blues, normalize='true')
plt.savefig("Confusion_matrix_decimal_LightGBM.jpeg", bbox_inches='tight', dpi=300)
plt.savefig("Confusion_matrix_decimal_LightGBM.pdf", bbox_inches='tight', dpi=300)
plt.show()

# 分类报告
result1 = classification_report(y_test, y_pred)
print("Classification Report:")
print(result1)

# 保存分类报告
df_report = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).transpose()
df_report.to_csv("classification_report_LightGBM.csv", index_label="group")
print(f"分类报告已保存到 classification_report_LightGBM.csv")

# ROC曲线
y = label_binarize(Y, classes=["group0", "group1", "group2"])
n_classes = y.shape[1]

y_score = gbm.predict_proba(x_test)
y_test_bin = label_binarize(y_test, classes=["group0", "group1", "group2"])

# 计算每一类的ROC
fpr = dict()
tpr = dict()
roc_auc = dict()
for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# 计算micro-average ROC曲线和ROC面积
fpr["micro"], tpr["micro"], _ = roc_curve(y_test_bin.ravel(), y_score.ravel())
roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

# 计算macro-average ROC曲线和ROC面积
all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
mean_tpr = np.zeros_like(all_fpr)
for i in range(n_classes):
    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
mean_tpr /= n_classes
fpr["macro"] = all_fpr
tpr["macro"] = mean_tpr
roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

# 绘制ROC曲线
plt.figure()
plt.plot(fpr["micro"], tpr["micro"], label='micro-average ROC curve (area = {0:0.2f})'.format(roc_auc["micro"]),
         color='deeppink', linestyle=':', linewidth=4)
plt.plot(fpr["macro"], tpr["macro"], label='macro-average ROC curve (area = {0:0.2f})'.format(roc_auc["macro"]),
         color='navy', linestyle=':', linewidth=4)

colors = cycle(['aqua', 'darkorange', 'cornflowerblue'])
for i, color in zip(range(n_classes), colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
             label='ROC curve of group {0} (area = {1:0.2f})'.format(i, roc_auc[i]))

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc="lower right")
plt.savefig("ROC_curve_LightGBM.jpeg", bbox_inches='tight', dpi=300)
plt.savefig("ROC_curve_LightGBM.pdf", bbox_inches='tight', dpi=300)
plt.show()

# 特征重要性
plt.figure()
lgb.plot_importance(gbm, max_num_features=15, color="dodgerblue", height=0.8)
plt.savefig("feature_importance_ranking_LightGBM.jpeg", bbox_inches='tight', dpi=300)
plt.savefig("feature_importance_ranking_LightGBM.pdf", bbox_inches='tight', dpi=300)
plt.show()

# 保存特征重要性
booster = gbm.booster_
importance = booster.feature_importance(importance_type='split')
total_sum = np.sum(importance)
importance = importance / total_sum
feature_name = booster.feature_name()

feature_importance = pd.DataFrame({
    'feature_name': feature_name,
    'importance': importance
})
feature_importance.to_csv('38pfeature_kmeans-3-feature_importance_LightGBM.csv', index=False)


# # # #******************************2.随机森林预测——上面的聚类标签******************************
# 导入必要的库
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from itertools import cycle
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
import numpy as np
from sklearn.preprocessing import LabelEncoder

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

# 划分训练集和测试集
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0)

# 创建并训练随机森林模型
forest = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1, max_depth=10)
forest.fit(x_train, y_train)

# 保存模型
joblib.dump(forest, 'RF_model.pkl')

# 模型评估
print('The accuracy of the classifier on training set is:', metrics.accuracy_score(y_train, forest.predict(x_train)))
print('The accuracy of the classifier on test set is:', metrics.accuracy_score(y_test, forest.predict(x_test)))

# 混淆矩阵
result = confusion_matrix(y_test, forest.predict(x_test))
print("Confusion Matrix:")
print(result)

# 绘制混淆矩阵
ConfusionMatrixDisplay.from_estimator(forest, x_test, y_test, cmap=plt.cm.Blues)
plt.savefig("Confusion_Matrix_RF.jpeg", bbox_inches='tight', dpi=300)
plt.savefig("Confusion_Matrix_RF.jpeg", bbox_inches='tight', dpi=300)
plt.show()

ConfusionMatrixDisplay.from_estimator(forest, x_test, y_test, cmap=plt.cm.Blues, normalize='true')
plt.savefig("Confusion_Matrix_decimal_RF.jpeg", bbox_inches='tight', dpi=300)
plt.savefig("Confusion_Matrix_decimal_RF.pdf", bbox_inches='tight', dpi=300)
plt.show()

# 分类报告
result1 = classification_report(y_test, forest.predict(x_test))
print("Classification Report:")
print(result1)

# 保存分类报告
df_report = pd.DataFrame(classification_report(y_test, forest.predict(x_test), output_dict=True)).transpose()
df_report.to_csv("classification_report_RF.csv", index_label="group")
print(f"分类报告已保存到 classification_report_RF.csv")

# 特征重要性
importances = forest.feature_importances_
importance = pd.DataFrame({'feature_name': col, 'importance': importances})
importance.to_csv("38pfeature_kmeans-3-feature_importance_RF.csv", index=False)

# 打印特征重要性排序
indices = np.argsort(importances)[::-1]
for f in range(x_train.shape[1]):
    print("%2d) %-*s %f" % (f + 1, 30, col[indices[f]], importances[indices[f]]))

# ROC曲线
y = label_binarize(Y, classes=["group0", "group1", "group2"])
n_classes = y.shape[1]

y_score = forest.predict_proba(x_test)
y_test_bin = label_binarize(y_test, classes=["group0", "group1", "group2"])

# 计算每一类的ROC
fpr = dict()
tpr = dict()
roc_auc = dict()
for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# 计算micro-average ROC曲线和ROC面积
fpr["micro"], tpr["micro"], _ = roc_curve(y_test_bin.ravel(), y_score.ravel())
roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

# 计算macro-average ROC曲线和ROC面积
all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
mean_tpr = np.zeros_like(all_fpr)
for i in range(n_classes):
    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
mean_tpr /= n_classes
fpr["macro"] = all_fpr
tpr["macro"] = mean_tpr
roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

# 绘制ROC曲线
plt.figure()
plt.plot(fpr["micro"], tpr["micro"], label='micro-average ROC curve (area = {0:0.2f})'.format(roc_auc["micro"]),
         color='deeppink', linestyle=':', linewidth=4)
plt.plot(fpr["macro"], tpr["macro"], label='macro-average ROC curve (area = {0:0.2f})'.format(roc_auc["macro"]),
         color='navy', linestyle=':', linewidth=4)

colors = cycle(['aqua', 'darkorange', 'cornflowerblue'])
for i, color in zip(range(n_classes), colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
             label='ROC curve of group {0} (area = {1:0.2f})'.format(i, roc_auc[i]))

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc="lower right")
plt.savefig("ROC_curve_RF.jpeg", bbox_inches='tight', dpi=300)
plt.savefig("ROC_curve_RF.pdf", bbox_inches='tight', dpi=300)
plt.show()

# 特征重要性排序可视化
indices = np.argsort(importances)[::-1]
top_n = 20
top_indices = indices[:top_n]
top_importances = importances[top_indices]
top_features = [col[i] for i in top_indices]

plt.figure()
plt.bar(range(top_n), top_importances, color='orangered', align='center')
plt.xticks(range(top_n), top_features, fontsize=12, rotation=45, ha='right')
plt.ylabel("Importance Level", fontsize=15)
plt.tight_layout()
plt.savefig("feature_importance_ranking_RF.jpeg", bbox_inches='tight', dpi=300)
plt.savefig("feature_importance_ranking_RF.pdf", bbox_inches='tight', dpi=300)
plt.show()
#
# # ##**************************3.XGboost取权重***********************************
# # 导入必要的库
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn import metrics
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from itertools import cycle
from sklearn.preprocessing import label_binarize
from scipy import interp
from sklearn.metrics import roc_curve, auc
import seaborn as sns

# 加载数据
df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3-1.csv', encoding='gbk')
df = df.dropna(axis=0, how='any')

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
label_encoder = LabelEncoder()
Y_encoded = label_encoder.fit_transform(Y)
#
# # 划分训练集和测试集
x_train, x_test, y_train, y_test = train_test_split(X, Y_encoded, test_size=0.2, random_state=0)

# 创建并训练XGBoost模型
xgb_model = xgb.XGBClassifier(learning_rate=0.05, n_estimators=100, max_depth=3, objective="multi:softprob", num_class=3)
xgb_model.fit(x_train, y_train)

# 保存模型
joblib.dump(xgb_model, 'XGBoost_model.pkl')

# 测试集预测
y_pred = xgb_model.predict(x_test)

# 模型评估
print('The accuracy of the classifier on training set is:', metrics.accuracy_score(y_train, xgb_model.predict(x_train)))
print('The accuracy of the classifier on test set is:', metrics.accuracy_score(y_test, y_pred))

# 混淆矩阵
result = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(result)

# 绘制混淆矩阵
ConfusionMatrixDisplay.from_estimator(xgb_model, x_test, y_test, cmap=plt.cm.Blues)
plt.savefig("confusion_matrix_XGboost.jpeg", bbox_inches='tight', dpi=300)
plt.savefig("confusion_matrix_XGboost.pdf", bbox_inches='tight', dpi=300)
plt.show()

ConfusionMatrixDisplay.from_estimator(xgb_model, x_test, y_test, cmap=plt.cm.Blues, normalize='true')
plt.savefig("confusion_matrix_decimal_XGboost.jpeg", bbox_inches='tight', dpi=300)
plt.savefig("confusion_matrix_decimal_XGboost.pdf", bbox_inches='tight', dpi=300)
plt.show()

# 分类报告
result1 = classification_report(y_test, y_pred)
print("Classification Report:")
print(result1)

# 保存分类报告
df_report = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).transpose()
csv_file_path = "classification_report_XGboost.csv"
df_report.to_csv(csv_file_path, index_label="group")
print(f"分类报告已保存到 {csv_file_path}")

# ROC曲线
y = label_binarize(Y_encoded, classes=[0, 1, 2])
n_classes = y.shape[1]

y_score = xgb_model.predict_proba(x_test)
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])

# 计算每一类的ROC
fpr = dict()
tpr = dict()
roc_auc = dict()
for i in range(n_classes):
    fpr[i], tpr[i], _ = metrics.roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc[i] = metrics.auc(fpr[i], tpr[i])

# 计算micro-average ROC曲线和ROC面积
fpr["micro"], tpr["micro"], _ = metrics.roc_curve(y_test_bin.ravel(), y_score.ravel())
roc_auc["micro"] = metrics.auc(fpr["micro"], tpr["micro"])

# 计算macro-average ROC曲线和ROC面积
all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
mean_tpr = np.zeros_like(all_fpr)
for i in range(n_classes):
    mean_tpr += interp(all_fpr, fpr[i], tpr[i])
mean_tpr /= n_classes
fpr["macro"] = all_fpr
tpr["macro"] = mean_tpr
roc_auc["macro"] = metrics.auc(fpr["macro"], tpr["macro"])

# 绘制ROC曲线
plt.figure()
plt.plot(fpr["micro"], tpr["micro"], label='micro-average ROC curve (area = {0:0.2f})'.format(roc_auc["micro"]),
         color='deeppink', linestyle=':', linewidth=4)
plt.plot(fpr["macro"], tpr["macro"], label='macro-average ROC curve (area = {0:0.2f})'.format(roc_auc["macro"]),
         color='navy', linestyle=':', linewidth=4)

colors = cycle(['aqua', 'darkorange', 'cornflowerblue'])
for i, color in zip(range(n_classes), colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
             label='ROC curve of group {0} (area = {1:0.2f})'.format(i, roc_auc[i]))

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc="lower right")
plt.savefig("ROC_curve_XGboost.jpeg", bbox_inches='tight', dpi=300)
plt.savefig("ROC_curve_XGboost.pdf", bbox_inches='tight', dpi=300)
plt.show()

# 特征重要性
importances = xgb_model.get_booster().get_score(importance_type='weight')
feature_names = {f'f{i}': col[i] for i in range(len(col))}
importances = {feature_names[k]: v for k, v in importances.items()}

feature_importance_df = pd.DataFrame(list(importances.items()), columns=['Feature', 'Importance'])
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)

# 绘制特征重要性
plt.figure(figsize=(10, 8))
sns.barplot(x='Importance', y='Feature', data=feature_importance_df, color="m")
plt.xlabel('Feature Importance', fontsize=14)
plt.ylabel('Features', fontsize=14)
plt.title('Feature Importance Ranking (XGBoost)', fontsize=16)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.savefig("feature_importance_ranking_XGboost.jpeg", bbox_inches='tight', dpi=300)
plt.savefig("feature_importance_ranking_XGboost.pdf", bbox_inches='tight', dpi=300)
plt.show()

# 保存特征重要性
importance_dict = xgb_model.get_booster().get_score(importance_type='weight')
all_importances = {feature: 0 for feature in col}
for key, value in importance_dict.items():
    feature_idx = int(key[1:])
    feature_name = col[feature_idx]
    all_importances[feature_name] = value

feature_importance = pd.DataFrame({
    'feature_name': list(all_importances.keys()),
    'importance': list(all_importances.values())
})

total_importance = feature_importance['importance'].sum()
if total_importance > 0:
    feature_importance['importance'] = feature_importance['importance'] / total_importance

feature_importance.sort_values(by='importance', ascending=False, inplace=True)
feature_importance.to_csv('38pfeature_kmeans-3-feature_importance_XGboost.csv', index=False)

print("Total features saved:", len(feature_importance))


# ##*************************交叉验证（三种模型选择哪一个比较好稳定）**************************************
##################交叉验证1.lightgbm*******************
# 交叉验证：是数据集划分为n分，依次取每一份做测试集，每n-1份做训练集，多次训练模型以观测模型稳定性的方法
# 导入必要的库
import matplotlib.pyplot as plt
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder

# 假设 X 和 Y 已经被定义并加载了数据

# 交叉验证 - LightGBM
gbm = lgb.LGBMClassifier(num_leaves=31, learning_rate=0.9, n_estimators=40, max_bin=256, max_depth=5)
gbm_scores = cross_val_score(gbm, X, Y, cv=10)

# 交叉验证 - 随机森林
forest = RandomForestClassifier(n_estimators=100, n_jobs=-1, max_depth=10)
rf_scores = cross_val_score(forest, X, Y, cv=10)

# 交叉验证 - XGBoost
xgb_model = xgb.XGBClassifier(learning_rate=0.05, n_estimators=100, max_depth=3, objective="multi:softprob", num_class=3)
label_encoder_cv = LabelEncoder()
y_encoded_cv = label_encoder_cv.fit_transform(Y)
xgb_scores = cross_val_score(xgb_model, X, y_encoded_cv, cv=10)

# 绘制交叉验证结果
plt.figure()
plt.plot(range(1, 11), gbm_scores, label=f"LightGBM (avg={np.mean(gbm_scores):.3f})", color="dodgerblue", linestyle='-', linewidth=2, alpha=0.6, marker='o', markersize=10)
plt.plot(range(1, 11), rf_scores, label=f"RandomForest (avg={np.mean(rf_scores):.3f})", color="orangered", linestyle='-', linewidth=2, alpha=0.6, marker='o', markersize=10)
plt.plot(range(1, 11), xgb_scores, label=f"XGBoost (avg={np.mean(xgb_scores):.3f})", color="green", linestyle='-', linewidth=2, alpha=0.6, marker='o', markersize=10)
plt.ylabel("Cross Validation Score")
plt.xlabel("Fold")
plt.legend()
plt.savefig("38pfeature_kmeans-3-10_fold_cross_verification.jpeg", bbox_inches='tight', dpi=300)
plt.savefig("38pfeature_kmeans-3-10_fold_cross_verification.pdf", bbox_inches='tight', dpi=300)
plt.show()

# 计算三种模型特征重要性的均值
# 读取三个特征重要性文件
df1 = pd.read_csv('38pfeature_kmeans-3-feature_importance_LightGBM.csv')  # LightGBM
df2 = pd.read_csv('38pfeature_kmeans-3-feature_importance_RF.csv')  # 随机森林
df3 = pd.read_csv('38pfeature_kmeans-3-feature_importance_XGboost.csv')  # XGBoost

# 确保三个表格的特征名称列一致
feature_col = 'feature_name'
df1.set_index(feature_col, inplace=True)
df2.set_index(feature_col, inplace=True)
df3.set_index(feature_col, inplace=True)

# 找到共同的特征
common_features = df1.index.intersection(df2.index).intersection(df3.index)

# 仅保留共同特征
df1 = df1.loc[common_features]
df2 = df2.loc[common_features]
df3 = df3.loc[common_features]

# 重置索引
df1.reset_index(inplace=True)
df2.reset_index(inplace=True)
df3.reset_index(inplace=True)

# 拼接三个 DataFrame
merged_df = pd.concat([df1, df2.iloc[:, 1], df3.iloc[:, 1]], axis=1)
merged_df.columns = ['feature_name', 'LightGBM', 'RandomForest', 'XGBoost']

# 计算均值
merged_df['mean'] = merged_df[['LightGBM', 'RandomForest', 'XGBoost']].mean(axis=1)

# 保存结果
merged_df.to_csv('38pfeature_kmeans-3-mean_feature_importance.csv', index=False)
print("Mean feature importance saved to 38pfeature_kmeans-3-mean_feature_importance.csv")
