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
# # # #********************************LightGBM算法***********************************
# # # #基础用法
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
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

# # 加载数据,
# ----数据加载------
df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3-1.csv',encoding='gbk')
#df = pd.DataFrame(data)
#df = df.dropna(axis=0, how='any')
#31指标
col = [
  "Neutrophils%", "Lymphocytes%", "Monocytes%", "Eosinophils%", "Basophils%",
  "NLR", "MLR", "ELR", "BLR",
  "T_cells%", "B_cells%", "NK_cells%",
  "CD4+TEMRA%", "CD4+Tn%", "CD4+Tcm%",  "CD4+Tem%", "Tregs%",
  "CD4+Tm%", "CD4+T%",
  "immature_NK_cells%", "Mature_NK_cells%", "B_native%", "B_memory%",
  "CD8+T%", "CD8+TEMRA%", "CD8+Tn%", "CD8+Tcm%", "CD8+Tem%", "CD8+Tm%",
  "CD4/CD8"
]
#取得特征
X = df[col].values
#取得标签
Y = df.iloc[:,-1].values
#标准化（三平台模型已经标准化）

#划分训练集
x_train,x_test,y_train,y_test = train_test_split(X, Y, test_size=0.2)

# 创建模型，训练模型
#31指标
x = [
  "Neutrophils%", "Lymphocytes%", "Monocytes%", "Eosinophils%", "Basophils%",
  "NLR", "MLR", "ELR", "BLR",
  "T_cells%", "B_cells%", "NK_cells%",
  "CD4+TEMRA%", "CD4+Tn%", "CD4+Tcm%", "CD4+Tem%", "Tregs%",
  "CD4+Tm%", "CD4+T%",
  "immature_NK_cells%", "Mature_NK_cells%", "B_native%", "B_memory%",
  "CD8+T%", "CD8+TEMRA%", "CD8+Tn%", "CD8+Tcm%", "CD8+Tem%", "CD8+Tm%",
  "CD4/CD8"
]
clf = LGBMClassifier()
# 在训练集上训练LightGBM模型
clf.fit(x_train, y_train)
## 在训练集和测试集上分布利用训练好的模型进行预测
train_predict = clf.predict(x_train)
test_predict = clf.predict(x_test)

gbm = lgb.LGBMClassifier(num_leaves=31, learning_rate=0.1, n_estimators=40,max_bin=256,max_depth=-1)#默认)
gbm.fit(x_train, y_train,feature_name=x)

# 测试集预测
y_pred = gbm.predict(x_test, num_iteration=gbm.best_iteration_)
# 模型评估
print('The accuracy of the classify is:',metrics.accuracy_score(y_train,train_predict))
#Z准确率
print('The accuracy of the classify is:',metrics.accuracy_score(y_test,test_predict))
#**********precision*********recall**********f1-score *********support

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
result = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(result)
from sklearn import metrics
#label_name = {0:"class1",1:"class2",2:"class3"}
ConfusionMatrixDisplay.from_estimator(gbm, x_test, y_test, cmap=plt.cm.Blues)
plt.savefig("Confusion_matrix_LightGBM.jpeg", bbox_inches = 'tight', dpi=300)
plt.show()
#, cmap=plt.cm.Reds红色, cmap=plt.cm.Blues蓝色，, cmap=plt.cm.gray灰色
ConfusionMatrixDisplay.from_estimator(gbm, x_test, y_test, cmap=plt.cm.Blues,
                                 normalize='true')
plt.savefig("Confusion_matrix_decimal_LightGBM.jpeg", bbox_inches = 'tight', dpi=300)
plt.show()

result1 = classification_report(y_test, y_pred)
print("Classification Report:",)
print (result1)
result2 = accuracy_score(y_test,y_pred)
print("lightgbm_Accuracy:",result2)


###*******************引入必要的库ROC曲线
import numpy as np
import matplotlib.pyplot as plt
from itertools import cycle
from sklearn import svm, datasets
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.multiclass import OneVsRestClassifier
import numpy as np

# 加载数据
X = df[col].values
print(X)
y = Y
print(y)
# 将标签二值化
y = label_binarize(y, classes=["group0", "group1", "group2"])
#print(y)
# 设置种类
n_classes = y.shape[1]
#print(n_classes)
# 训练模型并预测
random_state = np.random.RandomState(0)
n_samples, n_features = X.shape
# shuffle and split training and test sets
y_score = gbm.predict_proba(x_test)
#print(y_score)
# 计算每一类的ROC
fpr = dict()
tpr = dict()
roc_auc = dict()
y_test = label_binarize(y_test, classes=["group0", "group1", "group2"])
for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test[:, i], y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Compute micro-average ROC curve and ROC area（方法二）
fpr["micro"], tpr["micro"], _ = roc_curve(y_test.ravel(), y_score.ravel())
roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

# Compute macro-average ROC curve and ROC area（方法一）
# First aggregate all false positive rates
all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
# Then interpolate all ROC curves at this points
mean_tpr = np.zeros_like(all_fpr)
for i in range(n_classes):
    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
# Finally average it and compute AUC
mean_tpr /= n_classes
fpr["macro"] = all_fpr
tpr["macro"] = mean_tpr
roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

# Plot all ROC curves
lw=2
plt.figure()
plt.plot(fpr["micro"], tpr["micro"],
         label='micro-average ROC curve (area = {0:0.2f})'
               ''.format(roc_auc["micro"]),
         color='deeppink', linestyle=':', linewidth=4)

plt.plot(fpr["macro"], tpr["macro"],
         label='macro-average ROC curve (area = {0:0.2f})'
               ''.format(roc_auc["macro"]),
         color='navy', linestyle=':', linewidth=4)

colors = cycle(['aqua', 'darkorange', 'cornflowerblue'])
for i, color in zip(range(n_classes), colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=lw,
             label='ROC curve of group {0} (area = {1:0.2f})'
             ''.format(i, roc_auc[i]))

plt.plot([0, 1], [0, 1], 'k--', lw=lw)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
#plt.title('Some extension of Receiver operating characteristic to multi-class')
plt.legend(loc="lower right")
plt.savefig("ROC_curve_LightGBM.jpeg", bbox_inches = 'tight', dpi=300)
plt.show()
# micro：多分类　　
# weighted：不均衡数量的类来说，计算二分类metrics的平均
# macro：计算二分类metrics的均值，为每个类给出相同权重的分值。

# 显示重要特征
# plot_importance(gbm)
# plt.show()
#***************1.第一种画法-特征重要性排序***********************************
#plt.figure(figsize=(10,10))
plt.figure()
lgb.plot_importance(gbm, max_num_features=15,color="dodgerblue", height=0.8)
#plt.title("Featurer importances order ")
plt.savefig("feature_importance_ranking_LightGBM.jpeg", bbox_inches = 'tight', dpi=300)
plt.show()

#***********************保存feature importance********************
booster = gbm.booster_
importance = booster.feature_importance(importance_type='split')
total_sum = np.sum(importance)  # 计算拆分次数的总和
importance = importance/total_sum  # 归一化拆分次数
feature_name = booster.feature_name()

feature_importance = pd.DataFrame({
  'feature_name':feature_name,'importance':importance} )
feature_importance.to_csv('38pfeature_kmeans-3-feature_importance_LightGBM.csv',index=False)


#******************************2.随机森林预测——上面的聚类标签******************************
# # #**************************随机森林打分给出标签预测一下*************
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
# 导入随机森林的包
#from sklearn.ensemble import RandomForestRegressor
#判断是否有空值
def jud_array(x):
    print(np.isnan(x).any())
#traval_merge_rp_od20_dis4000CV_cro_road.txt
df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3-1.csv',encoding='gbk')
#df = pd.DataFrame(data)
#df = df.dropna(axis=0, how='any')
#31指标
col = [
  "Neutrophils%", "Lymphocytes%", "Monocytes%", "Eosinophils%", "Basophils%",
  "NLR", "MLR", "ELR", "BLR",
  "T_cells%", "B_cells%", "NK_cells%",
  "CD4+TEMRA%", "CD4+Tn%", "CD4+Tcm%", "CD4+Tem%", "Tregs%",
  "CD4+Tm%", "CD4+T%",
  "immature_NK_cells%", "Mature_NK_cells%", "B_native%", "B_memory%",
  "CD8+T%", "CD8+TEMRA%", "CD8+Tn%", "CD8+Tcm%", "CD8+Tem%", "CD8+Tm%",
  "CD4/CD8"
]
#取得特征
X = df[col].values
#print(X)
#取得标签
Y = df.iloc[:,-1].values

#标准化(三平台模型已经标准化)

#进行数据集划分
x_train,x_test,y_train,y_test = train_test_split(X, Y, test_size=0.2)

#利用随机森林进行训练
forest = RandomForestClassifier(
    n_estimators=100,
    random_state=0,
    n_jobs=-1)
forest.fit(x_train,y_train)

#预测结果可视化
score = forest.score(x_test, y_test)
result = forest.predict(x_test)

# 分数
y_pred = forest.predict(x_test)

# 下面对训练好的随机森林，完成重要性评估
# feature_importances_  可以调取关于特征重要程度
importances = forest.feature_importances_
print("重要性：", importances)
importance=pd.DataFrame({'feature_name': col, 'importance': importances})
#importance=pd.DataFrame(importances)
importance.to_csv("38pfeature_kmeans-3-feature_importance_RF.csv", index=False)
#31指标
x_columns = [
  "Neutrophils%", "Lymphocytes%", "Monocytes%", "Eosinophils%", "Basophils%",
  "NLR", "MLR", "ELR", "BLR",
  "T_cells%", "B_cells%", "NK_cells%",
  "CD4+TEMRA%", "CD4+Tn%", "CD4+Tcm%", "CD4+Tem%", "Tregs%",
  "CD4+Tm%", "CD4+T%",
  "immature_NK_cells%", "Mature_NK_cells%", "B_native%", "B_memory%",
  "CD8+T%", "CD8+TEMRA%", "CD8+Tn%", "CD8+Tcm%", "CD8+Tem%", "CD8+Tm%",
  "CD4/CD8"
]
# 返回数组从大到小的索引值
indices = np.argsort(importances)[::-1]
for f in range(x_train.shape[1]):
    # 对于最后需要逆序排序，我认为是做了类似决策树回溯的取值，从叶子收敛
    # 到根，根部重要程度高于叶子。
    print("%2d) %-*s %f" % (f + 1, 30, col[indices[f]], importances[indices[f]]))

# 筛选变量（选择重要性比较高的变量）
threshold = 0.15
x_selected = x_train[:, importances > threshold]

#******precision *************ecall***********f1-score*************support
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
result = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(result)
from sklearn import metrics
ConfusionMatrixDisplay.from_estimator(forest, x_test, y_test, cmap=plt.cm.Blues)
plt.savefig("Confusion_Matrix_RF.jpeg", bbox_inches = 'tight', dpi=300)
plt.show()
ConfusionMatrixDisplay.from_estimator(forest, x_test, y_test, cmap=plt.cm.Blues,
                                 normalize='true')
plt.savefig("Confusion_Matrix_decimal_RF.jpeg", bbox_inches = 'tight', dpi=300)
plt.show()
result1 = classification_report(y_test, y_pred)
print("Classification Report:",)
print (result1)
result2 = accuracy_score(y_test,y_pred)
print("RF Accuracy:",result2)

#*******************画图ROC******************
# ***************************引入必要的库ROC曲线*************************
import numpy as np
import matplotlib.pyplot as plt
from itertools import cycle
from sklearn import svm, datasets
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.multiclass import OneVsRestClassifier
import numpy as np

# 加载数据
X = df[col].values
print(X)
y = Y
print(y)
# 将标签二值化
y = label_binarize(y, classes=["group0", "group1", "group2"])
#print(y)
# 设置种类
n_classes = y.shape[1]
#print(n_classes)
# 训练模型并预测
random_state = np.random.RandomState(0)
n_samples, n_features = X.shape
# shuffle and split training and test sets
y_score = forest.predict_proba(x_test)
#print(y_score)
# 计算每一类的ROC
fpr = dict()
tpr = dict()
roc_auc = dict()
y_test = label_binarize(y_test, classes=["group0", "group1", "group2"])
for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test[:, i], y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Compute micro-average ROC curve and ROC area（方法二）
fpr["micro"], tpr["micro"], _ = roc_curve(y_test.ravel(), y_score.ravel())
roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

# Compute macro-average ROC curve and ROC area（方法一）
# First aggregate all false positive rates
all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
# Then interpolate all ROC curves at this points
mean_tpr = np.zeros_like(all_fpr)
for i in range(n_classes):
    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
# Finally average it and compute AUC
mean_tpr /= n_classes
fpr["macro"] = all_fpr
tpr["macro"] = mean_tpr
roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

# Plot all ROC curves
lw=2
plt.figure()
plt.plot(fpr["micro"], tpr["micro"],
         label='micro-average ROC curve (area = {0:0.2f})'
               ''.format(roc_auc["micro"]),
         color='deeppink', linestyle=':', linewidth=4)

plt.plot(fpr["macro"], tpr["macro"],
         label='macro-average ROC curve (area = {0:0.2f})'
               ''.format(roc_auc["macro"]),
         color='navy', linestyle=':', linewidth=4)

colors = cycle(['aqua', 'darkorange', 'cornflowerblue'])
for i, color in zip(range(n_classes), colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=lw,
             label='ROC curve of group {0} (area = {1:0.2f})'
             ''.format(i, roc_auc[i]))

plt.plot([0, 1], [0, 1], 'k--', lw=lw)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
#plt.title('Some extension of Receiver operating characteristic to multi-class')
plt.legend(loc="lower right")
plt.savefig("ROC_curve_RF.jpeg", bbox_inches = 'tight', dpi=300)
plt.show()
# micro：多分类　　
# weighted：不均衡数量的类来说，计算二分类metrics的平均
# macro：计算二分类metrics的均值，为每个类给出相同权重的分值。

#*********************************特征重要性排序**************************
# 获取特征重要性
importances = forest.feature_importances_
indices = np.argsort(importances)[::-1]  # 从大到小排序的索引

# 选择前15个最重要的特征
top_n = 20
top_indices = indices[:top_n]
top_importances = importances[top_indices]
top_features = [col[i] for i in top_indices]

# 绘制前15个特征的重要性
plt.figure()#figsize=(16, 6)
plt.bar(range(top_n), top_importances, color='orangered', align='center')
plt.xticks(range(top_n), top_features, fontsize=12, rotation=45, ha='right')
plt.ylabel("Importance Level", fontsize=15)
#plt.title("Top 15 Feature Importances (Random Forest)", fontsize=18)
plt.tight_layout()
plt.savefig("feature_importance_ranking_RF.jpeg", bbox_inches='tight', dpi=300)
plt.show()

##**************************3.XGboost取权重***********************************
import numpy as np
import seaborn as sns
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, train_test_split
import matplotlib.pyplot as plt
import pandas as pd
from sklearn import metrics
from xgboost.sklearn import XGBClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from itertools import cycle
from sklearn import svm, datasets
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.multiclass import OneVsRestClassifier
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Load data
df = pd.read_csv('CP10_CP8_CP26_CP22_CP24_train_dataset_log(x+1)_norm_classified_kmeans-3-1.csv',encoding='gbk')
df = df.dropna(axis=0, how='any')
#31指标
col = [
  "Neutrophils%", "Lymphocytes%", "Monocytes%", "Eosinophils%", "Basophils%",
  "NLR", "MLR", "ELR", "BLR",
  "T_cells%", "B_cells%", "NK_cells%",
  "CD4+TEMRA%", "CD4+Tn%", "CD4+Tcm%", "CD4+Tem%", "Tregs%",
  "CD4+Tm%", "CD4+T%",
  "immature_NK_cells%", "Mature_NK_cells%", "B_native%", "B_memory%",
  "CD8+T%", "CD8+TEMRA%", "CD8+Tn%", "CD8+Tcm%", "CD8+Tem%", "CD8+Tm%",
  "CD4/CD8"
]
X = df[col].values
Y = df.iloc[:, -1].values
label_encoder = LabelEncoder()
Y_encoded = label_encoder.fit_transform(Y)

# Split the dataset into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(X, Y_encoded, test_size=0.2)

# Create and train the model
clf = XGBClassifier(objective="multi:softprob", num_class=3)
clf.fit(x_train, y_train)

xgb_model = xgb.XGBClassifier(learning_rate=1, n_estimators=40, max_depth=3, objective="multi:softprob", num_class=3)
xgb_model.fit(x_train, y_train)

# Testing set prediction
y_pred = xgb_model.predict(x_test)

# Model evaluation
print('The accuracy of the classifier is:', metrics.accuracy_score(y_train, clf.predict(x_train)))
print('The accuracy of the classifier is:', metrics.accuracy_score(y_test, clf.predict(x_test)))

result = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(result)
##画图混淆矩阵
ConfusionMatrixDisplay.from_estimator(xgb_model, x_test, y_test, cmap=plt.cm.Blues)
plt.savefig( "confusion_matrix_XGboost.jpeg", bbox_inches='tight', dpi=300)
plt.show()

ConfusionMatrixDisplay.from_estimator(xgb_model, x_test, y_test, cmap=plt.cm.Blues, normalize='true')
plt.savefig("confusion_matrix_decimal_XGboost.jpeg", bbox_inches='tight', dpi=300)
plt.show()

result1 = classification_report(y_test, y_pred)
print("Classification Report:")
print(result1)

result2 = accuracy_score(y_test, y_pred)
print("XGboost_Accuracy:", result2)

# ROC curve
X = df[col].values
y = Y_encoded

# Binarize the labels
y = label_binarize(y, classes=[0, 1, 2])
n_classes = y.shape[1]

# Train the model and make predictions
y_score = xgb_model.predict_proba(x_test)

# Compute ROC for each class
fpr = dict()
tpr = dict()
roc_auc = dict()
y_test = label_binarize(y_test, classes=[0, 1, 2])
for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test[:, i], y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Compute micro-average ROC curve and ROC area
fpr["micro"], tpr["micro"], _ = roc_curve(y_test.ravel(), y_score.ravel())
roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

# Compute macro-average ROC curve and ROC area
all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
mean_tpr = np.zeros_like(all_fpr)
for i in range(n_classes):
    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
mean_tpr /= n_classes
fpr["macro"] = all_fpr
tpr["macro"] = mean_tpr
roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

# Plot ROC curves
lw = 2
plt.figure()
plt.plot(fpr["micro"], tpr["micro"],
         label='micro-average ROC curve (area = {0:0.2f})'
               ''.format(roc_auc["micro"]),
         color='deeppink', linestyle=':', linewidth=4)

plt.plot(fpr["macro"], tpr["macro"],
         label='macro-average ROC curve (area = {0:0.2f})'
               ''.format(roc_auc["macro"]),
         color='navy', linestyle=':', linewidth=4)

colors = cycle(['aqua', 'darkorange', 'cornflowerblue'])
for i, color in zip(range(n_classes), colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=lw,
             label='ROC curve of group {0} (area = {1:0.2f})'
             ''.format(i, roc_auc[i]))

plt.plot([0, 1], [0, 1], 'k--', lw=lw)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc="lower right")
plt.savefig("ROC_curve_XGboost.jpeg", bbox_inches='tight', dpi=300)
plt.show()

# *******************************************Feature importance ranking*******************************************
# *******************************************Feature importance ranking*******************************************
# Get feature importances
importances = clf.get_booster().get_score(importance_type='weight')

# Map feature indices to feature names
feature_names = {f'f{i}': col[i] for i in range(len(col))}
importances = {feature_names[k]: v for k, v in importances.items()}

# Convert to DataFrame and sort
feature_importance_df = pd.DataFrame(list(importances.items()), columns=['Feature', 'Importance'])
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)

# Plot feature importances
plt.figure(figsize=(10, 8))
sns.barplot(x='Importance', y='Feature', data=feature_importance_df, color="m")
plt.xlabel('Feature Importance', fontsize=14)
plt.ylabel('Features', fontsize=14)
plt.title('Feature Importance Ranking (XGBoost)', fontsize=16)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.savefig("feature_importance_ranking_XGboost.jpeg", bbox_inches='tight', dpi=300)
plt.show()

# ****************************************Save feature importance*****************************
# 获取所有特征的重要性，包括重要性为0的特征
importance_dict = xgb_model.get_booster().get_score(importance_type='weight')

# 初始化所有特征的重要性值为0
all_importances = {feature: 0 for feature in col}

# 将模型输出的特征重要性映射到实际特征名称
for key, value in importance_dict.items():
    # 提取特征索引（例如'f0' -> 0）
    feature_idx = int(key[1:])
    # 根据索引获取实际特征名称
    feature_name = col[feature_idx]
    all_importances[feature_name] = value

# 转换为DataFrame并计算贡献率
feature_importance = pd.DataFrame({
    'feature_name': list(all_importances.keys()),
    'importance': list(all_importances.values())
})

# 计算总重要性并转换为比率
total_importance = feature_importance['importance'].sum()
if total_importance > 0:
    feature_importance['importance'] = feature_importance['importance'] / total_importance

# 按重要性排序并保存
feature_importance.sort_values(by='importance', ascending=False, inplace=True)
feature_importance.to_csv('38pfeature_kmeans-3-feature_importance_XGboost.csv', index=False)

# 显示所有特征（包括重要性为0的特征）
print("Total features saved:", len(feature_importance))

#*******************画图ROC******************


##*************************交叉验证（三种模型选择哪一个比较好稳定）**************************************
##################交叉验证1.lightgbm*******************
# 交叉验证：是数据集划分为n分，依次取每一份做测试集，每n-1份做训练集，多次训练模型以观测模型稳定性的方法
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt

gbm = lgb.LGBMClassifier(n_estimators=100)
gbm_s = cross_val_score(gbm, X, Y, cv=10)
plt.plot(range(1, 11), gbm_s, label =  "LightGBM",color="dodgerblue",linestyle='-',linewidth=2,alpha=0.6,marker='o',markersize=10)
plt.legend()
#plt.show()

#
##################交叉验证2.随机森林*******************
# 交叉验证：是数据集划分为n分，依次取每一份做测试集，每n-1份做训练集，多次训练模型以观测模型稳定性的方法
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt

rfc = RandomForestClassifier(n_estimators=100)
rfc_s = cross_val_score(rfc, X, Y, cv=10)

plt.plot(range(1, 11), rfc_s, label =  "RandomForest",color="orangered",linestyle='-',linewidth=2,alpha=0.3,marker='o',markersize=10)
plt.legend()
#plt.show()
##################交叉验证3.XGboost*******************
import xgboost as xgb
from xgboost.sklearn import XGBClassifier
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt

xgb_model = XGBClassifier(n_estimators=100, objective="multi:softprob", num_class=3)
label_encoder_cv = LabelEncoder()
y_encoded_cv = label_encoder_cv.fit_transform(Y)
xgb_scores = cross_val_score(xgb_model, X, y_encoded_cv, cv=10)

plt.plot(range(1, 11), xgb_scores, label="XGBoost", color="green", linestyle='-', linewidth=2, alpha=0.6, marker='o', markersize=10)
plt.ylabel("cross_val_score")
plt.xlabel("n_fold")
plt.legend()
plt.savefig("38pfeature_kmeans-3-10_fold_cross_verification.jpeg", bbox_inches = 'tight', dpi=300)
plt.show()


# # # # # ####*******************    求均值(权重)       *****************************************
import pandas as pd

# 读取三个表格
df1 = pd.read_csv('38pfeature_kmeans-3-feature_importance_LightGBM.csv')  # kmeans
df2 = pd.read_csv('38pfeature_kmeans-3-feature_importance_RF.csv')
df3 = pd.read_csv('38pfeature_kmeans-3-feature_importance_XGboost.csv')

# 确保三个表格的特征名称列一致
feature_name_col = 'feature_name'

# 将特征名称设置为索引
df1.set_index(feature_name_col, inplace=True)
df2.set_index(feature_name_col, inplace=True)
df3.set_index(feature_name_col, inplace=True)

# 找到三个表格中共同的特征名称
common_features = df1.index.intersection(df2.index).intersection(df3.index)

# 仅保留共同的特征
df1 = df1.loc[common_features]
df2 = df2.loc[common_features]
df3 = df3.loc[common_features]

# 重置索引，将特征名称列恢复为普通列
df1.reset_index(inplace=True)
df2.reset_index(inplace=True)
df3.reset_index(inplace=True)

# 拼接三个DataFrame
merged_df = pd.concat([df1, df2.iloc[:, 1], df3.iloc[:, 1]], axis=1)

# 重命名列名
merged_df.columns = ['feature_name', 'LightGBM', 'RF', 'XGboost']

# 计算三种方法对应的特征重要性均值
merged_df['mean'] = merged_df[['LightGBM', 'RF', 'XGboost']].mean(axis=1)

# 打印结果
print(merged_df)

# 保存到新文件
merged_df.to_csv('38pfeature_kmeans-3-mean_feature_importance.csv', index=False)

