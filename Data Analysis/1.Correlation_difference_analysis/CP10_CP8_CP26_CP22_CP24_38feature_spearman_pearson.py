#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: CP26_NK_Cells.py
@time: 2024/12/19 14:03
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# #****************************1-1.38feature  spearman锛?-1鍜?-2鍧囧€间竴鍒楋紝涓綅鍊间竴鍒楋級*******************************************
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy import stats
# from matplotlib.font_manager import FontProperties
#
# # 璇诲彇CSV鏂囦欢
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature_healthy.csv'
# df = pd.read_csv(file_path)
#
# # 鏌ョ湅鏁版嵁鐨勫墠鍑犺锛岀‘淇濇暟鎹纭姞杞?
# print(df.head())
#
# # 瀹氫箟鎵€鏈夌壒寰?
# features = [
#     'WBC', 'Neutrophils', 'Lymphocytes', 'Monocytes', 'Eosinophils', 'Basophils',
#     'Neutrophils%', 'Lymphocytes%', 'Monocytes%', 'Eosinophils%', 'Basophils%',
#     'NLR', 'MLR', 'ELR', 'BLR', 'T_cells%',
#     'B_cells%', 'NK_cells%', 'CD4+TEMRA%',
#     'CD4+Tn%', 'CD4+Tcm%', 'CD4+Ttm%', 'CD4+Tem%', 'Tregs%', 'CD4+Tm%',
#     'CD4+T%', 'immature_NK_cells%', 'Mature_NK_cells%', 'B_native%',
#     'B_memory%', 'CD8+T%', 'CD8+TEMRA%', 'CD8+Tn%', 'CD8+Tcm%',
#     'CD8+Ttm%', 'CD8+Tem%', 'CD8+Tm%', 'CD4/CD8'
# ]
#
# # 姣忎簲涓壒寰佺粯鍒朵竴寮犲浘
# for i in range(0, len(features), 5):
#     subset_features = features[i:i + 5]
#
#     # 鎸夌収 'Age' 鍒楀垎缁勶紝璁＄畻鍧囧€煎拰涓綅鏁?
#     age_grouped = df.groupby('Age')[subset_features].agg(['mean', 'median']).reset_index()
#
#     # 鍒涘缓涓€涓柊鐨勫浘褰㈠璞?
#     plt.figure(figsize=(24, 10))
#
#     # 瀹氫箟棰滆壊
#     colors = ['blue', 'green', 'm', 'orange', 'skyblue', 'purple']
#
#     # 绗竴琛岋細鍧囧€煎浘
#     for j, feature in enumerate(subset_features):
#         plt.subplot(2, 5, j + 1)
#         x = age_grouped['Age']
#         y = age_grouped[(feature, 'mean')]
#
#         # 缁樺埗鏁ｇ偣鍥?
#         plt.scatter(x, y, label=f'{feature} (mean)', color=colors[j], alpha=0.6)
#         plt.xlabel('Age', fontsize=16)
#         plt.ylabel(feature, fontsize=16)
#
#         # 璁＄畻Spearman鐩稿叧鎬?
#         spearman_r, spearman_p = stats.spearmanr(x, y)
#
#         # 鏄剧ずSpearman鐩稿叧鎬у拰p鍊?
#         plt.text(0.1, 0.8, f'p-value = {spearman_p:.3e}', transform=plt.gca().transAxes, fontsize=16)
#         plt.text(0.1, 0.7, f'Spearman, r = {spearman_r:.2f}', transform=plt.gca().transAxes, fontsize=16)
#
#         # 鎷熷悎绾?
#         slope, intercept = np.polyfit(x, y, 1)
#         plt.plot(x, slope * x + intercept, color='black', label='Fit line')
#
#         plt.legend(loc='upper right')
#         # 璁剧疆鍒诲害瀛椾綋澶у皬
#         plt.tick_params(axis='both', labelsize=16)
#
#         # 璁剧疆瀛椾綋灞炴€?
#         font_prop = FontProperties(size=16)
#         plt.xticks(fontproperties=font_prop)
#
#     # 绗簩琛岋細涓綅鏁板浘
#     for j, feature in enumerate(subset_features):
#         plt.subplot(2, 5, j + 6)
#         x = age_grouped['Age']
#         y = age_grouped[(feature, 'median')]
#
#         # 缁樺埗鏁ｇ偣鍥?
#         plt.scatter(x, y, label=f'{feature} (median)', color=colors[j], alpha=0.6)
#         plt.xlabel('Age', fontsize=16)
#         plt.ylabel(feature, fontsize=16)
#
#         # 璁＄畻Spearman鐩稿叧鎬?
#         spearman_r, spearman_p = stats.spearmanr(x, y)
#
#         # 鏄剧ずSpearman鐩稿叧鎬у拰p鍊?
#         plt.text(0.1, 0.8, f'p-value = {spearman_p:.3e}', transform=plt.gca().transAxes, fontsize=16)
#         plt.text(0.1, 0.7, f'Spearman, r = {spearman_r:.2f}', transform=plt.gca().transAxes, fontsize=16)
#
#         # 鎷熷悎绾?
#         slope, intercept = np.polyfit(x, y, 1)
#         plt.plot(x, slope * x + intercept, color='black', label='Fit line')
#
#         plt.legend(loc='upper right')
#         # 璁剧疆鍒诲害瀛椾綋澶у皬
#         plt.tick_params(axis='both', labelsize=16)
#
#         # 璁剧疆瀛椾綋灞炴€?
#         font_prop = FontProperties(size=16)
#         plt.xticks(fontproperties=font_prop)
#
#     # 璋冩暣甯冨眬骞朵繚瀛樺浘褰?
#     plt.tight_layout()
#     plt.savefig(f'Figures/spearman_{i+1}-{i+5}.pdf', dpi=300)
#     plt.savefig(f'Figures/spearman_{i+1}-{i+5}.jpg', dpi=300)
#     plt.show()
#
# #****************************1-2.38feature  pearson*******************************************
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy import stats
# from matplotlib.font_manager import FontProperties
#
# # 璇诲彇CSV鏂囦欢
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature_healthy.csv'
# df = pd.read_csv(file_path)
#
# # 鏌ョ湅鏁版嵁鐨勫墠鍑犺锛岀‘淇濇暟鎹纭姞杞?
# print(df.head())
#
# # 瀹氫箟鎵€鏈夌壒寰?
# features = [
#     'WBC', 'Neutrophils', 'Lymphocytes', 'Monocytes', 'Eosinophils', 'Basophils',
#     'Neutrophils%', 'Lymphocytes%', 'Monocytes%', 'Eosinophils%', 'Basophils%',
#     'NLR', 'MLR', 'ELR', 'BLR', 'T_cells%',
#     'B_cells%', 'NK_cells%', 'CD4+TEMRA%',
#     'CD4+Tn%', 'CD4+Tcm%', 'CD4+Ttm%', 'CD4+Tem%', 'Tregs%', 'CD4+Tm%',
#     'CD4+T%', 'immature_NK_cells%', 'Mature_NK_cells%', 'B_native%',
#     'B_memory%', 'CD8+T%', 'CD8+TEMRA%', 'CD8+Tn%', 'CD8+Tcm%',
#     'CD8+Ttm%', 'CD8+Tem%', 'CD8+Tm%', 'CD4/CD8'
# ]
#
#
# # 姣忎簲涓壒寰佺粯鍒朵竴寮犲浘
# for i in range(0, len(features), 5):
#     subset_features = features[i:i + 5]
#
#     # 鎸夌収 'Age' 鍒楀垎缁勶紝璁＄畻鍧囧€煎拰涓綅鏁?
#     age_grouped = df.groupby('Age')[subset_features].agg(['mean', 'median']).reset_index()
#
#     # 鍒涘缓涓€涓柊鐨勫浘褰㈠璞?
#     plt.figure(figsize=(24, 10))
#
#     # 瀹氫箟棰滆壊
#     colors = ['blue', 'green', 'm', 'orange', 'skyblue', 'purple']
#
#     # 绗竴琛岋細鍧囧€煎浘
#     for j, feature in enumerate(subset_features):
#         plt.subplot(2, 5, j + 1)
#         x = age_grouped['Age']
#         y = age_grouped[(feature, 'mean')]
#
#         # 缁樺埗鏁ｇ偣鍥?
#         plt.scatter(x, y, label=f'{feature} (mean)', color=colors[j], alpha=0.6)
#         plt.xlabel('Age', fontsize=16)
#         plt.ylabel(feature, fontsize=16)
#
#         # 璁＄畻Pearson鐩稿叧鎬?
#         pearson_r, pearson_p = stats.pearsonr(x, y)  # 淇敼涓篜earson鐩稿叧鎬?
#
#         # 鏄剧ずPearson鐩稿叧鎬у拰p鍊?
#         plt.text(0.1, 0.8, f'p-value = {pearson_p:.3e}', transform=plt.gca().transAxes, fontsize=16)
#         plt.text(0.1, 0.7, f'Pearson, r = {pearson_r:.2f}', transform=plt.gca().transAxes, fontsize=16)
#
#         # 鎷熷悎绾?
#         slope, intercept = np.polyfit(x, y, 1)
#         plt.plot(x, slope * x + intercept, color='black', label='Fit line')
#
#         plt.legend(loc='upper right')
#         # 璁剧疆鍒诲害瀛椾綋澶у皬
#         plt.tick_params(axis='both', labelsize=16)
#
#         # 璁剧疆瀛椾綋灞炴€?
#         font_prop = FontProperties(size=16)
#         plt.xticks(fontproperties=font_prop)
#
#     # 绗簩琛岋細涓綅鏁板浘
#     for j, feature in enumerate(subset_features):
#         plt.subplot(2, 5, j + 6)
#         x = age_grouped['Age']
#         y = age_grouped[(feature, 'median')]
#
#         # 缁樺埗鏁ｇ偣鍥?
#         plt.scatter(x, y, label=f'{feature} (median)', color=colors[j], alpha=0.6)
#         plt.xlabel('Age', fontsize=16)
#         plt.ylabel(feature, fontsize=16)
#
#         # 璁＄畻Pearson鐩稿叧鎬?
#         pearson_r, pearson_p = stats.pearsonr(x, y)  # 淇敼涓篜earson鐩稿叧鎬?
#
#         # 鏄剧ずPearson鐩稿叧鎬у拰p鍊?
#         plt.text(0.1, 0.8, f'p-value = {pearson_p:.3e}', transform=plt.gca().transAxes, fontsize=16)
#         plt.text(0.1, 0.7, f'Pearson, r = {pearson_r:.2f}', transform=plt.gca().transAxes, fontsize=16)
#
#         # 鎷熷悎绾?
#         slope, intercept = np.polyfit(x, y, 1)
#         plt.plot(x, slope * x + intercept, color='black', label='Fit line')
#
#         plt.legend(loc='upper right')
#         # 璁剧疆鍒诲害瀛椾綋澶у皬
#         plt.tick_params(axis='both', labelsize=16)
#
#         # 璁剧疆瀛椾綋灞炴€?
#         font_prop = FontProperties(size=16)
#         plt.xticks(fontproperties=font_prop)
#
#     # 璋冩暣甯冨眬骞朵繚瀛樺浘褰?
#     plt.tight_layout()
#     plt.savefig(f'Figures/pearson_{i+1}-{i+5}.pdf', dpi=300)
#     plt.savefig(f'Figures/pearson_{i+1}-{i+5}.jpg', dpi=300)
#     plt.show()

#****************************1-3.38feature  spearman锛堝潎鍊?15鐗瑰緛涓€寮犲浘锛?******************************************
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from matplotlib.font_manager import FontProperties

# 璇诲彇CSV鏂囦欢
file_path = os.path.join(BASE_DIR, 'CP10_CP8_CP26_CP22_CP24_38feature_healthy.csv')
df = pd.read_csv(file_path)

# 鏌ョ湅鏁版嵁鐨勫墠鍑犺锛岀‘淇濇暟鎹纭姞杞?
print(df.head())

# 瀹氫箟鎵€鏈夌壒寰?
features = [
    'WBC', 'Neutrophils', 'Lymphocytes', 'Monocytes', 'Eosinophils', 'Basophils',
    'Neutrophils%', 'Lymphocytes%', 'Monocytes%', 'Eosinophils%', 'Basophils%',
    'NLR', 'MLR', 'ELR', 'BLR', 'T_cells%',
    'B_cells%', 'NK_cells%', 'CD4+TEMRA%',
    'CD4+Tn%', 'CD4+Tcm%', 'CD4+Ttm%', 'CD4+Tem%', 'Tregs%', 'CD4+Tm%',
    'CD4+T%', 'immature_NK_cells%', 'Mature_NK_cells%', 'B_native%',
    'B_memory%', 'CD8+T%', 'CD8+TEMRA%', 'CD8+Tn%', 'CD8+Tcm%',
    'CD8+Ttm%', 'CD8+Tem%', 'CD8+Tm%', 'CD4/CD8'
]


# 姣?15 涓壒寰佺粯鍒朵竴寮犲浘
for i in range(0, len(features), 15):
    subset_features = features[i:i + 15]

    # 鎸夌収 'Age' 鍒楀垎缁勶紝璁＄畻鍧囧€?
    age_grouped = df.groupby('Age')[subset_features].agg(['mean']).reset_index()

    # 鍒涘缓涓€涓柊鐨勫浘褰㈠璞?
    plt.figure(figsize=(24, 16))

    # 瀹氫箟棰滆壊
    colors = ['blue', 'green', 'm', 'orange', 'skyblue', 'purple']

    # 缁樺埗鍧囧€煎浘
    for j, feature in enumerate(subset_features):
        plt.subplot(3, 5, j + 1)
        x = age_grouped['Age']
        y = age_grouped[(feature, 'mean')]

        # 缁樺埗鏁ｇ偣鍥?
        plt.scatter(x, y, label=f'{feature} (mean)', color=colors[j % len(colors)], alpha=0.6)
        plt.xlabel('Age', fontsize=16)
        plt.ylabel(feature, fontsize=16)

        # 璁＄畻Spearman鐩稿叧鎬?
        spearman_r, spearman_p = stats.spearmanr(x, y)

        # 鏄剧ずSpearman鐩稿叧鎬у拰p鍊?
        plt.text(0.1, 0.8, f'p-value = {spearman_p:.3e}', transform=plt.gca().transAxes, fontsize=16)
        plt.text(0.1, 0.7, f'Spearman, r = {spearman_r:.2f}', transform=plt.gca().transAxes, fontsize=16)

        # 鎷熷悎绾?
        slope, intercept = np.polyfit(x, y, 1)
        plt.plot(x, slope * x + intercept, color='black', label='Fit line')

        plt.legend(loc='upper right')
        # 璁剧疆鍒诲害瀛椾綋澶у皬
        plt.tick_params(axis='both', labelsize=16)

        # 璁剧疆瀛椾綋灞炴€?
        font_prop = FontProperties(size=16)
        plt.xticks(fontproperties=font_prop)

    # 璋冩暣甯冨眬骞朵繚瀛樺浘褰?
    plt.tight_layout()
    plt.savefig(f'Figures/spearman_mean_{i+1}-{i+15}.pdf', dpi=300)
    plt.savefig(f'Figures/spearman_mean_{i+1}-{i+15}.jpg', dpi=300)
    plt.show()


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from matplotlib.font_manager import FontProperties

# 璇诲彇CSV鏂囦欢
file_path = os.path.join(BASE_DIR, 'CP10_CP8_CP26_CP22_CP24_38feature_healthy.csv')
df = pd.read_csv(file_path)

# 鏌ョ湅鏁版嵁鐨勫墠鍑犺锛岀‘淇濇暟鎹纭姞杞?
print(df.head())

# 瀹氫箟鎵€鏈夌壒寰?
features = [
    'WBC', 'Neutrophils', 'Lymphocytes', 'Monocytes', 'Eosinophils', 'Basophils',
    'Neutrophils%', 'Lymphocytes%', 'Monocytes%', 'Eosinophils%', 'Basophils%',
    'NLR', 'MLR', 'ELR', 'BLR', 'T_cells%',
    'B_cells%', 'NK_cells%', 'CD4+TEMRA%',
    'CD4+Tn%', 'CD4+Tcm%', 'CD4+Ttm%', 'CD4+Tem%', 'Tregs%', 'CD4+Tm%',
    'CD4+T%', 'immature_NK_cells%', 'Mature_NK_cells%', 'B_native%',
    'B_memory%', 'CD8+T%', 'CD8+TEMRA%', 'CD8+Tn%', 'CD8+Tcm%',
    'CD8+Ttm%', 'CD8+Tem%', 'CD8+Tm%', 'CD4/CD8'
]

# 瀹氫箟涓€涓嚱鏁版潵缁樺埗涓€涓壒寰佺粍
def plot_feature_group(subset_features, rows, cols, filename_base):
    # 鎸夌収 'Age' 鍒楀垎缁勶紝璁＄畻鍧囧€?
    age_grouped = df.groupby('Age')[subset_features].agg(['mean']).reset_index()

    # 鍒涘缓涓€涓柊鐨勫浘褰㈠璞?
    plt.figure(figsize=(24, 16))

    # 瀹氫箟棰滆壊
    colors = ['blue', 'green', 'm', 'orange', 'skyblue', 'purple']

    # 缁樺埗鍧囧€煎浘
    for j, feature in enumerate(subset_features):
        plt.subplot(rows, cols, j + 1)
        x = age_grouped['Age']
        y = age_grouped[(feature, 'mean')]

        # 缁樺埗鏁ｇ偣鍥?
        plt.scatter(x, y, label=f'{feature} (mean)', color=colors[j % len(colors)], alpha=0.6)
        plt.xlabel('Age', fontsize=16)
        plt.ylabel(feature, fontsize=16)

        # 璁＄畻Spearman鐩稿叧鎬?
        spearman_r, spearman_p = stats.spearmanr(x, y)

        # 鏄剧ずSpearman鐩稿叧鎬у拰p鍊?
        plt.text(0.1, 0.8, f'p-value = {spearman_p:.3e}', transform=plt.gca().transAxes, fontsize=16)
        plt.text(0.1, 0.7, f'Spearman, r = {spearman_r:.2f}', transform=plt.gca().transAxes, fontsize=16)

        # 鎷熷悎绾?
        slope, intercept = np.polyfit(x, y, 1)
        plt.plot(x, slope * x + intercept, color='black', label='Fit line')

        plt.legend(loc='upper right')
        # 璁剧疆鍒诲害瀛椾綋澶у皬
        plt.tick_params(axis='both', labelsize=16)

        # 璁剧疆瀛椾綋灞炴€?
        font_prop = FontProperties(size=16)
        plt.xticks(fontproperties=font_prop)

    # 璋冩暣甯冨眬骞朵繚瀛樺浘褰?
    plt.tight_layout()
    plt.savefig(f'Figures/{filename_base}.jpg', dpi=300)
    plt.savefig(f'Figures/{filename_base}.pdf', dpi=300)
    plt.show()

# 缁樺埗鍓?8涓壒寰?
plot_feature_group(features[:18], 3, 6, 'spearman_mean_1-18')

# 缁樺埗鍚?0涓壒寰?
plot_feature_group(features[18:], 4, 5, 'spearman_mean_19-38')

# ##****************************1-4.38feature  pearson锛堝潎鍊?15鐗瑰緛锛?******************************************
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy import stats
# from matplotlib.font_manager import FontProperties
#
# # 璇诲彇 CSV 鏂囦欢
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature_healthy.csv'
# df = pd.read_csv(file_path)
#
# # 鏌ョ湅鏁版嵁鐨勫墠鍑犺锛岀‘淇濇暟鎹纭姞杞?
# print(df.head())
#
# # 瀹氫箟鎵€鏈夌壒寰?
# features = [
#     'WBC', 'Neutrophils', 'Lymphocytes', 'Monocytes', 'Eosinophils', 'Basophils',
#     'Neutrophils%', 'Lymphocytes%', 'Monocytes%', 'Eosinophils%', 'Basophils%',
#     'NLR', 'MLR', 'ELR', 'BLR', 'T_cells%',
#     'B_cells%', 'NK_cells%', 'CD4+TEMRA%',
#     'CD4+Tn%', 'CD4+Tcm%', 'CD4+Ttm%', 'CD4+Tem%', 'Tregs%', 'CD4+Tm%',
#     'CD4+T%', 'immature_NK_cells%', 'Mature_NK_cells%', 'B_native%',
#     'B_memory%', 'CD8+T%', 'CD8+TEMRA%', 'CD8+Tn%', 'CD8+Tcm%',
#     'CD8+Ttm%', 'CD8+Tem%', 'CD8+Tm%', 'CD4/CD8'
# ]
#
#
# # 姣?15 涓壒寰佺粯鍒朵竴寮犲浘
# for i in range(0, len(features), 15):
#     subset_features = features[i:i + 15]
#
#     # 鎸夌収 'Age' 鍒楀垎缁勶紝璁＄畻鍧囧€?
#     age_grouped = df.groupby('Age')[subset_features].agg(['mean']).reset_index()
#
#     # 鍒涘缓涓€涓柊鐨勫浘褰㈠璞?
#     plt.figure(figsize=(24, 16))
#
#     # 瀹氫箟棰滆壊
#     colors = ['blue', 'green', 'm', 'orange', 'skyblue', 'purple']
#
#     # 缁樺埗鍧囧€煎浘
#     for j, feature in enumerate(subset_features):
#         plt.subplot(3, 5, j + 1)
#         x = age_grouped['Age']
#         y = age_grouped[(feature, 'mean')]
#
#         # 缁樺埗鏁ｇ偣鍥?
#         plt.scatter(x, y, label=f'{feature} (mean)', color=colors[j % len(colors)], alpha=0.6)
#         plt.xlabel('Age', fontsize=16)
#         plt.ylabel(feature, fontsize=16)
#
#         # 璁＄畻 Pearson 鐩稿叧鎬?
#         pearson_r, pearson_p = stats.pearsonr(x, y)
#
#         # 鏄剧ず Pearson 鐩稿叧鎬у拰 p 鍊?
#         plt.text(0.1, 0.8, f'p-value = {pearson_p:.3e}', transform=plt.gca().transAxes, fontsize=16)
#         plt.text(0.1, 0.7, f'Pearson, r = {pearson_r:.2f}', transform=plt.gca().transAxes, fontsize=16)
#
#         # 鎷熷悎绾?
#         slope, intercept = np.polyfit(x, y, 1)
#         plt.plot(x, slope * x + intercept, color='black', label='Fit line')
#
#         plt.legend(loc='upper right')
#         # 璁剧疆鍒诲害瀛椾綋澶у皬
#         plt.tick_params(axis='both', labelsize=16)
#
#         # 璁剧疆瀛椾綋灞炴€?
#         font_prop = FontProperties(size=16)
#         plt.xticks(fontproperties=font_prop)
#
#     # 璋冩暣甯冨眬骞朵繚瀛樺浘褰?
#     plt.tight_layout()
#     plt.savefig(f'Figures/pearson_mean_{i+1}-{i+15}.pdf', dpi=300)
#     plt.savefig(f'Figures/pearson_mean_{i+1}-{i+15}.jpg', dpi=300)
#     plt.show()

# #****************************1-5.38feature  spearman锛堜腑浣嶅€?15鐗瑰緛锛?******************************************
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy import stats
# from matplotlib.font_manager import FontProperties
#
# # 璇诲彇CSV鏂囦欢
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature_healthy.csv'
# df = pd.read_csv(file_path)
#
# # 鏌ョ湅鏁版嵁鐨勫墠鍑犺锛岀‘淇濇暟鎹纭姞杞?
# print(df.head())
#
# # 瀹氫箟鎵€鏈夌壒寰?
# features = [
#     'WBC', 'Neutrophils', 'Lymphocytes', 'Monocytes', 'Eosinophils', 'Basophils',
#     'Neutrophils%', 'Lymphocytes%', 'Monocytes%', 'Eosinophils%', 'Basophils%',
#     'NLR', 'MLR', 'ELR', 'BLR', 'T_cells%',
#     'B_cells%', 'NK_cells%', 'CD4+TEMRA%',
#     'CD4+Tn%', 'CD4+Tcm%', 'CD4+Ttm%', 'CD4+Tem%', 'Tregs%', 'CD4+Tm%',
#     'CD4+T%', 'immature_NK_cells%', 'Mature_NK_cells%', 'B_native%',
#     'B_memory%', 'CD8+T%', 'CD8+TEMRA%', 'CD8+Tn%', 'CD8+Tcm%',
#     'CD8+Ttm%', 'CD8+Tem%', 'CD8+Tm%', 'CD4/CD8'
# ]
#
#
# # 姣?15 涓壒寰佺粯鍒朵竴寮犲浘
# for i in range(0, len(features), 15):
#     subset_features = features[i:i + 15]
#
#     # 鎸夌収 'Age' 鍒楀垎缁勶紝璁＄畻涓綅鏁?
#     age_grouped = df.groupby('Age')[subset_features].agg(['median']).reset_index()
#
#     # 鍒涘缓涓€涓柊鐨勫浘褰㈠璞?
#     plt.figure(figsize=(24, 16))
#
#     # 瀹氫箟棰滆壊
#     colors = ['blue', 'green', 'm', 'orange', 'skyblue', 'purple']
#
#     # 缁樺埗涓綅鏁板浘
#     for j, feature in enumerate(subset_features):
#         plt.subplot(3, 5, j + 1)
#         x = age_grouped['Age']
#         y = age_grouped[(feature, 'median')]
#
#         # 缁樺埗鏁ｇ偣鍥?
#         plt.scatter(x, y, label=f'{feature} (median)', color=colors[j % len(colors)], alpha=0.6)
#         plt.xlabel('Age', fontsize=16)
#         plt.ylabel(feature, fontsize=16)
#
#         # 璁＄畻 Pearson 鐩稿叧鎬?
#         pearson_r, pearson_p = stats.pearsonr(x, y)
#
#         # 鏄剧ず Pearson 鐩稿叧鎬у拰 p 鍊?
#         plt.text(0.1, 0.8, f'p-value = {pearson_p:.3e}', transform=plt.gca().transAxes, fontsize=16)
#         plt.text(0.1, 0.7, f'Pearson, r = {pearson_r:.2f}', transform=plt.gca().transAxes, fontsize=16)
#
#         # 鎷熷悎绾?
#         slope, intercept = np.polyfit(x, y, 1)
#         plt.plot(x, slope * x + intercept, color='black', label='Fit line')
#
#         plt.legend(loc='upper right')
#         # 璁剧疆鍒诲害瀛椾綋澶у皬
#         plt.tick_params(axis='both', labelsize=16)
#
#         # 璁剧疆瀛椾綋灞炴€?
#         font_prop = FontProperties(size=16)
#         plt.xticks(fontproperties=font_prop)
#
#     # 璋冩暣甯冨眬骞朵繚瀛樺浘褰?
#     plt.tight_layout()
#     plt.savefig(f'Figures/pearson_median_{i+1}-{i+15}.pdf', dpi=300)
#     plt.savefig(f'Figures/pearson_median_{i+1}-{i+15}.jpg', dpi=300)
#     plt.show()
#
#
# #****************************1-6.38feature  pearson锛堜腑浣嶅€?15鐗瑰緛锛?******************************************
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy import stats
# from matplotlib.font_manager import FontProperties
#
# # 璇诲彇CSV鏂囦欢
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature_healthy.csv'
# df = pd.read_csv(file_path)
#
# # 鏌ョ湅鏁版嵁鐨勫墠鍑犺锛岀‘淇濇暟鎹纭姞杞?
# print(df.head())
#
# # 瀹氫箟鎵€鏈夌壒寰?
# features = [
#     'WBC', 'Neutrophils', 'Lymphocytes', 'Monocytes', 'Eosinophils', 'Basophils',
#     'Neutrophils%', 'Lymphocytes%', 'Monocytes%', 'Eosinophils%', 'Basophils%',
#     'NLR', 'MLR', 'ELR', 'BLR', 'T_cells%',
#     'B_cells%', 'NK_cells%', 'CD4+TEMRA%',
#     'CD4+Tn%', 'CD4+Tcm%', 'CD4+Ttm%', 'CD4+Tem%', 'Tregs%', 'CD4+Tm%',
#     'CD4+T%', 'immature_NK_cells%', 'Mature_NK_cells%', 'B_native%',
#     'B_memory%', 'CD8+T%', 'CD8+TEMRA%', 'CD8+Tn%', 'CD8+Tcm%',
#     'CD8+Ttm%', 'CD8+Tem%', 'CD8+Tm%', 'CD4/CD8'
# ]
#
#
# # 姣?15 涓壒寰佺粯鍒朵竴寮犲浘
# for i in range(0, len(features), 15):
#     subset_features = features[i:i + 15]
#
#     # 鎸夌収 'Age' 鍒楀垎缁勶紝璁＄畻涓綅鏁?
#     age_grouped = df.groupby('Age')[subset_features].agg(['median']).reset_index()
#
#     # 鍒涘缓涓€涓柊鐨勫浘褰㈠璞?
#     plt.figure(figsize=(24, 16))
#
#     # 瀹氫箟棰滆壊
#     colors = ['blue', 'green', 'm', 'orange', 'skyblue', 'purple']
#
#     # 缁樺埗涓綅鏁板浘
#     for j, feature in enumerate(subset_features):
#         plt.subplot(3, 5, j + 1)
#         x = age_grouped['Age']
#         y = age_grouped[(feature, 'median')]
#
#         # 缁樺埗鏁ｇ偣鍥?
#         plt.scatter(x, y, label=f'{feature} (median)', color=colors[j % len(colors)], alpha=0.6)
#         plt.xlabel('Age', fontsize=16)
#         plt.ylabel(feature, fontsize=16)
#
#         # 璁＄畻 Pearson 鐩稿叧鎬?
#         pearson_r, pearson_p = stats.pearsonr(x, y)
#
#         # 鏄剧ず Pearson 鐩稿叧鎬у拰 p 鍊?
#         plt.text(0.1, 0.8, f'p-value = {pearson_p:.3e}', transform=plt.gca().transAxes, fontsize=16)
#         plt.text(0.1, 0.7, f'Pearson, r = {pearson_r:.2f}', transform=plt.gca().transAxes, fontsize=16)
#
#         # 鎷熷悎绾?
#         slope, intercept = np.polyfit(x, y, 1)
#         plt.plot(x, slope * x + intercept, color='black', label='Fit line')
#
#         plt.legend(loc='upper right')
#         # 璁剧疆鍒诲害瀛椾綋澶у皬
#         plt.tick_params(axis='both', labelsize=16)
#
#         # 璁剧疆瀛椾綋灞炴€?
#         font_prop = FontProperties(size=16)
#         plt.xticks(fontproperties=font_prop)
#
#     # 璋冩暣甯冨眬骞朵繚瀛樺浘褰?
#     plt.tight_layout()
#     plt.savefig(f'Figures/pearson_median_{i+1}-{i+15}.pdf', dpi=300)
#     plt.savefig(f'Figures/pearson_median_{i+1}-{i+15}.jpg', dpi=300)
#     plt.show()


# #*********************************2-1鎵€鏈夋暟鎹笌骞撮緞鐨勭浉鍏虫€э紙spearman锛?*****************************************
# import pandas as pd
# from scipy.stats import spearmanr
# import matplotlib.pyplot as plt
# import seaborn as sns
#
# # 璇诲彇鏁版嵁
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature_healthy.csv'
# data = pd.read_csv(file_path)
#
# # 鍒犻櫎 Age 鍒椾腑鍖呭惈缂哄け鍊肩殑琛?
# data.dropna(subset=['Age'], inplace=True)
#
# # 瀹氫箟瑕佽绠楃浉鍏虫€х殑鐗瑰緛
# features = [
#     'WBC', 'Neutrophils', 'Lymphocytes', 'Monocytes', 'Eosinophils', 'Basophils',
#     'Neutrophils%', 'Lymphocytes%', 'Monocytes%', 'Eosinophils%', 'Basophils%',
#     'NLR', 'MLR', 'ELR', 'BLR', 'T_cells%',
#     'B_cells%', 'NK_cells%', 'CD4+TEMRA%',
#     'CD4+Tn%', 'CD4+Tcm%', 'CD4+Ttm%', 'CD4+Tem%', 'Tregs%', 'CD4+Tm%',
#     'CD4+T%', 'immature_NK_cells%', 'Mature_NK_cells%', 'B_native%',
#     'B_memory%', 'CD8+T%', 'CD8+TEMRA%', 'CD8+Tn%', 'CD8+Tcm%',
#     'CD8+Ttm%', 'CD8+Tem%', 'CD8+Tm%', 'CD4/CD8'
# ]
#
# age = data['Age']
#
# # 姣?5涓壒寰佺粯鍒朵竴寮犲浘
# for i in range(0, len(features), 15):
#     subset_features = features[i:i+15]
#
#     # 鍒涘缓涓€涓瓧鍏告潵瀛樺偍缁撴灉
#     correlation_results = {}
#
#     # 璁＄畻 Spearman 鐩稿叧鎬у強 p-value
#     for feature in subset_features:
#         spearman_corr, spearman_p = spearmanr(data[feature], age)
#         correlation_results[feature] = {
#             'Spearman_Correlation': spearman_corr,
#             'Spearman_p-value': spearman_p
#         }
#
#     # 灏嗙粨鏋滆浆鎹负 DataFrame
#     results_df = pd.DataFrame(correlation_results).T
#
#     # 鎵撳嵃缁撴灉
#     print(results_df)
#
#     # 鍒涘缓鍥惧舰鍜屽瓙鍥?
#     fig, axes = plt.subplots(nrows=3, ncols=5, figsize=(24, 12))
#     axes = axes.flatten()  # 灞曞钩鏁扮粍浠ユ柟渚胯凯浠?
#
#     # 缁樺埗鏁ｇ偣鍥?
#     for j, feature in enumerate(subset_features):
#         if j >= len(axes):
#             break
#         sns.regplot(x=age, y=data[feature], marker='o', ax=axes[j], line_kws={'color': 'red'})
#
#         # 娣诲姞鐩稿叧鎬т俊鎭?
#         spearman_corr = results_df.loc[feature, 'Spearman_Correlation']
#         spearman_p = results_df.loc[feature, 'Spearman_p-value']
#
#         axes[j].set_xlabel('Age', fontsize=16)
#         axes[j].set_ylabel(feature, fontsize=16)
#
#         # 鍦ㄥ浘涓婃坊鍔犳枃鏈敞閲?
#         axes[j].text(0.05, 0.95,
#                      f'Spearman r: {spearman_corr:.4f}\np-value: {spearman_p:.2e}',
#                      transform=axes[j].transAxes, fontsize=16, verticalalignment='top')
#
#         # 璁剧疆鍒诲害瀛椾綋澶у皬
#         axes[j].tick_params(axis='both', labelsize=16)
#
#     # 绉婚櫎澶氫綑鐨勫瓙鍥撅紙濡傛灉鏈夛級
#     for j in range(len(subset_features), len(axes)):
#         fig.delaxes(axes[j])
#
#     # 淇濆瓨鍥惧舰涓烘枃浠?
#     plt.tight_layout()
#     plt.savefig(f'Figures/spearman_correlation_plots_{i+1}-{i+15}.pdf', dpi=300)
#     plt.savefig(f'Figures/spearman_correlation_plots_{i+1}-{i+15}.jpg', dpi=300)
#     plt.show()

import pandas as pd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import seaborn as sns

# 璇诲彇鏁版嵁
file_path = os.path.join(BASE_DIR, 'CP10_CP8_CP26_CP22_CP24_38feature_healthy.csv')
data = pd.read_csv(file_path)

# 鍒犻櫎 Age 鍒椾腑鍖呭惈缂哄け鍊肩殑琛?
data.dropna(subset=['Age'], inplace=True)

# 瀹氫箟瑕佽绠楃浉鍏虫€х殑鐗瑰緛
features = [
    'WBC', 'Neutrophils', 'Lymphocytes', 'Monocytes', 'Eosinophils', 'Basophils',
    'Neutrophils%', 'Lymphocytes%', 'Monocytes%', 'Eosinophils%', 'Basophils%',
    'NLR', 'MLR', 'ELR', 'BLR', 'T_cells%',
    'B_cells%', 'NK_cells%', 'CD4+TEMRA%',
    'CD4+Tn%', 'CD4+Tcm%', 'CD4+Ttm%', 'CD4+Tem%', 'Tregs%', 'CD4+Tm%',
    'CD4+T%', 'immature_NK_cells%', 'Mature_NK_cells%', 'B_native%',
    'B_memory%', 'CD8+T%', 'CD8+TEMRA%', 'CD8+Tn%', 'CD8+Tcm%',
    'CD8+Ttm%', 'CD8+Tem%', 'CD8+Tm%', 'CD4/CD8'
]

age = data['Age']

# 缁樺埗鍓?8涓壒寰?
first_18_features = features[:18]

# 璁＄畻 Spearman 鐩稿叧鎬у強 p-value
correlation_results = {}
for feature in first_18_features:
    spearman_corr, spearman_p = spearmanr(data[feature], age)
    correlation_results[feature] = {
        'Spearman_Correlation': spearman_corr,
        'Spearman_p-value': spearman_p
    }

# 杞崲涓?DataFrame
results_df = pd.DataFrame(correlation_results).T

# 鎵撳嵃缁撴灉
print(results_df)

# 鍒涘缓鍥惧舰鍜屽瓙鍥撅紙3琛?鍒楋級
fig, axes = plt.subplots(nrows=3, ncols=6, figsize=(24, 12))
axes = axes.flatten()

# 缁樺埗鏁ｇ偣鍥?
for j, feature in enumerate(first_18_features):
    sns.regplot(x=age, y=data[feature], marker='o', ax=axes[j], line_kws={'color': 'red'})

    # 娣诲姞鐩稿叧鎬т俊鎭?
    spearman_corr = correlation_results[feature]['Spearman_Correlation']
    spearman_p = correlation_results[feature]['Spearman_p-value']

    axes[j].set_xlabel('Age', fontsize=16)
    axes[j].set_ylabel(feature, fontsize=16)

    # 娣诲姞鏂囨湰娉ㄩ噴
    axes[j].text(0.05, 0.95,
                 f'Spearman r: {spearman_corr:.4f}\np-value: {spearman_p:.2e}',
                 transform=axes[j].transAxes, fontsize=16, verticalalignment='top')

    # 璁剧疆鍒诲害瀛椾綋澶у皬
    axes[j].tick_params(axis='both', labelsize=16)

# 绉婚櫎澶氫綑鐨勫瓙鍥?
for j in range(len(first_18_features), len(axes)):
    fig.delaxes(axes[j])

# 淇濆瓨鍥惧舰涓烘枃浠?
plt.tight_layout()
plt.savefig('Figures/spearman_correlation_plots_1-18.pdf', dpi=300)
plt.savefig('Figures/spearman_correlation_plots_1-18.jpg', dpi=300)
plt.show()

# 缁樺埗鍚?0涓壒寰?
last_20_features = features[18:]

# 璁＄畻 Spearman 鐩稿叧鎬у強 p-value
correlation_results = {}
for feature in last_20_features:
    spearman_corr, spearman_p = spearmanr(data[feature], age)
    correlation_results[feature] = {
        'Spearman_Correlation': spearman_corr,
        'Spearman_p-value': spearman_p
    }

# 杞崲涓?DataFrame
results_df = pd.DataFrame(correlation_results).T

# 鎵撳嵃缁撴灉
print(results_df)

# 鍒涘缓鍥惧舰鍜屽瓙鍥撅紙4琛?鍒楋級
fig, axes = plt.subplots(nrows=4, ncols=5, figsize=(24, 16))
axes = axes.flatten()

# 缁樺埗鏁ｇ偣鍥?
for j, feature in enumerate(last_20_features):
    sns.regplot(x=age, y=data[feature], marker='o', ax=axes[j], line_kws={'color': 'red'})

    # 娣诲姞鐩稿叧鎬т俊鎭?
    spearman_corr = correlation_results[feature]['Spearman_Correlation']
    spearman_p = correlation_results[feature]['Spearman_p-value']

    axes[j].set_xlabel('Age', fontsize=16)
    axes[j].set_ylabel(feature, fontsize=16)

    # 娣诲姞鏂囨湰娉ㄩ噴
    axes[j].text(0.05, 0.95,
                 f'Spearman r: {spearman_corr:.4f}\np-value: {spearman_p:.2e}',
                 transform=axes[j].transAxes, fontsize=16, verticalalignment='top')

    # 璁剧疆鍒诲害瀛椾綋澶у皬
    axes[j].tick_params(axis='both', labelsize=16)

# 绉婚櫎澶氫綑鐨勫瓙鍥?
for j in range(len(last_20_features), len(axes)):
    fig.delaxes(axes[j])

# 淇濆瓨鍥惧舰涓烘枃浠?
plt.tight_layout()
plt.savefig('Figures/spearman_correlation_plots_19-38.pdf', dpi=300)
plt.savefig('Figures/spearman_correlation_plots_19-38.jpg', dpi=300)
plt.show()

# #*********************************2-2鎵€鏈夋暟鎹笌骞撮緞鐨勭浉鍏虫€э紙pearson锛?*****************************************
# import pandas as pd
# from scipy.stats import pearsonr
# import matplotlib.pyplot as plt
# import seaborn as sns
#
# # 璇诲彇鏁版嵁
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature_healthy.csv'
# data = pd.read_csv(file_path)
#
# # 鍒犻櫎 Age 鍒椾腑鍖呭惈缂哄け鍊肩殑琛?
# data.dropna(subset=['Age'], inplace=True)
#
# # 瀹氫箟瑕佽绠楃浉鍏虫€х殑鐗瑰緛
# features = [
#     'WBC', 'Neutrophils', 'Lymphocytes', 'Monocytes', 'Eosinophils', 'Basophils',
#     'Neutrophils%', 'Lymphocytes%', 'Monocytes%', 'Eosinophils%', 'Basophils%',
#     'NLR', 'MLR', 'ELR', 'BLR', 'T_cells%',
#     'B_cells%', 'NK_cells%', 'CD4+TEMRA%',
#     'CD4+Tn%', 'CD4+Tcm%', 'CD4+Ttm%', 'CD4+Tem%', 'Tregs%', 'CD4+Tm%',
#     'CD4+T%', 'immature_NK_cells%', 'Mature_NK_cells%', 'B_native%',
#     'B_memory%', 'CD8+T%', 'CD8+TEMRA%', 'CD8+Tn%', 'CD8+Tcm%',
#     'CD8+Ttm%', 'CD8+Tem%', 'CD8+Tm%', 'CD4/CD8'
# ]
#
# age = data['Age']
#
# # 姣?5涓壒寰佺粯鍒朵竴寮犲浘
# for i in range(0, len(features), 15):
#     subset_features = features[i:i+15]
#
#     # 鍒涘缓涓€涓瓧鍏告潵瀛樺偍缁撴灉
#     correlation_results = {}
#
#     # 璁＄畻 Pearson 鐩稿叧鎬у強 p-value
#     for feature in subset_features:
#         pearson_corr, pearson_p = pearsonr(data[feature], age)
#         correlation_results[feature] = {
#             'Pearson_Correlation': pearson_corr,
#             'Pearson_p-value': pearson_p
#         }
#
#     # 灏嗙粨鏋滆浆鎹负 DataFrame
#     results_df = pd.DataFrame(correlation_results).T
#
#     # 鎵撳嵃缁撴灉
#     print(results_df)
#
#     # 鍒涘缓鍥惧舰鍜屽瓙鍥?
#     fig, axes = plt.subplots(nrows=3, ncols=5, figsize=(24, 12))
#     axes = axes.flatten()  # 灞曞钩鏁扮粍浠ユ柟渚胯凯浠?
#
#     # 缁樺埗鏁ｇ偣鍥?
#     for j, feature in enumerate(subset_features):
#         if j >= len(axes):
#             break
#         sns.regplot(x=age, y=data[feature], marker='o', ax=axes[j], line_kws={'color': 'red'})
#
#         # 娣诲姞鐩稿叧鎬т俊鎭?
#         pearson_corr = results_df.loc[feature, 'Pearson_Correlation']
#         pearson_p = results_df.loc[feature, 'Pearson_p-value']
#
#         axes[j].set_xlabel('Age', fontsize=16)
#         axes[j].set_ylabel(feature, fontsize=16)
#
#         # 鍦ㄥ浘涓婃坊鍔犳枃鏈敞閲?
#         axes[j].text(0.05, 0.95,
#                      f'Pearson r: {pearson_corr:.4f}\np-value: {pearson_p:.2e}',
#                      transform=axes[j].transAxes, fontsize=16, verticalalignment='top')
#
#         # 璁剧疆鍒诲害瀛椾綋澶у皬
#         axes[j].tick_params(axis='both', labelsize=16)
#
#     # 绉婚櫎澶氫綑鐨勫瓙鍥撅紙濡傛灉鏈夛級
#     for j in range(len(subset_features), len(axes)):
#         fig.delaxes(axes[j])
#
#     # 淇濆瓨鍥惧舰涓烘枃浠?
#     plt.tight_layout()
#     plt.savefig(f'Figures/pearson_correlation_plots_{i+1}-{i+15}.pdf', dpi=300)
#     plt.savefig(f'Figures/pearson_correlation_plots_{i+1}-{i+15}.jpg', dpi=300)
#     plt.show()












































# ## # #**********************************1-1 绗竴鍒楀潎鍊硷紝绗簩鍒楀潎鍊?涓庡勾榫勭浉鍏虫€?spearman)5涓壒寰佷竴缁勶紙涓綅鍊煎拰鍧囧€奸兘鍦ㄤ竴寮犲浘锛?*******************************
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy import stats
#
# # 璇诲彇CSV鏂囦欢
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature_healthy.csv'##DBG1-300_CP26_Healthy.csv
# df = pd.read_csv(file_path)
#
# # 鏌ョ湅鏁版嵁鐨勫墠鍑犺锛岀‘淇濇暟鎹纭姞杞?
# print(df.head())
#
# # 鎸夌収 'Age' 鍒楀垎缁勶紝璁＄畻 'NK_cells'銆?immature_NK_cells'銆?Mature_NK_cells' 鐨勫潎鍊煎拰涓綅鏁?
# age_grouped = df.groupby('Age')[['NK_cells', 'immature_NK_cells', 'Mature_NK_cells', 'immature_NK_cells%', 'Mature_NK_cells%']].agg(
#     ['mean', 'median']).reset_index()
#
# # 淇濆瓨缁撴灉鍒?CSV 鏂囦欢
# age_grouped.to_csv('Age_NK_cells_summary.csv', index=False)
# print("缁撴灉宸蹭繚瀛樹负 'Age_NK_cells_summary.csv'")
#
# # 鍒涘缓涓€涓柊鐨勫浘褰㈠璞?
# plt.figure(figsize=(24, 10))
#
# # 瀹氫箟鐗瑰緛鍚嶇О鍜岄鑹?
# features = ['NK_cells', 'immature_NK_cells', 'Mature_NK_cells', 'immature_NK_cells%', 'Mature_NK_cells%']
# colors = ['blue', 'green', 'm','orange','skyblue','purple']
#
# # 绗竴琛岋細鍧囧€煎浘
# for i, feature in enumerate(features):
#     plt.subplot(2, 5, i + 1)  # 绗竴琛岀殑涓変釜鍥?
#     x = age_grouped['Age']
#     y = age_grouped[(feature, 'mean')]
#
#     # 缁樺埗鏁ｇ偣鍥?
#     plt.scatter(x, y, label=f'{feature} (mean)', color=colors[i], alpha=0.6)
#     #plt.title(f'{feature} vs Age (Mean)', fontsize=16)
#     plt.xlabel('Age', fontsize=16)
#     plt.ylabel(feature, fontsize=16)
#
#     # 璁＄畻Spearman鐩稿叧鎬?
#     spearman_r, spearman_p = stats.spearmanr(x, y)
#
#     # 鏄剧ずSpearman鐩稿叧鎬у拰p鍊?
#     plt.text(0.1, 0.8, f'p-value = {spearman_p:.3e}', transform=plt.gca().transAxes, fontsize=16)
#     plt.text(0.1, 0.7, f'Spearman, r = {spearman_r:.2f}', transform=plt.gca().transAxes, fontsize=16)
#
#     # 鎷熷悎绾匡紙浣跨敤np.polyfit杩涜绾挎€ф嫙鍚堬級
#     slope, intercept = np.polyfit(x, y, 1)
#     plt.plot(x, slope * x + intercept, color='black', label='Fit line')
#
#     plt.legend(loc='upper right')
#
# # 绗簩琛岋細涓綅鏁板浘
# for i, feature in enumerate(features):
#     plt.subplot(2, 5, i + 6)  # 绗簩琛岀殑涓変釜鍥?
#     x = age_grouped['Age']
#     y = age_grouped[(feature, 'median')]
#
#     # 缁樺埗鏁ｇ偣鍥?
#     plt.scatter(x, y, label=f'{feature} (median)', color=colors[i], alpha=0.6)
#     #plt.title(f'{feature} vs Age (Median)', fontsize=16)
#     plt.xlabel('Age', fontsize=16)
#     plt.ylabel(feature, fontsize=16)
#
#     # 璁＄畻Spearman鐩稿叧鎬?
#     spearman_r, spearman_p = stats.spearmanr(x, y)
#
#     # 鏄剧ずSpearman鐩稿叧鎬у拰p鍊?
#     plt.text(0.1, 0.8, f'p-value = {spearman_p:.3e}', transform=plt.gca().transAxes, fontsize=16)
#     plt.text(0.1, 0.7, f'Spearman, r = {spearman_r:.2f}', transform=plt.gca().transAxes, fontsize=16)
#
#     # 鎷熷悎绾匡紙浣跨敤np.polyfit杩涜绾挎€ф嫙鍚堬級
#     slope, intercept = np.polyfit(x, y, 1)
#     plt.plot(x, slope * x + intercept, color='black', label='Fit line')
#
#     plt.legend(loc='upper right')
#
# # 鏄剧ず鎵€鏈夊浘褰?
# plt.tight_layout()
# plt.savefig('Figures\\NK_cell_spearman.pdf',dpi=300)
# plt.savefig('Figures\\NK_cell_spearman.jpg',dpi=300)
#
# plt.show()
#
#
# #**********************************1-2 绗竴鍒楀潎鍊硷紝绗簩鍒楀潎鍊?涓庡勾榫勭浉鍏虫€?pearson)********************************
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy import stats
#
# # 璇诲彇CSV鏂囦欢
# # 璇诲彇CSV鏂囦欢
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature_healthy.csv'##DBG1-300_CP26_Healthy.csv
# df = pd.read_csv(file_path)
# # 鏌ョ湅鏁版嵁鐨勫墠鍑犺锛岀‘淇濇暟鎹纭姞杞?
# print(df.head())
#
# # 鎸夌収 'Age' 鍒楀垎缁勶紝璁＄畻 'NK_cells'銆?immature_NK_cells'銆?Mature_NK_cells' 鐨勫潎鍊煎拰涓綅鏁?
# age_grouped = df.groupby('Age')[['NK_cells', 'immature_NK_cells', 'Mature_NK_cells', 'immature_NK_cells%', 'Mature_NK_cells%']].agg(
#     ['mean', 'median']).reset_index()
#
# # 淇濆瓨缁撴灉鍒?CSV 鏂囦欢
# age_grouped.to_csv('Age_NK_cells_summary.csv', index=False)
# print("缁撴灉宸蹭繚瀛樹负 'Age_NK_cells_summary.csv'")
#
# # 鍒涘缓涓€涓柊鐨勫浘褰㈠璞?
# plt.figure(figsize=(24, 10))
#
# # 瀹氫箟鐗瑰緛鍚嶇О鍜岄鑹?
# features = ['NK_cells', 'immature_NK_cells', 'Mature_NK_cells', 'immature_NK_cells%', 'Mature_NK_cells%']
# colors = ['blue', 'green', 'm','orange','skyblue','purple']
#
# # 绗竴琛岋細鍧囧€煎浘
# for i, feature in enumerate(features):
#     plt.subplot(2, 5, i + 1)  # 绗竴琛岀殑涓変釜鍥?
#     x = age_grouped['Age']
#     y = age_grouped[(feature, 'mean')]
#
#     # 缁樺埗鏁ｇ偣鍥?
#     plt.scatter(x, y, label=f'{feature} (mean)', color=colors[i], alpha=0.6)
#     #plt.title(f'{feature} vs Age (Mean)', fontsize=16)
#     plt.xlabel('Age', fontsize=16)
#     plt.ylabel(feature, fontsize=16)
#
#     # 璁＄畻Pearson鐩稿叧鎬?
#     pearson_r, pearson_p = stats.pearsonr(x, y)  # 淇敼涓篜earson鐩稿叧鎬?
#
#     # 鏄剧ずPearson鐩稿叧鎬у拰p鍊?
#     plt.text(0.1, 0.8, f'p-value = {pearson_p:.3e}', transform=plt.gca().transAxes, fontsize=16)
#     plt.text(0.1, 0.7, f'Pearson, r = {pearson_r:.2f}', transform=plt.gca().transAxes, fontsize=16)
#
#     # 鎷熷悎绾匡紙浣跨敤np.polyfit杩涜绾挎€ф嫙鍚堬級
#     slope, intercept = np.polyfit(x, y, 1)
#     plt.plot(x, slope * x + intercept, color='black', label='Fit line')
#
#     plt.legend(loc='upper right')
#
# # 绗簩琛岋細涓綅鏁板浘
# for i, feature in enumerate(features):
#     plt.subplot(2, 5, i + 6)  # 绗簩琛岀殑涓変釜鍥?
#     x = age_grouped['Age']
#     y = age_grouped[(feature, 'median')]
#
#     # 缁樺埗鏁ｇ偣鍥?
#     plt.scatter(x, y, label=f'{feature} (median)', color=colors[i], alpha=0.6)
#     #plt.title(f'{feature} vs Age (Median)', fontsize=16)
#     plt.xlabel('Age', fontsize=16)
#     plt.ylabel(feature, fontsize=16)
#
#     # 璁＄畻Pearson鐩稿叧鎬?
#     pearson_r, pearson_p = stats.pearsonr(x, y)  # 淇敼涓篜earson鐩稿叧鎬?
#
#     # 鏄剧ずPearson鐩稿叧鎬у拰p鍊?
#     plt.text(0.1, 0.8, f'p-value = {pearson_p:.3e}', transform=plt.gca().transAxes, fontsize=16)
#     plt.text(0.1, 0.7, f'Pearson, r = {pearson_r:.2f}', transform=plt.gca().transAxes, fontsize=16)
#
#     # 鎷熷悎绾匡紙浣跨敤np.polyfit杩涜绾挎€ф嫙鍚堬級
#     slope, intercept = np.polyfit(x, y, 1)
#     plt.plot(x, slope * x + intercept, color='black', label='Fit line')
#
#     plt.legend(loc='upper right')
#
# # 鏄剧ず鎵€鏈夊浘褰?
# plt.tight_layout()
# plt.savefig('Figures\\NK_cell_pearson.pdf',dpi=300)
# plt.savefig('Figures\\NK_cell_pearson.jpg',dpi=300)
#
# plt.show()


# #********************************2-1 鍘熷鏁版嵁涓庡勾榫勭浉鍏虫€pearman*******************
# # #*********************************.spearman锛堟墍鏈夛級**********************************************
# # #
# # # # # ###鐩稿叧鎬ф楠岋紙骞撮緞涓庢暟閲忥級spearman
# import pandas as pd
# from scipy.stats import spearmanr
# import matplotlib.pyplot as plt
# import seaborn as sns
#
# # 璇诲彇鏁版嵁
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature_healthy.csv'##DBG1-300_CP26_Healthy.csv
# data = pd.read_csv(file_path)
# #print(data.columns)
# #print(data.isnull().sum())##杈撳嚭鐗瑰緛鐨勭己澶卞€间釜鏁?
# # 鍒犻櫎 Age 鍒椾腑鍖呭惈缂哄け鍊肩殑琛?
# data.dropna(subset=['Age'], inplace=True)
# # 瀹氫箟瑕佽绠楃浉鍏虫€х殑鐗瑰緛
# features = ["Eosinophils", "Neutrophils", "Basophils", "B_cells", "Monocytes", "NK_cells", "T_cells", "CD4+TEMRA", "CD4+Tn", "CD4+Tcm", "CD4+Ttm", "CD4+Tem", "Tregs", "CD4+Tm", "CD4+T"]
# age = data['Age']
# #print(data[features].isnull().sum())
#
# # # # 鍘婚櫎绂荤兢鍊硷紙浣跨敤 IQR 鏂规硶锛?
# # for feature in features:
# #     Q1 = data[feature].quantile(0.25)
# #     Q3 = data[feature].quantile(0.75)
# #     IQR = Q3 - Q1
# #     condition = (data[feature] >= Q1 - 1.5 * IQR) & (data[feature] <= Q3 + 1.5 * IQR)
# #     data = data[condition]
#
# # 杩囨护 age 鍒椾互鍖归厤鍓╀綑鏁版嵁
# age = age[data.index]
#
# # 鍒涘缓涓€涓瓧鍏告潵瀛樺偍缁撴灉
# correlation_results = {}
#
# # 璁＄畻 Spearman 鐩稿叧鎬у強 p-value
# for feature in features:
#     spearman_corr, spearman_p = spearmanr(data[feature], age)
#     correlation_results[feature] = {
#         'Spearman_Correlation': spearman_corr,
#         'Spearman_p-value': spearman_p
#     }
#
# # 灏嗙粨鏋滆浆鎹负 DataFrame
# results_df = pd.DataFrame(correlation_results).T
#
# # 鎵撳嵃缁撴灉
# print(results_df)
#
# # 鍒涘缓鍥惧舰鍜屽瓙鍥?
# fig, axes = plt.subplots(nrows=3, ncols=5, figsize=(24, 16))
# axes = axes.flatten()  # 灞曞钩鏁扮粍浠ユ柟渚胯凯浠?
#
# # 缁樺埗鏁ｇ偣鍥?
# for i, feature in enumerate(features):
#     sns.regplot(x=age, y=data[feature], marker='o', ax=axes[i], line_kws={'color': 'red'})
#
#     # 娣诲姞鐩稿叧鎬т俊鎭?
#     spearman_corr = results_df.loc[feature, 'Spearman_Correlation']
#     spearman_p = results_df.loc[feature, 'Spearman_p-value']
#
#     axes[i].set_xlabel('Age', fontsize=16)#, fontweight='bold'
#     axes[i].set_ylabel(feature, fontsize=16)#, fontweight='bold'
#
#     # 鍦ㄥ浘涓婃坊鍔犳枃鏈敞閲?
#     axes[i].text(0.05, 0.95,
#                  f'Spearman r: {spearman_corr:.4f}\np-value: {spearman_p:.2e}',
#                  transform=axes[i].transAxes, fontsize=16, verticalalignment='top')
#
#     # 璁剧疆鍒诲害瀛椾綋澶у皬
#     axes[i].tick_params(axis='both', labelsize=16)
#
# # 绉婚櫎澶氫綑鐨勫瓙鍥撅紙濡傛灉鏈夛級
# for j in range(len(features), len(axes)):
#     fig.delaxes(axes[j])
#
# #plt.tight_layout()
# # 淇濆瓨鍥惧舰涓烘枃浠?
# plt.savefig('Figures\\spearman_correlation_plots.pdf', dpi=300)
# plt.savefig('Figures\\spearman_correlation_plots.jpg', dpi=300)
# plt.show()
#
#
# #********************************2-2 鍘熷鏁版嵁涓庡勾榫勭浉鍏虫€earson*******************
# # #*********************************.pearson锛堟墍鏈夛級**********************************************
# # #
# # # # # ###鐩稿叧鎬ф楠岋紙骞撮緞涓庢暟閲忥級pearson
# import pandas as pd
# from scipy.stats import pearsonr
# import matplotlib.pyplot as plt
# import seaborn as sns
#
# # 璇诲彇鏁版嵁
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature_healthy.csv'##DBG1-300_CP26_Healthy.csv
# data = pd.read_csv(file_path)
#
# # 鍒犻櫎 Age 鍒椾腑鍖呭惈缂哄け鍊肩殑琛?
# data.dropna(subset=['Age'], inplace=True)
#
# # 瀹氫箟瑕佽绠楃浉鍏虫€х殑鐗瑰緛
# features = ["Eosinophils", "Neutrophils", "Basophils", "B_cells", "Monocytes", "NK_cells", "T_cells", "CD4+TEMRA", "CD4+Tn", "CD4+Tcm", "CD4+Ttm", "CD4+Tem", "Tregs", "CD4+Tm", "CD4+T"]
# age = data['Age']
#
# # 鍒涘缓涓€涓瓧鍏告潵瀛樺偍缁撴灉
# correlation_results = {}
#
# # 璁＄畻 Pearson 鐩稿叧鎬у強 p-value
# for feature in features:
#     pearson_corr, pearson_p = pearsonr(data[feature], age)
#     correlation_results[feature] = {
#         'Pearson_Correlation': pearson_corr,
#         'Pearson_p-value': pearson_p
#     }
#
# # 灏嗙粨鏋滆浆鎹负 DataFrame
# results_df = pd.DataFrame(correlation_results).T
#
# # 鎵撳嵃缁撴灉
# print(results_df)
#
# # 鍒涘缓鍥惧舰鍜屽瓙鍥?
# fig, axes = plt.subplots(nrows=3, ncols=5, figsize=(24, 16))
# axes = axes.flatten()  # 灞曞钩鏁扮粍浠ユ柟渚胯凯浠?
#
# # 缁樺埗鏁ｇ偣鍥?
# for i, feature in enumerate(features):
#     sns.regplot(x=age, y=data[feature], marker='o', ax=axes[i], line_kws={'color': 'red'})
#
#     # 娣诲姞鐩稿叧鎬т俊鎭?
#     pearson_corr = results_df.loc[feature, 'Pearson_Correlation']
#     pearson_p = results_df.loc[feature, 'Pearson_p-value']
#
#     axes[i].set_xlabel('Age', fontsize=16)
#     axes[i].set_ylabel(feature, fontsize=16)
#
#     # 鍦ㄥ浘涓婃坊鍔犳枃鏈敞閲?
#     axes[i].text(0.05, 0.95,
#                  f'Pearson r: {pearson_corr:.4f}\np-value: {pearson_p:.2e}',
#                  transform=axes[i].transAxes, fontsize=16, verticalalignment='top')
#
#     # 璁剧疆鍒诲害瀛椾綋澶у皬
#     axes[i].tick_params(axis='both', labelsize=16)
#
# # 绉婚櫎澶氫綑鐨勫瓙鍥撅紙濡傛灉鏈夛級
# for j in range(len(features), len(axes)):
#     fig.delaxes(axes[j])
#
# # 淇濆瓨鍥惧舰涓烘枃浠?
# plt.savefig('Figures\\pearson_correlation_plots.pdf', dpi=300)
# plt.savefig('Figures\\pearson_correlation_plots.jpg', dpi=300)
# plt.show()
#


