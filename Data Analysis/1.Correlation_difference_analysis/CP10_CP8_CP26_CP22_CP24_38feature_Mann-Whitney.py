#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: CP10_CP8_CP26_CP22_CP24_38feature_Mann-Whitney.py
@time: 2025/3/2 15:55
"""
# #*******************1-2鍘婚櫎鎴栦笉鍘婚櫎绂荤兢鍊肩绾垮浘锛堟敞閲婇儴鍒嗕唬鐮佸喅瀹氬幓闄や笌鍚︼級锛堜笉鍒嗗勾榫勬锛?********************************
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from matplotlib.font_manager import FontProperties

# 璇诲彇CSV鏂囦欢
file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature.csv'
data = pd.read_csv(file_path)

# 鏁版嵁棰勫鐞嗭細纭繚 'Label' 鍒楀寘鍚?'Cancer' 鍜?'Healthy' 绫诲埆
data['Label'] = data['Label'].replace(['epithelial', 'sarcoma'], 'Cancer')
data['Label'] = data['Label'].replace(['healthy'], 'Healthy')
print(data['Label'].unique())

# 瀹氫箟鎵€鏈夌壒寰佸垪琛?
features = [
    'Neutrophils%', 'Lymphocytes%', 'Monocytes%', 'Eosinophils%', 'Basophils%',
    'NLR', 'MLR', 'ELR', 'BLR', 'T_cells%',
    'B_cells%', 'NK_cells%', 'CD4+TEMRA%',
    'CD4+Tn%', 'CD4+Tcm%', 'CD4+Ttm%', 'CD4+Tem%', 'Tregs%', 'CD4+Tm%',
    'CD4+T%', 'immature_NK_cells%', 'Mature_NK_cells%', 'B_native%',
    'B_memory%', 'CD8+T%', 'CD8+TEMRA%', 'CD8+Tn%', 'CD8+Tcm%',
    'CD8+Ttm%', 'CD8+Tem%', 'CD8+Tm%', 'CD4/CD8'
]

# 鍘婚櫎绂荤兢鍊硷紙浣跨敤 IQR 鏂规硶锛?
for feature in features:
    Q1 = data[feature].quantile(0.25)
    Q3 = data[feature].quantile(0.75)
    IQR = Q3 - Q1
    condition = (data[feature] >= Q1 - 1.5 * IQR) & (data[feature] <= Q3 + 1.5 * IQR)
    data = data[condition]

# 鍒嗛〉璁剧疆锛屾瘡椤电粯鍒?15 涓壒寰?
features_per_page = 16
num_pages = (len(features) + features_per_page - 1) // features_per_page  # 鎬诲叡闇€瑕佸灏戦〉

# 鍒涘缓鍒嗛〉缁樺浘
for page in range(num_pages):
    start_idx = page * features_per_page
    end_idx = min((page + 1) * features_per_page, len(features))
    current_features = features[start_idx:end_idx]  # 褰撳墠椤电殑鐗瑰緛鍒楄〃

    plt.figure(figsize=(25, 20))  # 璁剧疆鐢诲竷澶у皬

    # 寰幆缁樺埗褰撳墠椤电殑鐗瑰緛
    for i, feature in enumerate(current_features):
        data_cleaned = data  # 濡傛灉闇€瑕佸幓闄ょ缇ゅ€硷紝鍙互鍚敤浠ｇ爜鍧?
        plt.subplot(4, 4, i + 1)  # 4琛?鍒楃殑瀛愬浘

        # 鎸囧畾缁樺浘椤哄簭
        sns.boxplot(x='Label', palette="Set2", y=feature, data=data_cleaned, hue_order=['Healthy', 'Cancer'], showfliers=False)
        plt.ylabel(feature, fontsize=16)
        plt.xlabel('Label', fontsize=16)

        # 杩涜 Mann-Whitney U test
        cancer_data = data_cleaned[data_cleaned['Label'] == 'Cancer'][feature]
        healthy_data = data_cleaned[data_cleaned['Label'] == 'Healthy'][feature]

        # 鏇挎崲涓?Mann-Whitney U test
        if len(cancer_data) > 0 and len(healthy_data) > 0:
            u_stat, p_value = stats.mannwhitneyu(cancer_data, healthy_data, alternative='two-sided')

            # 璁剧疆鏄捐憲鎬ф爣璁?
            if p_value < 0.0001:
                significance = '****'  # 鏋佹樉钁?
            elif p_value < 0.001:
                significance = '***'
            elif p_value < 0.01:
                significance = '**'
            elif p_value < 0.05:
                significance = '*'
            else:
                significance = 'ns'  # 涓嶆樉钁?

            # 娣诲姞鏄捐憲鎬ф爣璁板埌鍥句笂
            x1, x2 = 0, 1  # 绠辩嚎鍥剧殑 x 杞翠綅缃?
            current_data = data_cleaned[feature]
            max_data = current_data.max()
            min_data = current_data.min()
            y_line = max_data + 0.05 * (max_data - min_data)  # 璋冩暣妯嚎浣嶇疆鍩轰簬鏁版嵁鑼冨洿

            # 缁樺埗妯嚎
            plt.plot([x1, x2], [y_line, y_line], color='black', lw=1.5)

            # 娣诲姞鏄捐憲鎬х鍙?
            plt.text((x1 + x2) * 0.5, y_line + 0.001 * (max_data - min_data), significance, ha='center', va='bottom',
                     fontsize=20)
        # 璁剧疆鍒诲害瀛椾綋澶у皬
        plt.tick_params(axis='both', labelsize=16)

        # 璁剧疆瀛椾綋灞炴€?
        font_prop = FontProperties(size=16)
        plt.xticks(fontproperties=font_prop)

    # 璋冩暣甯冨眬
    plt.tight_layout()

    # 淇濆瓨褰撳墠椤电殑鍥惧儚
    plt.savefig(f'Figures\\boxplots_cancer_healthy_mannwhitney_page_{page+1}.pdf', dpi=300)
    plt.savefig(f'Figures\\boxplots_cancer_healthy_mannwhitney_page_{page+1}.jpg', dpi=300)
    plt.show()

# #38鐗瑰緛18+20
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from scipy import stats
# from matplotlib.font_manager import FontProperties
#
# # 璇诲彇CSV鏂囦欢
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature.csv'
# data = pd.read_csv(file_path)
#
# # 鏁版嵁棰勫鐞嗭細纭繚 'Label' 鍒楀寘鍚?'Cancer' 鍜?'Healthy' 绫诲埆
# data['Label'] = data['Label'].replace(['epithelial', 'sarcoma'], 'Cancer')
# data['Label'] = data['Label'].replace(['healthy'], 'Healthy')
# print(data['Label'].unique())
#
# # 瀹氫箟鎵€鏈夌壒寰佸垪琛?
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
# # 鍘婚櫎绂荤兢鍊硷紙浣跨敤 IQR 鏂规硶锛?
# for feature in features:
#     Q1 = data[feature].quantile(0.25)
#     Q3 = data[feature].quantile(0.75)
#     IQR = Q3 - Q1
#     condition = (data[feature] >= Q1 - 1.5 * IQR) & (data[feature] <= Q3 + 1.5 * IQR)
#     data = data[condition]
#
# # 鍒嗛〉璁剧疆锛屾瘡椤电粯鍒?15 涓壒寰?
# features_per_page = 15
# num_pages = (len(features) + features_per_page - 1) // features_per_page  # 鎬诲叡闇€瑕佸灏戦〉
#
# # 瀹氫箟姣忛〉鐨勫竷灞€
# layouts = {
#     15: (3, 5),    # 15 涓壒寰侊細3琛?鍒?
#     8: (2, 4)      # 8 涓壒寰侊細2琛?鍒?
# }
#
# # 鍒涘缓鍒嗛〉缁樺浘
# for page in range(num_pages):
#     start_idx = page * features_per_page
#     end_idx = min((page + 1) * features_per_page, len(features))
#     current_features = features[start_idx:end_idx]  # 褰撳墠椤电殑鐗瑰緛鍒楄〃
#
#     # 鍔ㄦ€佺‘瀹氬竷灞€
#     num_current = len(current_features)
#     if num_current in layouts:
#         rows, cols = layouts[num_current]
#     else:
#         # 濡傛灉鐗瑰緛鏁扮洰涓嶅湪棰勫畾涔夊竷灞€涓紝鍔ㄦ€佽绠楀竷灞€
#         rows = (num_current + 3) // 4
#         cols = 4
#
#     plt.figure(figsize=(24, 16))  # 璁剧疆鐢诲竷澶у皬
#
#     # 寰幆缁樺埗褰撳墠椤电殑鐗瑰緛
#     for i, feature in enumerate(current_features):
#         data_cleaned = data  # 濡傛灉闇€瑕佸幓闄ょ缇ゅ€硷紝鍙互鍚敤浠ｇ爜鍧?
#         plt.subplot(rows, cols, i + 1)  # 鏍规嵁鍔ㄦ€佸竷灞€缁樺埗瀛愬浘
#
#         # 鎸囧畾缁樺浘椤哄簭
#         sns.boxplot(x='Label', palette="Set2", y=feature, data=data_cleaned, order=['Healthy', 'Cancer'], showfliers=False)
#         plt.ylabel(feature, fontsize=16)
#         plt.xlabel('Label', fontsize=16)
#
#         # 杩涜 Mann-Whitney U test
#         cancer_data = data_cleaned[data_cleaned['Label'] == 'Cancer'][feature]
#         healthy_data = data_cleaned[data_cleaned['Label'] == 'Healthy'][feature]
#
#         # 鏇挎崲涓?Mann-Whitney U test
#         if len(cancer_data) > 0 and len(healthy_data) > 0:
#             u_stat, p_value = stats.mannwhitneyu(cancer_data, healthy_data, alternative='two-sided')#two-sided
#
#             # 璁剧疆鏄捐憲鎬ф爣璁?
#             if p_value < 0.0001:
#                 significance = '****'  # 鏋佹樉钁?
#             elif p_value < 0.001:
#                 significance = '***'
#             elif p_value < 0.01:
#                 significance = '**'
#             elif p_value < 0.05:
#                 significance = '*'
#             else:
#                 significance = 'ns'  # 涓嶆樉钁?
#
#             # 娣诲姞鏄捐憲鎬ф爣璁板埌鍥句笂
#             x1, x2 = 0, 1  # 绠辩嚎鍥剧殑 x 杞翠綅缃?
#             current_data = data_cleaned[feature]
#             max_data = current_data.max()
#             min_data = current_data.min()
#             y_line = max_data + 0.05 * (max_data - min_data)  # 鍦ㄦ暟鎹渶澶у€间笂鏂?%鐨勪綅缃?
#
#             # 缁樺埗妯嚎
#             plt.plot([x1, x2], [y_line, y_line], color='black', lw=1.5)
#
#             # 娣诲姞鏄捐憲鎬х鍙?
#             plt.text((x1 + x2) * 0.5, y_line + 0.06, significance, ha='center', fontsize=16)
#
#         # 璁剧疆鍒诲害瀛椾綋澶у皬
#         plt.tick_params(axis='both', labelsize=16)
#
#         # 璁剧疆瀛椾綋灞炴€?
#         font_prop = FontProperties(size=16)
#         plt.xticks(fontproperties=font_prop)
#
#     # 璋冩暣甯冨眬
#     plt.tight_layout()
#
#     # 淇濆瓨褰撳墠椤电殑鍥惧儚
#     plt.savefig(f'Figures\\boxplots_cancer_healthy_mannwhitney_page_{page+1}.pdf', dpi=300, bbox_inches='tight')
#     plt.savefig(f'Figures\\boxplots_cancer_healthy_mannwhitney_page_{page+1}.jpg', dpi=300, bbox_inches='tight')
#     plt.show()
#
# # #*******************2-2鍘婚櫎鎴栦笉鍘婚櫎绂荤兢鍊肩绾垮浘锛堟敞閲婇儴鍒嗕唬鐮佸喅瀹氬幓闄や笌鍚︼級锛堝垎骞撮緞娈?涓級*********************************
# import pandas as pd
# import seaborn as sns
# import matplotlib.pyplot as plt
# from matplotlib.font_manager import FontProperties
# from scipy.stats import mannwhitneyu
#
# # 璇诲彇 CSV 鏂囦欢
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature.csv'
# df = pd.read_csv(file_path)
#
# # 鏁版嵁棰勫鐞嗭細纭繚 'Label' 鍒楀寘鍚?'Cancer' 鍜?'Healthy' 绫诲埆
# df['Label'] = df['Label'].replace(['epithelial', 'sarcoma'], 'Cancer')
# df['Label'] = df['Label'].replace(['healthy'], 'Healthy')
# print(df['Label'].unique())
#
# # 娣诲姞骞撮緞鍒嗙粍淇℃伅
# age_bins = [15, 40, 60, 100]  # 瀹氫箟骞撮緞鍒嗙粍
# age_labels = ['<40', '40-60', '>60']  # 瀹氫箟骞撮緞鏍囩
# df['Age_group'] = pd.cut(df['Age'], bins=age_bins, labels=age_labels, right=False)
#
# # 瀹氫箟鎵€鏈夌壒寰佸垪琛?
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
# # 鍒嗛〉璁剧疆锛屾瘡椤电粯鍒?15 涓壒寰?
# features_per_page = 15
# num_pages = (len(features) + features_per_page - 1) // features_per_page  # 鎬诲叡闇€瑕佸灏戦〉
#
# # 鍒涘缓鍒嗛〉缁樺浘
# for page in range(num_pages):
#     start_idx = page * features_per_page
#     end_idx = min((page + 1) * features_per_page, len(features))
#     current_features = features[start_idx:end_idx]  # 褰撳墠椤电殑鐗瑰緛鍒楄〃
#
#     plt.figure(figsize=(24, 16))  # 璁剧疆鐢诲竷澶у皬
#
#     # 缁樺埗褰撳墠椤电殑鐗瑰緛
#     for i, feature in enumerate(current_features):
#         plt.subplot(3, 5, i + 1)  # 3琛?鍒楃殑瀛愬浘甯冨眬
#         sns.boxplot(x='Age_group', y=feature, hue='Label', data=df, palette="Set2", order=age_labels, showfliers=False)
#         plt.xlabel('Age Group', fontsize=14)
#         plt.ylabel(feature, fontsize=14)
#
#         # 娣诲姞 p-value
#         for j, age_group in enumerate(age_labels):
#             plt.plot([j, j], [df[feature].min(), df[feature].max()], color='black', lw=1.5)  # 娣诲姞妯嚎
#
#             # 绛涢€夋暟鎹?
#             healthy_data = df[(df['Label'] == 'Healthy') & (df['Age_group'] == age_group)][feature]
#             cancer_data = df[(df['Label'] == 'Cancer') & (df['Age_group'] == age_group)][feature]
#
#             if len(healthy_data) > 0 and len(cancer_data) > 0:
#                 # Mann-Whitney U 妫€楠?
#                 stat, p_value = mannwhitneyu(healthy_data, cancer_data)
#                 p_value_text = f'p-value: {p_value:.3e}'
#                 plt.text(j, df[feature].max(), p_value_text, horizontalalignment='center', verticalalignment='center',
#                          fontsize=12, color='black')
#
#         # 璁剧疆鍒诲害瀛椾綋澶у皬
#         plt.tick_params(axis='both', labelsize=16)
#
#         # 璁剧疆瀛椾綋灞炴€?
#         font_prop = FontProperties(size=16)
#         plt.xticks(fontproperties=font_prop)
#         plt.legend(title='Label', bbox_to_anchor=(1, 0.95), loc='upper right')
#
#     # 璋冩暣甯冨眬
#     plt.tight_layout()
#
#     # 淇濆瓨褰撳墠椤电殑鍥惧儚
#     plt.savefig(f'Figures\\boxplots_age_group_cancer_healthy_features_page_{page+1}.pdf', dpi=300)
#     plt.savefig(f'Figures\\boxplots_age_group_cancer_healthy_features_page_{page+1}.jpg', dpi=300)
#     plt.show()

# #*******************3-2-1鍘婚櫎鎴栦笉鍘婚櫎绂荤兢鍊肩绾垮浘锛堟敞閲婇儴鍒嗕唬鐮佸喅瀹氬幓闄や笌鍚︼級锛堝垎骞撮緞娈?涓級p-value*********************************
# import pandas as pd
# import seaborn as sns
# import matplotlib.pyplot as plt
# from scipy.stats import mannwhitneyu
#
# # 璇诲彇 CSV 鏂囦欢
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature.csv'
# df = pd.read_csv(file_path)
#
# # 鏁版嵁棰勫鐞嗭細纭繚 'Label' 鍒楀寘鍚?'Cancer' 鍜?'Healthy' 绫诲埆
# df['Label'] = df['Label'].replace(['epithelial', 'sarcoma'], 'Cancer')
# df['Label'] = df['Label'].replace(['healthy'], 'Healthy')
# print(df['Label'].unique())
#
# # 娣诲姞骞撮緞鍒嗙粍淇℃伅锛堜繚鐣?<40 鍜?>60锛?
# df['Age_group'] = pd.cut(df['Age'], bins=[0, 40, 60, 100], labels=['<40', '>40', '>60'], right=False)
# df = df[df['Age_group'].isin(['<40', '>60'])]
#
# # 瀹氫箟鎵€鏈夌壒寰佸垪琛?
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
# # # # # # 鍘婚櫎绂荤兢鍊硷紙浣跨敤 IQR 鏂规硶锛?
# for feature in features:
#     Q1 = df[feature].quantile(0.25)
#     Q3 = df[feature].quantile(0.75)
#     IQR = Q3 - Q1
#     condition = (df[feature] >= Q1 - 1.5 * IQR) & (df[feature] <= Q3 + 1.5 * IQR)
#     df = df[condition]
#
# # 鍒嗛〉璁剧疆锛屾瘡椤电粯鍒?15 涓壒寰?
# features_per_page = 15
# num_pages = (len(features) + features_per_page - 1) // features_per_page  # 鎬诲叡闇€瑕佸灏戦〉
#
# # 鍒涘缓鍒嗛〉缁樺浘
# for page in range(num_pages):
#     start_idx = page * features_per_page
#     end_idx = min((page + 1) * features_per_page, len(features))
#     current_features = features[start_idx:end_idx]  # 褰撳墠椤电殑鐗瑰緛鍒楄〃
#
#     plt.figure(figsize=(25, 15))  # 璁剧疆鐢诲竷澶у皬
#
#     # 缁樺埗褰撳墠椤电殑鐗瑰緛
#     for i, feature in enumerate(current_features):
#         plt.subplot(3, 5, i + 1)  # 3琛?鍒楃殑瀛愬浘甯冨眬
#         age_labels = ['<40', '>60']  # 鍙睍绀鸿繖涓や釜骞撮緞娈?
#         sns.boxplot(x='Age_group', y=feature, hue='Label', data=df, palette="Set2", order=age_labels, showfliers=False)
#         plt.xlabel('Age Group', fontsize=16)
#         plt.ylabel(feature, fontsize=16)
#
#         # 娣诲姞 p-value
#         for j, age_group in enumerate(age_labels):
#             plt.plot([j, j], [df[feature].min(), df[feature].max()], color='black', lw=1.5)  # 娣诲姞妯嚎
#
#             # 绛涢€夋暟鎹?
#             healthy_data = df[(df['Label'] == 'Healthy') & (df['Age_group'] == age_group)][feature]
#             cancer_data = df[(df['Label'] == 'Cancer') & (df['Age_group'] == age_group)][feature]
#
#             if len(healthy_data) > 0 and len(cancer_data) > 0:
#                 # Mann-Whitney U 妫€楠?
#                 stat, p_value = mannwhitneyu(healthy_data, cancer_data)
#                 p_value_text = f'p-value: {p_value:.3e}'
#                 plt.text(j, df[feature].max(), p_value_text, horizontalalignment='center', verticalalignment='center',
#                          fontsize=11, color='black')
#
#         # 璁剧疆鍒诲害瀛椾綋澶у皬
#         plt.tick_params(axis='both', labelsize=16)
#         plt.legend(title='Label', bbox_to_anchor=(1, 0.95), loc='upper right')
#
#     # 璋冩暣甯冨眬
#     plt.tight_layout()
#
#     # 淇濆瓨褰撳墠椤电殑鍥惧儚
#     plt.savefig(f'Figures\\boxplots_age_group2_cancer_healthy_features_page_p_value_{page+1}.pdf', dpi=300)
#     plt.savefig(f'Figures\\boxplots_age_group2_cancer_healthy_features_page_p_value_{page+1}.jpg', dpi=300)
#     plt.show()

# #*******************3-2-2鍘婚櫎鎴栦笉鍘婚櫎绂荤兢鍊肩绾垮浘锛堟敞閲婇儴鍒嗕唬鐮佸喅瀹氬幓闄や笌鍚︼級锛堝垎骞撮緞娈?涓級绗﹀彿*********************************
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from matplotlib.font_manager import FontProperties

# 璇诲彇 CSV 鏂囦欢
file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature.csv'
df = pd.read_csv(file_path)

# 鏁版嵁棰勫鐞嗭細纭繚 'Label' 鍒楀寘鍚?'Cancer' 鍜?'Healthy' 绫诲埆
df['Label'] = df['Label'].replace(['epithelial', 'sarcoma'], 'Cancer')
df['Label'] = df['Label'].replace(['healthy'], 'Healthy')
print(df['Label'].unique())

# 娣诲姞骞撮緞鍒嗙粍淇℃伅锛堜繚鐣?<40 鍜?>60锛?
df['Age_group'] = pd.cut(df['Age'], bins=[0, 40, 60, 100], labels=['<40', '>40', '>60'], right=False)
df = df[df['Age_group'].isin(['<40', '>60'])]

# 瀹氫箟鎵€鏈夌壒寰佸垪琛?
features = [
    'Neutrophils%', 'Lymphocytes%', 'Monocytes%', 'Eosinophils%', 'Basophils%',
    'NLR', 'MLR', 'ELR', 'BLR', 'T_cells%',
    'B_cells%', 'NK_cells%', 'CD4+TEMRA%',
    'CD4+Tn%', 'CD4+Tcm%', 'CD4+Ttm%', 'CD4+Tem%', 'Tregs%', 'CD4+Tm%',
    'CD4+T%', 'immature_NK_cells%', 'Mature_NK_cells%', 'B_native%',
    'B_memory%', 'CD8+T%', 'CD8+TEMRA%', 'CD8+Tn%', 'CD8+Tcm%',
    'CD8+Ttm%', 'CD8+Tem%', 'CD8+Tm%', 'CD4/CD8'
]


# # 鍘婚櫎绂荤兢鍊硷紙浣跨敤 IQR 鏂规硶锛?
for feature in features:
    Q1 = df[feature].quantile(0.25)
    Q3 = df[feature].quantile(0.75)
    IQR = Q3 - Q1
    condition = (df[feature] >= Q1 - 1.5 * IQR) & (df[feature] <= Q3 + 1.5 * IQR)
    df = df[condition]

# 鍒嗛〉璁剧疆锛屾瘡椤电粯鍒?15 涓壒寰?
features_per_page = 16
num_pages = (len(features) + features_per_page - 1) // features_per_page  # 鎬诲叡闇€瑕佸灏戦〉

# 鍒涘缓鍒嗛〉缁樺浘
for page in range(num_pages):
    start_idx = page * features_per_page
    end_idx = min((page + 1) * features_per_page, len(features))
    current_features = features[start_idx:end_idx]  # 褰撳墠椤电殑鐗瑰緛鍒楄〃

    plt.figure(figsize=(20, 16))  # 璁剧疆鐢诲竷澶у皬

    # 缁樺埗褰撳墠椤电殑鐗瑰緛
    for i, feature in enumerate(current_features):
        plt.subplot(4, 4, i + 1)  # 3琛?鍒楃殑瀛愬浘甯冨眬
        age_labels = ['<40', '>60']  # 鍙睍绀鸿繖涓や釜骞撮緞娈?
        sns.boxplot(x='Age_group', y=feature, hue='Label', data=df, palette="Set2", order=age_labels,hue_order=['Healthy', 'Cancer'], showfliers=False)
        plt.xlabel('Age Group', fontsize=16)
        plt.ylabel(feature, fontsize=16)

        # 鑾峰彇褰撳墠鐗瑰緛鏁版嵁鑼冨洿
        current_data = df[feature]
        max_data = current_data.max()
        min_data = current_data.min()
        y_line = max_data + 0.05 * (max_data - min_data)  # 鍦ㄦ暟鎹渶澶у€间笂鏂?%鐨勪綅缃?

        # 娣诲姞鏄捐憲鎬х鍙?
        for j, age_group in enumerate(age_labels):
            df_age_group = df[df['Age_group'] == age_group]
            healthy_data = df_age_group[df_age_group['Label'] == 'Healthy'][feature]
            cancer_data = df_age_group[df_age_group['Label'] == 'Cancer'][feature]

            if len(healthy_data) > 0 and len(cancer_data) > 0:
                # Mann-Whitney U 妫€楠?
                stat, p_value = mannwhitneyu(healthy_data, cancer_data)
                # 纭畾鏄捐憲鎬х鍙?
                if p_value < 0.0001:
                    significance = '****'
                elif p_value < 0.001:
                    significance = '***'
                elif p_value < 0.01:
                    significance = '**'
                elif p_value < 0.05:
                    significance = '*'
                else:
                    significance = 'ns'

                # 缁樺埗妯嚎
                plt.plot([j - 0.2, j + 0.2], [y_line, y_line], color='black', lw=1.5)

                # 缁樺埗鏄捐憲鎬х鍙?
                plt.text(j, y_line, significance, horizontalalignment='center', verticalalignment='bottom',
                         fontsize=16, color='black')

        # 璁剧疆鍒诲害瀛椾綋澶у皬
        plt.tick_params(axis='both', labelsize=16)
        plt.legend(title='Label', loc='lower left')#, bbox_to_anchor=(1, 0.95)

        plt.margins(y=0.1)  # 澧炲姞y杞翠笂涓?0%鐨勮竟璺濓紝闃叉绗﹀彿琚鍓?

    # 璋冩暣甯冨眬
    plt.tight_layout()

    # 淇濆瓨褰撳墠椤电殑鍥惧儚
    plt.savefig(f'Figures\\boxplots_age_group2_cancer_healthy_features_page_sign_{page+1}.pdf', dpi=300)
    plt.savefig(f'Figures\\boxplots_age_group2_cancer_healthy_features_page_sign_{page+1}.jpg', dpi=300)
    plt.show()


# #38鐗瑰緛15+15+8
# import pandas as pd
# import seaborn as sns
# import matplotlib.pyplot as plt
# from scipy.stats import mannwhitneyu
# from matplotlib.font_manager import FontProperties
#
# # 璇诲彇 CSV 鏂囦欢
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature.csv'
# df = pd.read_csv(file_path)
#
# # 鏁版嵁棰勫鐞嗭細纭繚 'Label' 鍒楀寘鍚?'Cancer' 鍜?'Healthy' 绫诲埆
# df['Label'] = df['Label'].replace(['epithelial', 'sarcoma'], 'Cancer')
# df['Label'] = df['Label'].replace(['healthy'], 'Healthy')
# print(df['Label'].unique())
#
# # 娣诲姞骞撮緞鍒嗙粍淇℃伅锛堜繚鐣?<40 鍜?>60锛?
# df['Age_group'] = pd.cut(df['Age'], bins=[0, 40, 60, 100], labels=['<40', '>40', '>60'], right=False)
# df = df[df['Age_group'].isin(['<40', '>60'])]
#
# # 瀹氫箟鎵€鏈夌壒寰佸垪琛?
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
# # 鍘婚櫎绂荤兢鍊硷紙浣跨敤 IQR 鏂规硶锛?
# for feature in features:
#     Q1 = df[feature].quantile(0.25)
#     Q3 = df[feature].quantile(0.75)
#     IQR = Q3 - Q1
#     condition = (df[feature] >= Q1 - 1.5 * IQR) & (df[feature] <= Q3 + 1.5 * IQR)
#     df = df[condition]
#
# # 鍒嗛〉璁剧疆锛屾瘡椤电粯鍒?15 涓壒寰?
# features_per_page = 15
# num_pages = (len(features) + features_per_page - 1) // features_per_page  # 鎬诲叡闇€瑕佸灏戦〉
#
# # 瀹氫箟姣忛〉鐨勫竷灞€
# layouts = {
#     15: (3, 5),    # 15 涓壒寰侊細3琛?鍒?
#     8: (2, 4)      # 8 涓壒寰侊細2琛?鍒?
# }
#
# # 鍒涘缓鍒嗛〉缁樺浘
# for page in range(num_pages):
#     start_idx = page * features_per_page
#     end_idx = min((page + 1) * features_per_page, len(features))
#     current_features = features[start_idx:end_idx]  # 褰撳墠椤电殑鐗瑰緛鍒楄〃
#
#     # 鍔ㄦ€佺‘瀹氬竷灞€
#     num_current = len(current_features)
#     if num_current in layouts:
#         rows, cols = layouts[num_current]
#     else:
#         # 濡傛灉鐗瑰緛鏁扮洰涓嶅湪棰勫畾涔夊竷灞€涓紝鍔ㄦ€佽绠楀竷灞€
#         rows = (num_current + 3) // 4  # 纭繚鑷冲皯鏈?鍒?
#         cols = 4
#
#     plt.figure(figsize=(24, 16))  # 璁剧疆鐢诲竷澶у皬
#
#     # 缁樺埗褰撳墠椤电殑鐗瑰緛
#     for i, feature in enumerate(current_features):
#         plt.subplot(rows, cols, i + 1)  # 鏍规嵁鍔ㄦ€佸竷灞€缁樺埗瀛愬浘
#         age_labels = ['<40', '>60']  # 鍙睍绀鸿繖涓や釜骞撮緞娈?
#         sns.boxplot(x='Age_group', y=feature, hue='Label', data=df, palette="Set2", order=age_labels, showfliers=False)
#         plt.xlabel('Age Group', fontsize=16)
#         plt.ylabel(feature, fontsize=16)
#
#         # 鑾峰彇褰撳墠鐗瑰緛鏁版嵁鑼冨洿
#         current_data = df[feature]
#         max_data = current_data.max()
#         min_data = current_data.min()
#         y_line = max_data + 0.05 * (max_data - min_data)  # 鍦ㄦ暟鎹渶澶у€间笂鏂?%鐨勪綅缃?
#
#         # 娣诲姞鏄捐憲鎬х鍙?
#         for j, age_group in enumerate(age_labels):
#             df_age_group = df[df['Age_group'] == age_group]
#             healthy_data = df_age_group[df_age_group['Label'] == 'Healthy'][feature]
#             cancer_data = df_age_group[df_age_group['Label'] == 'Cancer'][feature]
#
#             if len(healthy_data) > 0 and len(cancer_data) > 0:
#                 # Mann-Whitney U 妫€楠?
#                 stat, p_value = mannwhitneyu(healthy_data, cancer_data,alternative='two-sided')
#                 # 纭畾鏄捐憲鎬х鍙?
#                 if p_value < 0.0001:
#                     significance = '****'
#                 elif p_value < 0.001:
#                     significance = '***'
#                 elif p_value < 0.01:
#                     significance = '**'
#                 elif p_value < 0.05:
#                     significance = '*'
#                 else:
#                     significance = 'ns'
#
#                 # 缁樺埗妯嚎
#                 plt.plot([j - 0.2, j + 0.2], [y_line, y_line], color='black', lw=1.5)
#
#                 # 缁樺埗鏄捐憲鎬х鍙?
#                 plt.text(j, y_line, significance, horizontalalignment='center', verticalalignment='bottom',
#                          fontsize=11, color='black')
#
#         # 璁剧疆鍒诲害瀛椾綋澶у皬
#         plt.tick_params(axis='both', labelsize=16)
#         plt.legend(title='Label', loc='lower left')
#
#         plt.margins(y=0.1)  # 澧炲姞y杞翠笂涓嬭竟璺濓紝闃叉绗﹀彿琚鍓?
#
#     # 璋冩暣甯冨眬
#     plt.tight_layout()
#
#     # 淇濆瓨褰撳墠椤电殑鍥惧儚
#     plt.savefig(f'Figures\\boxplots_age_group2_cancer_healthy_features_page_sign_{page+1}.pdf', dpi=300, bbox_inches='tight')
#     plt.savefig(f'Figures\\boxplots_age_group2_cancer_healthy_features_page_sign_{page+1}.jpg', dpi=300, bbox_inches='tight')
#     plt.show()


# ##*******************************4-2.鍋ュ悍浜虹殑鍒嗗勾榫勭粍宸紓鎬у垎鏋?************************************
# import pandas as pd
# import seaborn as sns
# import matplotlib.pyplot as plt
# from scipy.stats import mannwhitneyu
# from matplotlib.font_manager import FontProperties
#
# # 璇诲彇 CSV 鏂囦欢
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature.csv'
# df = pd.read_csv(file_path)
#
# # 鏁版嵁棰勫鐞嗭細纭繚 'Label' 鍒楀寘鍚?'Cancer' 鍜?'Healthy' 绫诲埆
# df['Label'] = df['Label'].replace(['epithelial', 'sarcoma'], 'Cancer')
# df['Label'] = df['Label'].replace(['healthy'], 'Healthy')
# print(df['Label'].unique())
#
# # 杩囨护鍑哄仴搴蜂汉鏁版嵁
# healthy_df = df[df['Label'] == 'Healthy'].copy()
#
# # 绛涢€夊嚭骞撮緞灏忎簬40鍜屽ぇ浜?0鐨勬暟鎹?
# healthy_df = healthy_df[(healthy_df['Age'] < 40) | (healthy_df['Age'] > 60)]
#
# # 娣诲姞骞撮緞鍒嗙粍淇℃伅
# healthy_df['Age_group'] = pd.cut(healthy_df['Age'], bins=[0, 40, 60, 100], labels=['<40', '>40', '>60'], right=False)
# healthy_df = healthy_df[healthy_df['Age_group'].isin(['<40', '>60'])]
#
# # 瀹氫箟鎵€鏈夌壒寰佸垪琛?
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
# # 鍒嗛〉璁剧疆锛屾瘡椤电粯鍒?15 涓壒寰?
# features_per_page = 15
# num_pages = (len(features) + features_per_page - 1) // features_per_page  # 鎬诲叡闇€瑕佸灏戦〉
#
# # 鍒涘缓鍒嗛〉缁樺浘
# for page in range(num_pages):
#     start_idx = page * features_per_page
#     end_idx = min((page + 1) * features_per_page, len(features))
#     current_features = features[start_idx:end_idx]  # 褰撳墠椤电殑鐗瑰緛鍒楄〃
#
#     plt.figure(figsize=(24, 16))  # 璁剧疆鐢诲竷澶у皬
#
#     # 缁樺埗褰撳墠椤电殑鐗瑰緛
#     for i, feature in enumerate(current_features):
#         plt.subplot(3, 5, i + 1)  # 3琛?鍒楃殑瀛愬浘甯冨眬
#         age_labels = ['<40', '>60']  # 鍙睍绀鸿繖涓や釜骞撮緞娈?
#         sns.boxplot(x='Age_group', y=feature, data=healthy_df, palette="Set2", order=age_labels, showfliers=False)
#         plt.xlabel('Age Group', fontsize=16)
#         plt.ylabel(feature, fontsize=16)
#
#         # 娣诲姞 p-value
#         group1 = healthy_df[healthy_df['Age_group'] == '<40'][feature]
#         group2 = healthy_df[healthy_df['Age_group'] == '>60'][feature]
#
#         if len(group1) > 0 and len(group2) > 0:
#             # Mann-Whitney U 妫€楠?
#             stat, p_value = mannwhitneyu(group1, group2)
#             p_value_text = f'p-value: {p_value:.3e}'
#             plt.text(0.5, plt.ylim()[1] * 1.03, p_value_text, horizontalalignment='center', verticalalignment='center',
#                      fontsize=16, color='black')
#
#         # 璁剧疆鍒诲害瀛椾綋澶у皬
#         plt.tick_params(axis='both', labelsize=16)
#
#         # 璁剧疆瀛椾綋灞炴€?
#         font_prop = FontProperties(size=16)
#         plt.xticks(fontproperties=font_prop)
#
#     # 璋冩暣甯冨眬
#     plt.tight_layout()
#
#     # 淇濆瓨褰撳墠椤电殑鍥惧儚
#     plt.savefig(f'Figures\\boxplots_healthy_over60_under40_page_{page+1}.pdf', dpi=300)
#     plt.savefig(f'Figures\\boxplots_healthy_over60_under40_page_{page+1}.jpg', dpi=300)
#     plt.show()





































# # #*******************1-1鍘婚櫎鎴栦笉鍘婚櫎绂荤兢鍊肩绾垮浘锛堟敞閲婇儴鍒嗕唬鐮佸喅瀹氬幓闄や笌鍚︼級锛堜笉鍒嗗勾榫勬锛?********************************
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from scipy import stats
# from matplotlib.font_manager import FontProperties
#
# # 璇诲彇CSV鏂囦欢
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature.csv'
# data = pd.read_csv(file_path)
#
# # 瀹氫箟瑕佺粯鍒剁殑鐗瑰緛鍒?
# features = ["Eosinophils", "Neutrophils", "Basophils", "B_cells", "Monocytes", "NK_cells", "T_cells", "CD4+TEMRA",
#             "CD4+Tn", "CD4+Tcm", "CD4+Ttm", "CD4+Tem", "Tregs", "CD4+Tm", "CD4+T"]
#
# # # # # 鍘婚櫎绂荤兢鍊硷紙浣跨敤 IQR 鏂规硶锛?
# # for feature in features:
# #     Q1 = data[feature].quantile(0.25)
# #     Q3 = data[feature].quantile(0.75)
# #     IQR = Q3 - Q1
# #     condition = (data[feature] >= Q1 - 1.5 * IQR) & (data[feature] <= Q3 + 1.5 * IQR)
# #     data = data[condition]
# # 鍒涘缓涓€涓粯鍥?
# plt.figure(figsize=(24, 16))
#
# # 寰幆缁樺埗姣忎釜鐗瑰緛鐨勭绾垮浘
# for i, feature in enumerate(features):
#     data_cleaned = data
#     plt.subplot(3, 5, i + 1)  # 3琛?鍒楃殑瀛愬浘
#
#     # 鎸囧畾缁樺浘椤哄簭
#     sns.boxplot(x='Label', palette="Set2", y=feature, data=data_cleaned, order=['Cancer', 'Healthy'], showfliers=False)
#     plt.ylabel(feature, fontsize=16)
#     plt.xlabel('Label', fontsize=16)
#
#     # 杩涜 Mann-Whitney U test
#     cancer_data = data_cleaned[data_cleaned['Label'] == 'Cancer'][feature]
#     healthy_data = data_cleaned[data_cleaned['Label'] == 'Healthy'][feature]
#
#     # 鏇挎崲涓?Mann-Whitney U test
#     u_stat, p_value = stats.mannwhitneyu(cancer_data, healthy_data, alternative='two-sided')
#
#     # 璁剧疆鏄捐憲鎬ф爣璁?
#     if p_value < 0.0001:
#         significance = '****'  # 鏋佹樉钁?
#     elif p_value < 0.001:
#         significance = '***'
#     elif p_value < 0.01:
#         significance = '**'
#     elif p_value < 0.05:
#         significance = '*'
#     else:
#         significance = 'ns'  # 涓嶆樉钁?
#
#     # 娣诲姞鏄捐憲鎬ф爣璁板埌鍥句笂
#     x1, x2 = 0, 1  # 绠辩嚎鍥剧殑 x 杞翠綅缃?
#     y = max(cancer_data.max(), healthy_data.max()) + 0.05 * (
#             max(cancer_data.max(), healthy_data.max()) - min(cancer_data.min(), healthy_data.min()))
#     plt.plot([x1, x1, x2, x2], [y, y + 0.05, y + 0.05, y], color='black')
#     plt.text((x1 + x2) * 0.5, y + 0.06, significance, ha='center', va='bottom', fontsize=16)
#
#     # 璁剧疆鍒诲害瀛椾綋澶у皬
#     plt.tick_params(axis='both', labelsize=16)
#
#     # 璁剧疆瀛椾綋灞炴€?
#     font_prop = FontProperties(size=16)
#     plt.xticks(fontproperties=font_prop)
#
# # 璋冩暣甯冨眬
# plt.tight_layout()
#
# # 淇濆瓨鍥惧舰涓烘枃浠?
# plt.savefig(
#     'Figures\\boxplots_cancer_healthy_mannwhitney.pdf',
#     dpi=300)
# plt.savefig(
#     'Figures\\boxplots_cancer_healthy_mannwhitney.jpg',
#     dpi=300)
# plt.show()
#
# # #*******************2-1鍘婚櫎鎴栦笉鍘婚櫎绂荤兢鍊肩绾垮浘锛堟敞閲婇儴鍒嗕唬鐮佸喅瀹氬幓闄や笌鍚︼級锛堝垎骞撮緞娈?涓級*********************************
#
# import pandas as pd
# import seaborn as sns
# import matplotlib.pyplot as plt
# from scipy.stats import mannwhitneyu
#
# # 璇诲彇 CSV 鏂囦欢
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature.csv'
# df = pd.read_csv(file_path)
#
# # 鏁版嵁棰勫鐞嗭細纭繚 'Label' 鍒楀寘鍚?'Cancer' 鍜?'Healthy' 绫诲埆
# df['Label'] = df['Label'].replace(['epithelial', 'sarcoma'], 'Cancer')
# df['Label'] = df['Label'].replace(['healthy'], 'Healthy')
# print(df['Label'].unique())
#
# # 娣诲姞骞撮緞鍒嗙粍淇℃伅
# age_bins = [15, 40, 60, 100]  # 瀹氫箟骞撮緞鍒嗙粍
# age_labels = ['<40', '40-60', '>60']  # 瀹氫箟骞撮緞鏍囩
# df['Age_group'] = pd.cut(df['Age'], bins=age_bins, labels=age_labels, right=False)
#
# # 瀹氫箟瑕佺粯鍒剁殑鐗瑰緛鍒?
# features = ["Eosinophils", "Neutrophils", "Basophils", "B_cells", "Monocytes", "NK_cells", "T_cells", "CD4+TEMRA",
#             "CD4+Tn", "CD4+Tcm", "CD4+Ttm", "CD4+Tem", "Tregs", "CD4+Tm", "CD4+T"]
#
# # 鍒涘缓涓€涓粯鍥?
# plt.figure(figsize=(24, 16))
#
# # 寰幆缁樺埗姣忎釜鐗瑰緛鐨勭绾垮浘
# for i, feature in enumerate(features):
#     plt.subplot(3, 5, i + 1)  # 3琛?鍒楃殑瀛愬浘
#     sns.boxplot(x='Age_group', y=feature, hue='Label', data=df, palette="Set2", order=age_labels, showfliers=False)
#     plt.xlabel('Age Group', fontsize=14)
#     plt.ylabel(feature, fontsize=14)
#
#     # 娣诲姞 p-value
#     for j, age_group in enumerate(age_labels):
#         plt.plot([j, j], [df[feature].min(), df[feature].max()], color='black', lw=1.5)  # 璋冩暣妯嚎鑼冨洿
#
#         # 绛涢€夋暟鎹?
#         healthy_data = df[(df['Label'] == 'Healthy') & (df['Age_group'] == age_group)][feature]
#         cancer_data = df[(df['Label'] == 'Cancer') & (df['Age_group'] == age_group)][feature]
#
#         if len(healthy_data) > 0 and len(cancer_data) > 0:
#             # Mann-Whitney U 妫€楠?
#             stat, p_value = mannwhitneyu(healthy_data, cancer_data)
#             # 鏄剧ず鎵€鏈?p-value
#             p_value_text = f'p-value: {p_value:.3e}'
#             plt.text(j, df[feature].max(), p_value_text, horizontalalignment='center', verticalalignment='center',
#                      fontsize=12, color='black')
#     # 璁剧疆鍒诲害瀛椾綋澶у皬
#     plt.tick_params(axis='both', labelsize=16)
#
#     # 璁剧疆瀛椾綋灞炴€?
#     font_prop = FontProperties(size=16)
#     plt.xticks(fontproperties=font_prop)
#
#     #plt.legend(title='Label', loc='upper right')
#     plt.legend(title='Label', bbox_to_anchor=(1, 0.95), loc='upper right')
#
# # 璋冩暣甯冨眬
# plt.tight_layout()
#
# # 淇濆瓨鍥惧儚骞舵樉绀?
# plt.savefig('Figures\\boxplots_age_group_cancer_healthy_features.pdf', dpi=300)
# plt.savefig('Figures\\boxplots_age_group_cancer_healthy_features.jpg', dpi=300)
# plt.show()
#
# # #*******************3-1鍘婚櫎鎴栦笉鍘婚櫎绂荤兢鍊肩绾垮浘锛堟敞閲婇儴鍒嗕唬鐮佸喅瀹氬幓闄や笌鍚︼級锛堝垎骞撮緞娈?涓級*********************************
# import pandas as pd
# import seaborn as sns
# import matplotlib.pyplot as plt
# from scipy.stats import mannwhitneyu
#
# # 璇诲彇 CSV 鏂囦欢
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature.csv'
# df = pd.read_csv(file_path)
#
# # 鏁版嵁棰勫鐞嗭細纭繚 'Label' 鍒楀寘鍚?'Cancer' 鍜?'Healthy' 绫诲埆
# df['Label'] = df['Label'].replace(['epithelial', 'sarcoma'], 'Cancer')
# df['Label'] = df['Label'].replace(['healthy'], 'Healthy')
# print(df['Label'].unique())
#
# # 娣诲姞骞撮緞鍒嗙粍淇℃伅锛堜繚鐣?<40 鍜?>60锛?
# df['Age_group'] = pd.cut(df['Age'], bins=[0, 40, 60, 100], labels=['<40', '>40', '>60'], right=False)
# df = df[df['Age_group'].isin(['<40', '>60'])]
#
# # 瀹氫箟瑕佺粯鍒剁殑鐗瑰緛鍒?
# features = ["Eosinophils", "Neutrophils", "Basophils", "B_cells", "Monocytes", "NK_cells", "T_cells", "CD4+TEMRA",
#             "CD4+Tn", "CD4+Tcm", "CD4+Ttm", "CD4+Tem", "Tregs", "CD4+Tm", "CD4+T"]
#
# # 鍒涘缓涓€涓粯鍥?
# plt.figure(figsize=(24, 16))
#
# # 寰幆缁樺埗姣忎釜鐗瑰緛鐨勭绾垮浘
# for i, feature in enumerate(features):
#     plt.subplot(3, 5, i + 1)  # 3琛?鍒楃殑瀛愬浘
#     age_labels = ['<40', '>60']  # 鍙睍绀鸿繖涓や釜骞撮緞娈?
#     sns.boxplot(x='Age_group', y=feature, hue='Label', data=df, palette="Set2", order=age_labels, showfliers=False)
#     plt.xlabel('Age Group', fontsize=14)
#     plt.ylabel(feature, fontsize=14)
#
#     # 娣诲姞 p-value
#     for j, age_group in enumerate(age_labels):
#         plt.plot([j, j], [df[feature].min(), df[feature].max()], color='black', lw=1.5)  # 璋冩暣妯嚎鑼冨洿
#
#         # 绛涢€夋暟鎹?
#         healthy_data = df[(df['Label'] == 'Healthy') & (df['Age_group'] == age_group)][feature]
#         cancer_data = df[(df['Label'] == 'Cancer') & (df['Age_group'] == age_group)][feature]
#
#         if len(healthy_data) > 0 and len(cancer_data) > 0:
#             # Mann-Whitney U 妫€楠?
#             stat, p_value = mannwhitneyu(healthy_data, cancer_data)
#             # 鏄剧ず鎵€鏈?p-value
#             p_value_text = f'p-value: {p_value:.3e}'
#             plt.text(j, df[feature].max(), p_value_text, horizontalalignment='center', verticalalignment='center',
#                      fontsize=12, color='black')
#
#     #plt.legend(title='Label', loc='upper right')
#     plt.legend(title='Label', bbox_to_anchor=(1, 0.95), loc='upper right')
#     # 璁剧疆鍒诲害瀛椾綋澶у皬
#     plt.tick_params(axis='both', labelsize=16)
#
#     # 璁剧疆瀛椾綋灞炴€?
#     font_prop = FontProperties(size=16)
#     plt.xticks(fontproperties=font_prop)
# # 璋冩暣甯冨眬
# plt.tight_layout()
#
# # 淇濆瓨鍥惧儚骞舵樉绀?
# plt.savefig('Figures\\boxplots_age_group_cancer_healthy_features_under40_over60.pdf', dpi=300)
# plt.savefig('Figures\\boxplots_age_group_cancer_healthy_features_under40_over60.jpg', dpi=300)
# plt.show()
#
# ##*******************************4-1.鍋ュ悍浜虹殑鍒嗗勾榫勭粍宸紓鎬у垎鏋?************************************
# import pandas as pd
# import seaborn as sns
# import matplotlib.pyplot as plt
# from scipy.stats import mannwhitneyu
#
# # 璇诲彇 CSV 鏂囦欢
# file_path = r'Data Analysis\1.Correlation_difference_analysis\CP10_CP8_CP26_CP22_CP24_38feature.csv'
# df = pd.read_csv(file_path)
#
# # 鏁版嵁棰勫鐞嗭細纭繚 'Label' 鍒楀寘鍚?'Cancer' 鍜?'Healthy' 绫诲埆
# df['Label'] = df['Label'].replace(['epithelial', 'sarcoma'], 'Cancer')
# df['Label'] = df['Label'].replace(['healthy'], 'Healthy')
# print(df['Label'].unique())
#
# # 杩囨护鍑哄仴搴蜂汉鏁版嵁
# healthy_df = df[df['Label'] == 'Healthy'].copy()
#
# # 绛涢€夊嚭骞撮緞灏忎簬40鍜屽ぇ浜?0鐨勬暟鎹?
# healthy_df = healthy_df[(healthy_df['Age'] < 40) | (healthy_df['Age'] > 60)]
#
# # 娣诲姞骞撮緞鍒嗙粍淇℃伅
# healthy_df['Age_group'] = pd.cut(healthy_df['Age'], bins=[0, 40, 60, 100], labels=['<40', '>40', '>60'], right=False)
# healthy_df = healthy_df[healthy_df['Age_group'].isin(['<40', '>60'])]
#
# # 瀹氫箟瑕佺粯鍒剁殑鐗瑰緛鍒?
# features = ["Eosinophils", "Neutrophils", "Basophils", "B_cells", "Monocytes", "NK_cells", "T_cells", "CD4+TEMRA",
#             "CD4+Tn", "CD4+Tcm", "CD4+Ttm", "CD4+Tem", "Tregs", "CD4+Tm", "CD4+T"]
#
# # 鍒涘缓涓€涓粯鍥?
# plt.figure(figsize=(24, 16))
#
# # 寰幆缁樺埗姣忎釜鐗瑰緛鐨勭绾垮浘
# for i, feature in enumerate(features):
#     plt.subplot(3, 5, i + 1)  # 3琛?鍒楃殑瀛愬浘
#     age_labels = ['<40', '>60']  # 鍙睍绀鸿繖涓や釜骞撮緞娈?
#     sns.boxplot(x='Age_group', y=feature, data=healthy_df, palette="Set2", order=age_labels, showfliers=False)
#     plt.xlabel('Age Group', fontsize=16)
#     plt.ylabel(feature, fontsize=16)
#
#     # 娣诲姞 p-value
#     group1 = healthy_df[healthy_df['Age_group'] == '<40'][feature]
#     group2 = healthy_df[healthy_df['Age_group'] == '>60'][feature]
#
#     if len(group1) > 0 and len(group2) > 0:
#         stat, p_value = mannwhitneyu(group1, group2)
#         # 鏄剧ず鎵€鏈?p-value
#         p_value_text = f'p-value: {p_value:.3e}'
#         plt.text(0.5, plt.ylim()[1] * 1.03, p_value_text, horizontalalignment='center', verticalalignment='center',
#                  fontsize=16, color='black')
#     # 璁剧疆鍒诲害瀛椾綋澶у皬
#     plt.tick_params(axis='both', labelsize=16)
#
#     # 璁剧疆瀛椾綋灞炴€?
#     font_prop = FontProperties(size=16)
#     plt.xticks(fontproperties=font_prop)
# # 璋冩暣甯冨眬
# plt.tight_layout()
#
# # 淇濆瓨鍥惧儚骞舵樉绀?
# plt.savefig('Figures\\boxplots_healthy_over60_under40.pdf', dpi=300)
# plt.savefig('Figures\\boxplots_healthy_over60_under40.jpg', dpi=300)
# plt.show()

