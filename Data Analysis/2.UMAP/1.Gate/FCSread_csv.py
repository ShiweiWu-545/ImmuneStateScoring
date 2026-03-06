#!/usr/bin/env python
# encoding: utf-8

"""
@version: 3.5.2
@author: beibei zhang
@license: Apache Licence 
@contact: 695193839@qq.com
@site: http://www.baidu.com
@software: PyCharm
@file: downsample.py
@time: 2024/9/10 19:37
"""
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_dir)
import fcsparser
import pandas as pd

# 指定文件夹路径
base_dir = current_dir
# folder path
folder_path = os.path.join(base_dir, 'Healthy', 'CBC')

# 获取文件夹下所有文件的路径
file_paths = [os.path.join(folder_path, filename) for filename in os.listdir(folder_path) if filename.endswith('.fcs')]

# 准备一个空的DataFrame来存储所有数据
# 准备一个空的DataFrame来存储所有数据
all_data = pd.DataFrame()


# 循环处理每个FCS文件
for path in file_paths:
    print(f"Processing file: {path}")
    # 解析FCS文件的元数据和数据
    meta, data = fcsparser.parse(path, meta_data_only=False, reformat_meta=True)

    # 提取文件名中的label
    filename = os.path.basename(path)  # 获取文件名（不带路径）
    filename_without_ext = os.path.splitext(filename)[0]  # 去掉文件扩展名 [.fcs]
    # 假设label是文件名中最后一个下划线之后的部分
    parts = filename_without_ext.rsplit('_', 1)  # 从右边开始分割一次
    label = parts[-1] if len(parts) > 1 else filename_without_ext  # 如果没有下划线则使用整个文件名

    # 将label作为新列添加到数据中
    data['label'] = label

    # 将当前文件的数据添加到总数据集中
    all_data = pd.concat([all_data, data])

# 保存所有数据到CSV文件
output_dir = os.path.join(base_dir, 'Data', '0')
os.makedirs(output_dir, exist_ok=True)
csv_filename = 'DBG788_CP10.csv'
csv_path = os.path.join(output_dir, csv_filename)
all_data.to_csv(csv_path, index=False)
print(f"All data saved to {csv_path}")





#*************************************2.Cancer*********************************
import os
import fcsparser
import pandas as pd

# 指定文件夹路径
# folder path
folder_path = os.path.join(base_dir, 'Cancer', 'CBC')

# 获取文件夹下所有文件的路径
file_paths = [os.path.join(folder_path, filename) for filename in os.listdir(folder_path) if filename.endswith('.fcs')]

# 准备一个空的DataFrame来存储所有数据
# 准备一个空的DataFrame来存储所有数据
all_data = pd.DataFrame()


# 循环处理每个FCS文件
for path in file_paths:
    print(f"Processing file: {path}")
    # 解析FCS文件的元数据和数据
    meta, data = fcsparser.parse(path, meta_data_only=False, reformat_meta=True)

    # 提取文件名中的label
    filename = os.path.basename(path)  # 获取文件名（不带路径）
    filename_without_ext = os.path.splitext(filename)[0]  # 去掉文件扩展名 [.fcs]
    # 假设label是文件名中最后一个下划线之后的部分
    parts = filename_without_ext.rsplit('_', 1)  # 从右边开始分割一次
    label = parts[-1] if len(parts) > 1 else filename_without_ext  # 如果没有下划线则使用整个文件名

    # 将label作为新列添加到数据中
    data['label'] = label

    # 将当前文件的数据添加到总数据集中
    all_data = pd.concat([all_data, data])

# 保存所有数据到CSV文件
output_dir = os.path.join(base_dir, 'Data', '1')
os.makedirs(output_dir, exist_ok=True)
csv_filename = 'DBG463_CP10.csv'
csv_path = os.path.join(output_dir, csv_filename)
all_data.to_csv(csv_path, index=False)
print(f"All data saved to {csv_path}")
