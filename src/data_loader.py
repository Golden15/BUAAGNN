"""
负责加载和预处理Excel数据
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data(file_path, input_columns, output_columns):
    """
    从Excel文件中加载数据，并提取输入和输出变量。
    :param file_path: Excel文件路径
    :param input_columns: 输入变量的列索引列表
    :param output_columns: 输出变量的列索引列表
    :return: 包含输入和输出数据的字典，每个字典包含数据和列名
    """
    # 加载Excel文件
    data = pd.read_excel(file_path)

    # 获取列名
    column_names = data.columns.tolist()

    # 提取输入和输出变量
    X = data.iloc[:, input_columns].values  # 使用 .values 获取数据本身，不包含表头
    y = data.iloc[:, output_columns].values  # 使用 .values 获取数据本身，不包含表头

    # 标准化处理
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    X_std = scaler_x.fit_transform(X)
    y_std = scaler_y.fit_transform(y)

    # 创建输入和输出数据的字典
    input_data = {
        "data": X,                  # 原始数据
        "data_std": X_std,          # 标准化后的数据
        "scaler_x": scaler_x,       # 标准化算子
        "column_names": [column_names[i] for i in input_columns]
    }
    output_data = {
        "data": y,
        "data_std": y_std,
        "scaler_y": scaler_y,
        "column_names": [column_names[i] for i in output_columns]
    }

    return {"input": input_data, "output": output_data}