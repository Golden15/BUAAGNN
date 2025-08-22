"""
负责数据的预处理，包括标准化、归一化等操作
"""
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

class DataProcessor:
    """
    数据处理类，负责数据的预处理操作
    """
    
    @staticmethod
    def standardize(data):
        """
        对数据进行标准化处理
        :param data: 输入数据
        :return: 标准化后的数据和标准化器
        """
        scaler = StandardScaler()
        data_std = scaler.fit_transform(data)
        return data_std, scaler
    
    @staticmethod
    def normalize(data):
        """
        对数据进行归一化处理
        :param data: 输入数据
        :return: 归一化后的数据和归一化器
        """
        scaler = MinMaxScaler()
        data_norm = scaler.fit_transform(data)
        return data_norm, scaler
    
    @staticmethod
    def inverse_transform(data, scaler):
        """
        将标准化/归一化后的数据转换回原始尺度
        :param data: 标准化/归一化后的数据
        :param scaler: 标准化/归一化器
        :return: 原始尺度的数据
        """
        return scaler.inverse_transform(data) 