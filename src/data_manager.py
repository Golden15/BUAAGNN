"""
数据管理器，统一管理数据的加载、处理和增强
"""
import pandas as pd
import numpy as np
from data_loader import load_and_preprocess_data
from data_processor import DataProcessor
from data_augmentation import data_augmentation, add_noise, random_scaling, random_shift, mixup

class DataManager:
    """
    数据管理器类，负责统一管理数据的加载、处理和增强
    """
    
    def __init__(self):
        """
        初始化数据管理器
        """
        self.data = None
        self.input_data = None
        self.output_data = None
        self.augmented_input_data = None
        self.augmented_output_data = None
        self.input_columns = []
        self.output_columns = []
        self.file_path = None
    
    def load_data(self, file_path, input_columns, output_columns):
        """
        加载数据
        :param file_path: 数据文件路径
        :param input_columns: 输入列索引
        :param output_columns: 输出列索引
        :return: 加载的数据
        """
        self.file_path = file_path
        self.input_columns = input_columns
        self.output_columns = output_columns
        
        self.data = load_and_preprocess_data(file_path, input_columns, output_columns)
        self.input_data = self.data["input"]
        self.output_data = self.data["output"]
        
        return self.data
    
    def augment_data(self, methods=None, num_augments=5):
        """
        增强数据
        :param methods: 增强方法列表，默认为None，使用所有方法
        :param num_augments: 每种方法生成的新样本数量
        :return: 增强后的输入和输出数据
        """
        if methods is None:
            methods = [add_noise, random_scaling, random_shift, mixup]
        
        if self.input_data is None or self.output_data is None:
            raise ValueError("请先加载数据")
        
        self.augmented_input_data, self.augmented_output_data = data_augmentation(
            self.input_data["data"], 
            self.output_data["data"], 
            methods, 
            num_augments
        )
        
        return self.augmented_input_data, self.augmented_output_data
    
    def get_original_data(self):
        """
        获取原始数据
        :return: 原始输入和输出数据
        """
        if self.input_data is None or self.output_data is None:
            raise ValueError("请先加载数据")
        
        return self.input_data["data"], self.output_data["data"]
    
    def get_standardized_data(self):
        """
        获取标准化后的数据
        :return: 标准化后的输入和输出数据，以及对应的标准化器
        """
        if self.input_data is None or self.output_data is None:
            raise ValueError("请先加载数据")
        
        return (
            self.input_data["data_std"], 
            self.output_data["data_std"], 
            self.input_data["scaler_x"], 
            self.output_data["scaler_y"]
        )
    
    def get_augmented_data(self):
        """
        获取增强后的数据
        :return: 增强后的输入和输出数据
        """
        if self.augmented_input_data is None or self.augmented_output_data is None:
            raise ValueError("请先增强数据")
        
        return self.augmented_input_data, self.augmented_output_data
    
    def get_column_names(self):
        """
        获取列名
        :return: 输入和输出列名
        """
        if self.input_data is None or self.output_data is None:
            raise ValueError("请先加载数据")
        
        return self.input_data["column_names"], self.output_data["column_names"] 