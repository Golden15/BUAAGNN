"""
数据控制器，负责数据的加载、处理和增强
"""
from data_manager import DataManager
from app_config import AppConfig

class DataController:
    """
    数据控制器类，负责协调数据处理
    """
    
    def __init__(self):
        """
        初始化数据控制器
        """
        self.data_manager = DataManager()
        self.app_config = AppConfig()
    
    def load_data(self, file_path, input_columns, output_columns):
        """
        加载数据
        :param file_path: 数据文件路径
        :param input_columns: 输入列索引
        :param output_columns: 输出列索引
        :return: 加载的数据
        """
        # 添加到最近使用的文件
        self.app_config.add_recent_file(file_path)
        
        # 加载数据
        return self.data_manager.load_data(file_path, input_columns, output_columns)
    
    def augment_data(self, methods=None, num_augments=5):
        """
        增强数据
        :param methods: 增强方法列表
        :param num_augments: 每种方法生成的新样本数量
        :return: 增强后的输入和输出数据
        """
        return self.data_manager.augment_data(methods, num_augments)
    
    def get_original_data(self):
        """
        获取原始数据
        :return: 原始输入和输出数据
        """
        return self.data_manager.get_original_data()
    
    def get_standardized_data(self):
        """
        获取标准化后的数据
        :return: 标准化后的输入和输出数据，以及对应的标准化器
        """
        return self.data_manager.get_standardized_data()
    
    def get_augmented_data(self):
        """
        获取增强后的数据
        :return: 增强后的输入和输出数据
        """
        return self.data_manager.get_augmented_data()
    
    def get_column_names(self):
        """
        获取列名
        :return: 输入和输出列名
        """
        return self.data_manager.get_column_names()
    
    def get_recent_files(self):
        """
        获取最近使用的文件
        :return: 文件路径列表
        """
        return self.app_config.get_recent_files() 