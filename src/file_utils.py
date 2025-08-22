"""
文件工具，负责文件操作
"""
import os
import shutil
import pandas as pd
import json

class FileUtils:
    """
    文件工具类，负责文件操作
    """
    
    @staticmethod
    def read_excel(file_path):
        """
        读取Excel文件
        :param file_path: 文件路径
        :return: DataFrame
        """
        return pd.read_excel(file_path)
    
    @staticmethod
    def write_excel(data, file_path):
        """
        写入Excel文件
        :param data: DataFrame
        :param file_path: 文件路径
        """
        data.to_excel(file_path, index=False)
    
    @staticmethod
    def read_csv(file_path, delimiter=','):
        """
        读取CSV文件
        :param file_path: 文件路径
        :param delimiter: 分隔符
        :return: DataFrame
        """
        return pd.read_csv(file_path, delimiter=delimiter)
    
    @staticmethod
    def write_csv(data, file_path, delimiter=','):
        """
        写入CSV文件
        :param data: DataFrame
        :param file_path: 文件路径
        :param delimiter: 分隔符
        """
        data.to_csv(file_path, index=False, sep=delimiter)
    
    @staticmethod
    def read_json(file_path):
        """
        读取JSON文件
        :param file_path: 文件路径
        :return: 字典
        """
        with open(file_path, 'r') as f:
            return json.load(f)
    
    @staticmethod
    def write_json(data, file_path):
        """
        写入JSON文件
        :param data: 字典
        :param file_path: 文件路径
        """
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=4)
    
    @staticmethod
    def ensure_dir(dir_path):
        """
        确保目录存在
        :param dir_path: 目录路径
        """
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
    
    @staticmethod
    def list_files(dir_path, ext=None):
        """
        列出目录下的文件
        :param dir_path: 目录路径
        :param ext: 文件扩展名
        :return: 文件列表
        """
        files = []
        for file in os.listdir(dir_path):
            if ext is None or file.endswith(ext):
                files.append(os.path.join(dir_path, file))
        return files
    
    @staticmethod
    def copy_file(src, dst):
        """
        复制文件
        :param src: 源文件路径
        :param dst: 目标文件路径
        """
        shutil.copy2(src, dst)
    
    @staticmethod
    def move_file(src, dst):
        """
        移动文件
        :param src: 源文件路径
        :param dst: 目标文件路径
        """
        shutil.move(src, dst)
    
    @staticmethod
    def delete_file(file_path):
        """
        删除文件
        :param file_path: 文件路径
        """
        if os.path.exists(file_path):
            os.remove(file_path) 