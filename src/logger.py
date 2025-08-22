"""
日志工具，负责日志记录
"""
import os
import logging
from logging.handlers import RotatingFileHandler
import datetime

class Logger:
    """
    日志类，负责日志记录
    """
    
    def __init__(self, log_dir="logs", log_level=logging.INFO):
        """
        初始化日志
        :param log_dir: 日志目录
        :param log_level: 日志级别
        """
        self.log_dir = log_dir
        self.log_level = log_level
        
        # 确保日志目录存在
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        
        # 创建日志文件名
        log_file = os.path.join(log_dir, f"gnn_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        
        # 创建日志记录器
        self.logger = logging.getLogger("gnn")
        self.logger.setLevel(log_level)
        
        # 创建文件处理器
        file_handler = RotatingFileHandler(log_file, maxBytes=10*1024*1024, backupCount=5)
        file_handler.setLevel(log_level)
        
        # 创建控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        
        # 创建格式化器
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # 添加处理器
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    def debug(self, message):
        """
        记录调试日志
        :param message: 日志消息
        """
        self.logger.debug(message)
    
    def info(self, message):
        """
        记录信息日志
        :param message: 日志消息
        """
        self.logger.info(message)
    
    def warning(self, message):
        """
        记录警告日志
        :param message: 日志消息
        """
        self.logger.warning(message)
    
    def error(self, message):
        """
        记录错误日志
        :param message: 日志消息
        """
        self.logger.error(message)
    
    def critical(self, message):
        """
        记录严重错误日志
        :param message: 日志消息
        """
        self.logger.critical(message) 