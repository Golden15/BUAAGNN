"""
应用配置，负责应用参数配置
"""
import os
import json

class AppConfig:
    """
    应用配置类，负责管理应用配置
    """
    
    def __init__(self, config_file="config/app_config.json"):
        """
        初始化配置
        :param config_file: 配置文件路径
        """
        self.config_file = config_file
        self.config = self._load_config()
        
        # 如果配置为空，初始化默认配置
        if not self.config:
            self._init_default_config()
    
    def _load_config(self):
        """
        加载配置
        :return: 配置字典
        """
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"加载配置文件失败: {e}")
        return {}
    
    def _save_config(self):
        """
        保存配置
        """
        # 确保目录存在
        os.makedirs(os.path.dirname(self.config_file), exist_ok=True)
        
        try:
            with open(self.config_file, 'w') as f:
                json.dump(self.config, f, indent=4)
        except Exception as e:
            print(f"保存配置文件失败: {e}")
    
    def _init_default_config(self):
        """
        初始化默认配置
        """
        self.config = {
            "data_dir": "data",
            "model_dir": "data/models",
            "log_dir": "logs",
            "ui": {
                "theme": "default",
                "font_size": 12,
                "window_size": [800, 600]
            },
            "training": {
                "default_epochs": 1000,
                "default_learning_rate": 0.001,
                "default_batch_size": 32
            },
            "recent_files": []
        }
        self._save_config()
    
    def get(self, key, default=None):
        """
        获取配置
        :param key: 配置键
        :param default: 默认值
        :return: 配置值
        """
        return self.config.get(key, default)
    
    def set(self, key, value):
        """
        设置配置
        :param key: 配置键
        :param value: 配置值
        """
        self.config[key] = value
        self._save_config()
    
    def add_recent_file(self, file_path):
        """
        添加最近使用的文件
        :param file_path: 文件路径
        """
        recent_files = self.get("recent_files", [])
        
        # 如果文件已经在列表中，先移除
        if file_path in recent_files:
            recent_files.remove(file_path)
        
        # 添加到列表开头
        recent_files.insert(0, file_path)
        
        # 限制列表长度
        if len(recent_files) > 10:
            recent_files = recent_files[:10]
        
        self.set("recent_files", recent_files)
    
    def get_recent_files(self):
        """
        获取最近使用的文件
        :return: 文件路径列表
        """
        return self.get("recent_files", []) 