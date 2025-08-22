"""
模型配置，负责模型参数配置
"""
from enum import Enum
from nn_model import LossFunctions, Optimizers

class NNConfigs:
    """
    神经网络配置类，负责管理不同的神经网络配置
    """
    
    def __init__(self):
        """
        初始化配置
        """
        self.configs = {}
        self._init_default_configs()
    
    def _init_default_configs(self):
        """
        初始化默认配置
        """
        self.add_config("CONFIG1", {
            "input_size": 6,
            "hidden_sizes": [512, 64, 8],
            "output_size": 1,
            "activation": "ReLU",
            "loss_type": LossFunctions.MSELoss,
            "optimizer_type": Optimizers.Adam,
            "epochs": 1000,
            "lr": 0.001,
            "num_samples": 1000,
        })
        
        self.add_config("CONFIG2", {
            "input_size": 5,
            "hidden_sizes": [128, 32],
            "output_size": 1,
            "activation": "ReLU",
            "loss_type": LossFunctions.L1Loss,
            "optimizer_type": Optimizers.SGD,
            "epochs": 500,
            "lr": 0.01,
            "num_samples": 500,
        })
        
        self.add_config("CONFIG3", {
            "input_size": 5,
            "hidden_sizes": [512, 64, 8],
            "output_size": 2,
            "activation": "ReLU",
            "loss_type": LossFunctions.MSELoss,
            "optimizer_type": Optimizers.Adam,
            "epochs": 1000,
            "lr": 0.001,
            "num_samples": 1000,
        })
    
    def add_config(self, name, config):
        """
        添加配置
        :param name: 配置名称
        :param config: 配置字典
        """
        self.configs[name] = config
    
    def get_config(self, name):
        """
        获取配置
        :param name: 配置名称
        :return: 配置字典
        """
        return self.configs.get(name)
    
    def list_configs(self):
        """
        列出所有配置
        :return: 配置名称列表
        """
        return list(self.configs.keys())
    
    def remove_config(self, name):
        """
        删除配置
        :param name: 配置名称
        :return: 是否删除成功
        """
        if name in self.configs:
            del self.configs[name]
            return True
        return False 