"""
模型管理器，负责模型的保存、加载和管理
"""
import os
import torch
import json
from nn_model import GeneralNeuralNetwork

class ModelManager:
    """
    模型管理器类，负责模型的保存、加载和管理
    """
    
    def __init__(self, save_dir="data/models"):
        """
        初始化模型管理器
        :param save_dir: 模型保存目录
        """
        self.save_dir = save_dir
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
    
    def save_model(self, model, model_name, config=None):
        """
        保存模型
        :param model: 要保存的模型
        :param model_name: 模型名称
        :param config: 模型配置
        :return: 模型文件路径
        """
        model_path = os.path.join(self.save_dir, f"{model_name}.pth")
        torch.save(model.state_dict(), model_path)
        
        # 如果提供了配置，也保存配置
        if config:
            config_path = os.path.join(self.save_dir, f"{model_name}_config.json")
            with open(config_path, 'w') as f:
                # 将枚举类型转换为字符串
                config_copy = config.copy()
                for key, value in config.items():
                    if hasattr(value, 'name'):
                        config_copy[key] = value.name
                json.dump(config_copy, f)
        
        return model_path
    
    def load_model(self, model_name, input_size=None, hidden_sizes=None, output_size=None, activation=None):
        """
        加载模型
        :param model_name: 模型名称
        :param input_size: 输入层大小
        :param hidden_sizes: 隐藏层大小列表
        :param output_size: 输出层大小
        :param activation: 激活函数名称
        :return: 加载的模型
        """
        model_path = os.path.join(self.save_dir, f"{model_name}.pth")
        config_path = os.path.join(self.save_dir, f"{model_name}_config.json")
        
        # 如果存在配置文件，从配置文件加载参数
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            input_size = config.get("input_size", input_size)
            hidden_sizes = config.get("hidden_sizes", hidden_sizes)
            output_size = config.get("output_size", output_size)
            activation = config.get("activation", activation)
        
        if not all([input_size, hidden_sizes, output_size, activation]):
            raise ValueError("缺少模型参数，无法加载模型")
        
        model = GeneralNeuralNetwork(input_size, hidden_sizes, output_size, activation)
        model.load_state_dict(torch.load(model_path))
        model.eval()
        
        return model
    
    def list_models(self):
        """
        列出所有保存的模型
        :return: 模型名称列表
        """
        models = []
        for file in os.listdir(self.save_dir):
            if file.endswith(".pth"):
                models.append(file[:-4])  # 去掉.pth后缀
        return models
    
    def delete_model(self, model_name):
        """
        删除模型
        :param model_name: 模型名称
        :return: 是否删除成功
        """
        model_path = os.path.join(self.save_dir, f"{model_name}.pth")
        config_path = os.path.join(self.save_dir, f"{model_name}_config.json")
        
        success = True
        if os.path.exists(model_path):
            os.remove(model_path)
        else:
            success = False
        
        if os.path.exists(config_path):
            os.remove(config_path)
        
        return success 