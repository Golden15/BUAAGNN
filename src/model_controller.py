"""
模型控制器，负责模型的创建、训练和预测
"""
import torch
from model_factory import ModelFactory
from model_manager import ModelManager
from trainer import Trainer
from predictor import Predictor
from evaluator import Evaluator
from model_config import NNConfigs

class ModelController:
    """
    模型控制器类，负责协调模型处理
    """
    
    def __init__(self):
        """
        初始化模型控制器
        """
        self.model_factory = ModelFactory()
        self.model_manager = ModelManager()
        self.nn_configs = NNConfigs()
        self.current_model = None
        self.current_config = None
    
    def create_model(self, config_name=None, config=None):
        """
        创建模型
        :param config_name: 配置名称
        :param config: 配置字典
        :return: 创建的模型
        """
        if config_name:
            config = self.nn_configs.get_config(config_name)
        
        if not config:
            raise ValueError("未提供有效的配置")
        
        self.current_config = config
        self.current_model = self.model_factory.create_neural_network(
            config["input_size"],
            config["hidden_sizes"],
            config["output_size"],
            config["activation"]
        )
        
        return self.current_model
    
    def train_model(self, train_x, train_y, text_browser=None, plot_loss_signal=None):
        """
        训练模型
        :param train_x: 训练输入数据
        :param train_y: 训练输出数据
        :param text_browser: 文本浏览器，用于显示训练日志
        :param plot_loss_signal: 绘图信号，用于更新损失曲线
        :return: 训练指标
        """
        if self.current_model is None or self.current_config is None:
            raise ValueError("请先创建模型")
        
        # 获取损失函数和优化器
        loss_function = self.model_factory.get_loss_function(self.current_config["loss_type"])
        optimizer = self.model_factory.get_optimizer(
            self.current_config["optimizer_type"],
            self.current_model.parameters(),
            self.current_config["lr"]
        )
        
        # 创建训练器
        trainer = Trainer(self.current_model, loss_function, optimizer)
        
        # 训练模型
        metrics = trainer.train(
            train_x,
            train_y,
            self.current_config["epochs"],
            text_browser=text_browser,
            plot_loss_signal=plot_loss_signal
        )
        
        return metrics
    
    def predict(self, input_data, scaler_x=None, scaler_y=None):
        """
        预测
        :param input_data: 输入数据
        :param scaler_x: 输入数据的标准化器
        :param scaler_y: 输出数据的标准化器
        :return: 预测结果
        """
        if self.current_model is None:
            raise ValueError("请先创建或加载模型")
        
        predictor = Predictor(self.current_model)
        return predictor.predict(input_data, scaler_x, scaler_y)
    
    def evaluate(self, test_x, test_y, scaler_x=None, scaler_y=None, metrics=None):
        """
        评估模型
        :param test_x: 测试输入数据
        :param test_y: 测试输出数据
        :param scaler_x: 输入数据的标准化器
        :param scaler_y: 输出数据的标准化器
        :param metrics: 评估指标列表
        :return: 评估结果
        """
        if self.current_model is None:
            raise ValueError("请先创建或加载模型")
        
        evaluator = Evaluator(self.current_model)
        
        if scaler_x is not None and scaler_y is not None:
            return evaluator.evaluate_with_scalers(test_x, test_y, scaler_x, scaler_y, metrics)
        else:
            return evaluator.evaluate(test_x, test_y, metrics)
    
    def save_model(self, model_name):
        """
        保存模型
        :param model_name: 模型名称
        :return: 模型文件路径
        """
        if self.current_model is None:
            raise ValueError("请先创建或加载模型")
        
        return self.model_manager.save_model(self.current_model, model_name, self.current_config)
    
    def load_model(self, model_name):
        """
        加载模型
        :param model_name: 模型名称
        :return: 加载的模型
        """
        # 加载模型
        self.current_model = self.model_manager.load_model(model_name)
        
        return self.current_model
    
    def list_models(self):
        """
        列出所有保存的模型
        :return: 模型名称列表
        """
        return self.model_manager.list_models()
    
    def list_configs(self):
        """
        列出所有配置
        :return: 配置名称列表
        """
        return self.nn_configs.list_configs()
    
    def get_config(self, config_name):
        """
        获取配置
        :param config_name: 配置名称
        :return: 配置字典
        """
        return self.nn_configs.get_config(config_name) 