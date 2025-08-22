"""
模型工厂，负责创建不同类型的模型
"""
from nn_model import GeneralNeuralNetwork, LossFunctions, Optimizers

class ModelFactory:
    """
    模型工厂类，负责创建不同类型的模型
    """
    
    @staticmethod
    def create_neural_network(input_size, hidden_sizes, output_size, activation="ReLU"):
        """
        创建神经网络模型
        :param input_size: 输入层大小
        :param hidden_sizes: 隐藏层大小列表
        :param output_size: 输出层大小
        :param activation: 激活函数名称
        :return: 神经网络模型
        """
        return GeneralNeuralNetwork(input_size, hidden_sizes, output_size, activation)
    
    @staticmethod
    def get_loss_function(loss_type):
        """
        获取损失函数
        :param loss_type: 损失函数类型
        :return: 损失函数
        """
        if isinstance(loss_type, LossFunctions):
            return loss_type.value()
        elif isinstance(loss_type, str):
            return getattr(LossFunctions, loss_type).value()
        else:
            raise ValueError(f"不支持的损失函数类型: {loss_type}")
    
    @staticmethod
    def get_optimizer(optimizer_type, parameters, lr=0.001):
        """
        获取优化器
        :param optimizer_type: 优化器类型
        :param parameters: 模型参数
        :param lr: 学习率
        :return: 优化器
        """
        if isinstance(optimizer_type, Optimizers):
            return optimizer_type.value(parameters, lr=lr)
        elif isinstance(optimizer_type, str):
            return getattr(Optimizers, optimizer_type).value(parameters, lr=lr)
        else:
            raise ValueError(f"不支持的优化器类型: {optimizer_type}") 