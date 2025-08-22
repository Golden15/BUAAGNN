"""
评估器，负责模型评估
"""
import torch
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

class Evaluator:
    """
    评估器类，负责模型评估
    """
    
    def __init__(self, model):
        """
        初始化评估器
        :param model: 要评估的模型
        """
        self.model = model
    
    def evaluate(self, test_x, test_y, metrics=None):
        """
        评估模型
        :param test_x: 测试输入数据
        :param test_y: 测试输出数据
        :param metrics: 评估指标列表，默认为None，表示使用所有指标
        :return: 评估结果
        """
        # 设置模型为评估模式
        self.model.eval()
        
        # 转换为tensor
        if not isinstance(test_x, torch.Tensor):
            test_x = torch.FloatTensor(test_x)
        if not isinstance(test_y, torch.Tensor):
            test_y = torch.FloatTensor(test_y)
        
        # 预测
        with torch.no_grad():
            predictions = self.model(test_x)
        
        # 转换为numpy数组
        predictions = predictions.numpy()
        test_y = test_y.numpy()
        
        # 计算评估指标
        results = {}
        if metrics is None or 'mse' in metrics:
            results['mse'] = mean_squared_error(test_y, predictions)
        if metrics is None or 'rmse' in metrics:
            results['rmse'] = np.sqrt(mean_squared_error(test_y, predictions))
        if metrics is None or 'mae' in metrics:
            results['mae'] = mean_absolute_error(test_y, predictions)
        if metrics is None or 'r2' in metrics:
            results['r2'] = r2_score(test_y, predictions)
        
        return results
    
    def evaluate_with_scalers(self, test_x, test_y, scaler_x, scaler_y, metrics=None):
        """
        使用标准化器评估模型
        :param test_x: 测试输入数据
        :param test_y: 测试输出数据
        :param scaler_x: 输入数据的标准化器
        :param scaler_y: 输出数据的标准化器
        :param metrics: 评估指标列表
        :return: 评估结果
        """
        # 标准化输入数据
        test_x_scaled = scaler_x.transform(test_x)
        
        # 设置模型为评估模式
        self.model.eval()
        
        # 转换为tensor
        test_x_scaled = torch.FloatTensor(test_x_scaled)
        
        # 预测
        with torch.no_grad():
            predictions_scaled = self.model(test_x_scaled)
        
        # 反标准化输出数据
        predictions = scaler_y.inverse_transform(predictions_scaled.numpy())
        
        # 计算评估指标
        results = {}
        if metrics is None or 'mse' in metrics:
            results['mse'] = mean_squared_error(test_y, predictions)
        if metrics is None or 'rmse' in metrics:
            results['rmse'] = np.sqrt(mean_squared_error(test_y, predictions))
        if metrics is None or 'mae' in metrics:
            results['mae'] = mean_absolute_error(test_y, predictions)
        if metrics is None or 'r2' in metrics:
            results['r2'] = r2_score(test_y, predictions)
        
        return results 