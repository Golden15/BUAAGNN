"""
预测器，负责模型预测
"""
import torch
import numpy as np

class Predictor:
    """
    预测器类，负责模型预测
    """
    
    def __init__(self, model):
        """
        初始化预测器
        :param model: 要使用的模型
        """
        self.model = model
    
    def predict(self, input_data, scaler_x=None, scaler_y=None):
        """
        使用模型进行预测
        :param input_data: 输入数据
        :param scaler_x: 输入数据的标准化器，如果提供，会对输入数据进行标准化
        :param scaler_y: 输出数据的标准化器，如果提供，会对输出数据进行反标准化
        :return: 预测结果
        """
        # 设置模型为评估模式
        self.model.eval()
        
        # 标准化输入数据
        if scaler_x is not None:
            input_data_scaled = scaler_x.transform(input_data)
        else:
            input_data_scaled = input_data
        
        # 转换为tensor
        if not isinstance(input_data_scaled, torch.Tensor):
            input_data_scaled = torch.FloatTensor(input_data_scaled)
        
        # 预测
        with torch.no_grad():
            predictions_scaled = self.model(input_data_scaled)
        
        # 反标准化输出数据
        if scaler_y is not None:
            predictions = scaler_y.inverse_transform(predictions_scaled.numpy())
        else:
            predictions = predictions_scaled.numpy()
        
        return predictions
    
    def predict_batch(self, input_data_batch, scaler_x=None, scaler_y=None):
        """
        批量预测
        :param input_data_batch: 输入数据批量
        :param scaler_x: 输入数据的标准化器
        :param scaler_y: 输出数据的标准化器
        :return: 预测结果批量
        """
        results = []
        for input_data in input_data_batch:
            # 确保输入数据是二维的
            if len(input_data.shape) == 1:
                input_data = np.expand_dims(input_data, axis=0)
            result = self.predict(input_data, scaler_x, scaler_y)
            results.append(result)
        return np.vstack(results) 