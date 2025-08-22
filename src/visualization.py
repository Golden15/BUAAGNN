"""
可视化工具，负责数据可视化
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

class Visualizer:
    """
    可视化类，负责数据可视化
    """
    
    @staticmethod
    def plot_loss(epochs, loss_values, ax=None):
        """
        绘制损失曲线
        :param epochs: 轮数列表
        :param loss_values: 损失值列表
        :param ax: 坐标轴，如果为None，则创建新的坐标轴
        :return: 坐标轴
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 4))
        
        ax.plot(epochs, loss_values)
        ax.set_title('Training Loss')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.grid(True)
        
        return ax
    
    @staticmethod
    def plot_prediction(y_true, y_pred, ax=None):
        """
        绘制预测结果
        :param y_true: 真实值
        :param y_pred: 预测值
        :param ax: 坐标轴，如果为None，则创建新的坐标轴
        :return: 坐标轴
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 4))
        
        ax.scatter(y_true, y_pred)
        
        # 添加对角线
        min_val = min(np.min(y_true), np.min(y_pred))
        max_val = max(np.max(y_true), np.max(y_pred))
        ax.plot([min_val, max_val], [min_val, max_val], 'r--')
        
        ax.set_title('Prediction vs True')
        ax.set_xlabel('True')
        ax.set_ylabel('Prediction')
        ax.grid(True)
        
        return ax
    
    @staticmethod
    def plot_data_distribution(data, ax=None):
        """
        绘制数据分布
        :param data: 数据
        :param ax: 坐标轴，如果为None，则创建新的坐标轴
        :return: 坐标轴
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 4))
        
        ax.hist(data, bins=30)
        ax.set_title('Data Distribution')
        ax.set_xlabel('Value')
        ax.set_ylabel('Frequency')
        ax.grid(True)
        
        return ax
    
    @staticmethod
    def create_figure():
        """
        创建图形
        :return: 图形和画布
        """
        fig = Figure(figsize=(8, 4))
        canvas = FigureCanvas(fig)
        
        return fig, canvas 