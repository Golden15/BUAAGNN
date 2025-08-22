"""
训练器，负责模型训练
"""
import torch
from PyQt5.QtCore import QCoreApplication

class Trainer:
    """
    训练器类，负责模型训练
    """
    
    def __init__(self, model, loss_function, optimizer):
        """
        初始化训练器
        :param model: 要训练的模型
        :param loss_function: 损失函数
        :param optimizer: 优化器
        """
        self.model = model
        self.loss_function = loss_function
        self.optimizer = optimizer
        self.metrics = {
            'loss_values': [],
            'epochs': []
        }
    
    def train(self, train_x, train_y, epochs, batch_size=None, text_browser=None, plot_loss_signal=None):
        """
        训练模型
        :param train_x: 训练输入数据
        :param train_y: 训练输出数据
        :param epochs: 训练轮数
        :param batch_size: 批量大小，默认为None，表示使用全部数据
        :param text_browser: 文本浏览器，用于显示训练日志
        :param plot_loss_signal: 绘图信号，用于更新损失曲线
        :return: 训练指标
        """
        # 转换为tensor
        if not isinstance(train_x, torch.Tensor):
            train_x = torch.FloatTensor(train_x)
        if not isinstance(train_y, torch.Tensor):
            train_y = torch.FloatTensor(train_y)
        
        # 清空指标
        self.metrics = {
            'loss_values': [],
            'epochs': []
        }
        
        # 训练模型
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            outputs = self.model(train_x)
            loss = self.loss_function(outputs, train_y)
            loss.backward()
            self.optimizer.step()
            
            # 记录损失值
            self.metrics['loss_values'].append(loss.item())
            self.metrics['epochs'].append(epoch)
            
            # 更新UI
            if (epoch + 1) % 10 == 0:
                if text_browser:
                    text_browser.append(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')
                if plot_loss_signal:
                    plot_loss_signal.emit(self.metrics['epochs'], self.metrics['loss_values'])
                QCoreApplication.processEvents()
        
        return self.metrics
    
    def get_metrics(self):
        """
        获取训练指标
        :return: 训练指标
        """
        return self.metrics 