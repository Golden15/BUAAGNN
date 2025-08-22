"""
模型基类，定义模型的通用接口
"""
import torch
import torch.nn as nn

class BaseModel(nn.Module):
    """
    模型基类，定义模型的通用接口
    """
    
    def __init__(self):
        """
        初始化模型
        """
        super(BaseModel, self).__init__()
    
    def forward(self, x):
        """
        前向传播
        :param x: 输入数据
        :return: 模型输出
        """
        raise NotImplementedError("子类必须实现forward方法")
    
    def save(self, path):
        """
        保存模型
        :param path: 保存路径
        """
        torch.save(self.state_dict(), path)
    
    def load(self, path):
        """
        加载模型
        :param path: 模型路径
        """
        self.load_state_dict(torch.load(path))
        self.eval() 