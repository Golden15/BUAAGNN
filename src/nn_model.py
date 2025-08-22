"""
神经网络模型，定义各种神经网络模型
"""
import torch
import torch.nn as nn
import torch.optim as optim
from enum import Enum
import os
from PyQt5.QtCore import QCoreApplication

# 定义枚举类用于管理损失函数和优化器
class LossFunctions(Enum):
    MSELoss = nn.MSELoss
    L1Loss = nn.L1Loss
    CrossEntropyLoss = nn.CrossEntropyLoss

class Optimizers(Enum):
    SGD = optim.SGD
    Adam = optim.Adam
    RMSprop = optim.RMSprop
    
# 定义模型配置的枚举类
class NNConfigs:
    def __init__(self):
        self.configs = {}

    def add_config(self, name, config):
        self.configs[name] = config

    def get_config(self, name):
        return self.configs.get(name)


# 定义神经网络模型
class GeneralNeuralNetwork(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, activations):
        super(GeneralNeuralNetwork, self).__init__()
        layers = []
        prev_size = input_size
        for i, hidden_size in enumerate(hidden_sizes):
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(getattr(nn, activations)())  # 动态选择激活函数
            prev_size = hidden_size
        layers.append(nn.Linear(prev_size, output_size))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

# 训练函数
def train_model(model, train_x, train_y, config):
    criterion = config["loss_type"].value()  # 动态获取损失函数
    optimizer = config["optimizer_type"].value(model.parameters(), lr=config["lr"])  # 动态获取优化器

    train_x = torch.FloatTensor(train_x)
    train_y = torch.FloatTensor(train_y)

    for epoch in range(config["epochs"]):
        optimizer.zero_grad()
        outputs = model(train_x)
        loss = criterion(outputs, train_y)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{config["epochs"]}], Loss: {loss.item():.4f}')

def train_model_log(model, train_x, train_y, config, text_browser):
    criterion = config["loss_type"].value()  
    optimizer = config["optimizer_type"].value(model.parameters(), lr=config["lr"])

    train_x = torch.FloatTensor(train_x)
    train_y = torch.FloatTensor(train_y)
    
    # 只记录损失值
    metrics = {
        'loss_values': [],
        'epochs': []
    }

    for epoch in range(config["epochs"]):
        optimizer.zero_grad()
        outputs = model(train_x)
        loss = criterion(outputs, train_y)
        loss.backward()
        optimizer.step()
        
        # 记录损失值
        metrics['loss_values'].append(loss.item())
        metrics['epochs'].append(epoch)
        
        if (epoch + 1) % 10 == 0:
            text_browser.append(f'Epoch [{epoch+1}/{config["epochs"]}], Loss: {loss.item():.4f}')
            # 发送训练指标用于更新图表
            config["plot_loss_signal"].emit(metrics['epochs'], metrics['loss_values'])
            QCoreApplication.processEvents()

# 预测函数（输入原始数据）
def predict(model, input_data, scaler_x, scaler_y):
    """
    输入原始量纲的数据，进行标准化后预测，并将结果反标准化。
    :param model: 训练好的模型
    :param input_data: 原始量纲下的输入数据
    :param scaler_x: 输入数据的标准化模型
    :param scaler_y: 输出数据的标准化模型
    :return: 反标准化后的预测结果
    """
    model.eval()

    # 标准化输入
    input_data_scaled = scaler_x.transform(input_data)
    input_data_scaled = torch.FloatTensor(input_data_scaled)

    # 预测
    with torch.no_grad():
        predictions_scaled = model(input_data_scaled)

    # 反标准化输出
    predictions = scaler_y.inverse_transform(predictions_scaled.numpy())
    return predictions

# 保存模型
def save_model(model, model_name, save_dir):
    """
    保存模型到指定目录
    :param model: 要保存的模型
    :param model_name: 模型名称
    :param save_dir: 保存目录
    :return: 模型文件路径和配置文件路径的元组
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    model_path = os.path.join(save_dir, f"{model_name}.pth")
    torch.save(model.state_dict(), model_path)
    return model_path

# 加载模型
def load_model(file_path, input_size, hidden_sizes, output_size, activations):
    model = GeneralNeuralNetwork(input_size, hidden_sizes, output_size, activations)
    model.load_state_dict(torch.load(file_path))
    model.eval()
    return model