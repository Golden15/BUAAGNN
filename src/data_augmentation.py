"""
数据增强模块，提供各种数据增强方法
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def add_noise(data, noise_level=0.01):
    """
    添加随机噪声到数据。
    :param data: 输入数据
    :param noise_level: 噪声的标准差
    :return: 增强后的数据
    """
    noise = np.random.normal(0, noise_level, data.shape)
    return data + noise

def random_scaling(data, scale_range=(0.9, 1.1)):
    """
    对数据进行随机缩放。
    :param data: 输入数据
    :param scale_range: 缩放因子的范围
    :return: 增强后的数据
    """
    scale_factor = np.random.uniform(scale_range[0], scale_range[1], size=(1, data.shape[1]))
    return data * scale_factor

def random_shift(data, shift_range=(-0.1, 0.1)):
    """
    对数据添加随机偏移。
    :param data: 输入数据
    :param shift_range: 偏移量的范围
    :return: 增强后的数据
    """
    shift = np.random.uniform(shift_range[0], shift_range[1], size=(1, data.shape[1]))
    return data + shift

def mixup(data1, data2, alpha=0.5):
    """
    数据混合（Mixup算法）。
    :param data1: 第一组数据
    :param data2: 第二组数据
    :param alpha: 混合系数，取值范围为 [0, 1]
    :return: 增强后的数据
    """
    return alpha * data1 + (1 - alpha) * data2

def data_augmentation(input_data, output_data, augmentation_methods, num_augments=5):
    """
    数据增强主函数。
    :param input_data: 输入数据
    :param output_data: 输出数据
    :param augmentation_methods: 数据增强方法列表
    :param num_augments: 每种方法生成的新样本数量
    :return: 增强后的输入和输出数据
    """
    augmented_inputs = []
    augmented_outputs = []

    augmented_inputs_inv = []
    augmented_outputs_inv = []

    scaler_x = MinMaxScaler()
    scaler_y = MinMaxScaler()
    scaled_input_data= scaler_x.fit_transform(input_data)
    scaled_output_data= scaler_y.fit_transform(output_data)

    for method in augmentation_methods:
        for _ in range(num_augments):
            if method == mixup:  # mixup需要两个数据集
                idx1, idx2 = np.random.choice(len(scaled_input_data), 2, replace=False)
                new_input = method(scaled_input_data[idx1:idx1+1], scaled_input_data[idx2:idx2+1])
                new_output = method(scaled_output_data[idx1:idx1+1], scaled_output_data[idx2:idx2+1])
            else:
                new_input = method(scaled_input_data)
                new_output = method(scaled_output_data)
            augmented_inputs.append(new_input)
            augmented_outputs.append(new_output)
            augmented_inputs_inv.append(scaler_x.inverse_transform(new_input))
            augmented_outputs_inv.append(scaler_y.inverse_transform(new_output))


    # 合并原始数据和增强数据
    input_data_augmented = np.vstack([input_data] + augmented_inputs_inv)
    output_data_augmented = np.vstack([output_data] + augmented_outputs_inv)

    return input_data_augmented, output_data_augmented