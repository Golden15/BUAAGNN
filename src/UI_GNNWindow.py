import json
import os
import pickle
import datetime
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import torch
from PyQt5 import QtCore, QtGui
from PyQt5.QtWidgets import (QFileDialog, QApplication, QPushButton, QWidget,
                             QVBoxLayout, QHBoxLayout, QTableWidgetItem,
                             QMessageBox, QMainWindow, QInputDialog, QMenu,
                             QDialog, QLabel, QAbstractItemView, QDialogButtonBox, QTableWidget)
from PyQt5.QtGui import *
from PyQt5.QtWidgets import *
from PyQt5.QtCore import Qt, pyqtSignal

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib

matplotlib.use('Qt5Agg')

from MainWindow import Ui_MainWindow
from data_augmentation import *
from nn_model import *


# from controllers.app_controller import AppController

class UI_GNNWindow(QMainWindow):
    # 定义信号
    plot_loss_signal = pyqtSignal(list, list)
    training_metrics_signal = pyqtSignal(dict)  # 新增信号

    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        # 创建单个图表
        self.figure = Figure(figsize=(8, 4))  # 调整为合适的单图尺寸
        self.canvas = FigureCanvas(self.figure)

        # 创建单个子图用于显示损失值
        self.ax_loss = self.figure.add_subplot(111)
        self.ax_loss.set_title('Training Loss')
        self.ax_loss.set_xlabel('Epoch')
        self.ax_loss.set_ylabel('Loss')
        self.ax_loss.grid(True)

        # 将画布添加到Training组的垂直布局中
        self.ui.verticalLayout.insertWidget(1, self.canvas)

        # 只保留损失值的信号连接
        self.plot_loss_signal.connect(self.update_loss_plot)

        # 响应
        self.ui.pushButtonLoadData.clicked.connect(self.onLoadData)
        self.ui.pushButtonOriginData.clicked.connect(self.onOriginData)
        self.ui.pushButtonAugData.clicked.connect(self.onAugData)
        self.ui.pushButtonSaveData.clicked.connect(self.onSaveData)
        self.ui.pushButtonTrain.clicked.connect(self.onTrain)
        self.ui.pushButtonSaveModel.clicked.connect(self.onSaveModel)
        self.ui.pushButtonLoadModel.clicked.connect(self.onLoadModel)
        self.ui.pushButtonPrediction.clicked.connect(self.onPrediction)

        # 为tableWidget添加右键菜单功能
        self.ui.tableWidget.setContextMenuPolicy(Qt.CustomContextMenu)
        self.ui.tableWidget.customContextMenuRequested.connect(self.show_context_menu)

        # 创建右键菜单
        self.context_menu = QMenu(self)
        self.action_set_input = self.context_menu.addAction("Set as Input")
        self.action_set_output = self.context_menu.addAction("Set as Output")
        self.context_menu.addSeparator()  # 添加分隔线
        self.action_clear = self.context_menu.addAction("Clear Selection")  # 添加清除选项

        # 连接动作信号
        self.action_set_input.triggered.connect(self.set_as_input)
        self.action_set_output.triggered.connect(self.set_as_output)
        self.action_clear.triggered.connect(self.clear_column_selection)  # 连接清除功能

        # 存储已选择的列索引
        self.selected_inputs = []
        self.selected_outputs = []

        # 添加批量预测按钮
        self.ui.pushButtonBatchPrediction = QPushButton("Batch Prediction", self.ui.groupBox_2)
        self.ui.horizontalLayout_7.addWidget(self.ui.pushButtonBatchPrediction)
        self.ui.pushButtonBatchPrediction.clicked.connect(self.onBatchPrediction)
        self.ui.pushButtonBatchPrediction.setEnabled(False)  # 初始禁用

        self.init()
        pass

    def init(self):
        # 使用字典管理数据：名称，原始数据，增强后数据
        self.input_data = {}
        self.output_data = {}
        self.input_data['origin_data'] = []
        self.output_data['origin_data'] = []
        self.input_data['aug_data'] = []
        self.output_data['aug_data'] = []
        self.augmentation_methods = []

        self.load_file = False  # 是否加载文件
        self.originOrAug = True  # True: origin data; False: augmentation data

        self.ui.tableWidget.clear()
        self.ui.tableWidget.setRowCount(0)
        self.ui.tableWidget.setColumnCount(0)

        self.ui.textBrowserDataInfo.clear()
        self.ui.textBrowserTrainInfo.clear()
        self.ui.textBrowserPredictionInfo.clear()

        self.ui.lineEditInput.clear()
        self.ui.lineEditOutput.clear()

        self.ui.lineEditInput.clear()
        self.ui.lineEditOutput.clear()

        self.ui.lineEditPredictionData.clear()

        self.ui.pushButtonSaveData.setEnabled(False)
        self.ui.pushButtonTrain.setEnabled(False)
        self.ui.pushButtonPrediction.setEnabled(False)

        self.configs = NNConfigs()
        pass

    # 读取excel训练数据，包含输入变量和输出变量
    # 在tablewidget中显示前10行数据
    def onLoadData(self):
        self.init()
        # 1 打开文件，选择后缀是xls的文件
        options = QFileDialog.Options()
        options |= QFileDialog.DontUseNativeDialog
        fileName, _ = QFileDialog.getOpenFileName(self, "选择Excel文件", "", "Excel Files (*.xls)", options=options)

        if fileName:
            # 如果成功选择文件，返回完整的文件名
            self.data_filename = fileName
        else:
            # 如果用户取消选择，返回None
            return None
        # 2 解析文件，进行显示
        self.excel_data = pd.read_excel(self.data_filename)
        # 获取列名
        column_names = self.excel_data.columns.tolist()
        formatted_column_names = [f"{i}: {name}" for i, name in enumerate(column_names)]

        # 设置表格的行数和列数
        self.ui.tableWidget.setRowCount(10)
        self.ui.tableWidget.setColumnCount(len(formatted_column_names))

        # 设置表头
        self.ui.tableWidget.setHorizontalHeaderLabels(formatted_column_names)
        # 将数据填充到表格中
        for row in range(10):
            for col in range(len(formatted_column_names)):
                item = QTableWidgetItem(str(self.excel_data.iloc[row, col]))
                self.ui.tableWidget.setItem(row, col, item)
        self.load_file = True

        # 清空之前的选择
        self.selected_inputs = []
        self.selected_outputs = []
        self.ui.lineEditInput.clear()
        self.ui.lineEditOutput.clear()
        pass

    # OriginData，提取原始数据，使用原始数据进行训练
    def onOriginData(self):
        if self.load_file:
            self.originOrAug = True
            self.ui.pushButtonSaveData.setEnabled(True)
            self.ui.pushButtonTrain.setEnabled(True)
            # 解析input output
            input_str = self.ui.lineEditInput.text()
            output_str = self.ui.lineEditOutput.text()

            if not input_str or not output_str:
                QMessageBox.warning(self, "警告", "请在输入框中输入数据！")
                return

            input_array = [int(x) for x in input_str.strip('[]').split(',')]
            output_array = [int(x) for x in output_str.strip('[]').split(',')]

            if not input_array or not output_array:
                QMessageBox.warning(self, "警告", "请输入正确的索引！")
                return

            self.ui.lineEditInputSize.setText(str(input_array.__len__()))
            self.ui.lineEditOutputSize.setText(str(output_array.__len__()))

            # 提取数据
            self.input_data['origin_data'] = self.excel_data.iloc[:, input_array]
            self.output_data['origin_data'] = self.excel_data.iloc[:, output_array]

            current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.ui.textBrowserDataInfo.append(f"当前时间是: {current_time}")
            self.ui.textBrowserDataInfo.append(f"原始数据(输入变量): {self.input_data['origin_data'].shape}")
            self.ui.textBrowserDataInfo.append(f"原始数据(输出变量): {self.output_data['origin_data'].shape}")
        pass

    # AugData, 对原始数据进行增强，使用增强后数据进行训练
    def onAugData(self):
        if self.load_file:
            self.originOrAug = False
            self.ui.pushButtonSaveData.setEnabled(True)
            self.ui.pushButtonTrain.setEnabled(True)

            # 解析input output
            input_str = self.ui.lineEditInput.text()
            output_str = self.ui.lineEditOutput.text()

            if not input_str or not output_str:
                QMessageBox.warning(self, "警告", "请在输入框中输入数据！")
                return

            input_array = [int(x) for x in input_str.strip('[]').split(',')]
            output_array = [int(x) for x in output_str.strip('[]').split(',')]

            if not input_array or not output_array:
                QMessageBox.warning(self, "警告", "请输入正确的索引！")
                return

            self.ui.lineEditInputSize.setText(str(input_array.__len__()))
            self.ui.lineEditOutputSize.setText(str(output_array.__len__()))

            # 提取数据
            self.input_data['origin_data'] = self.excel_data.iloc[:, input_array]
            self.output_data['origin_data'] = self.excel_data.iloc[:, output_array]

            self.augmentation_methods.clear()
            if self.ui.checkBoxNoise.isChecked():
                self.augmentation_methods.append(add_noise)
            if self.ui.checkBoxScale.isChecked():
                self.augmentation_methods.append(random_scaling)
            if self.ui.checkBoxShift.isChecked():
                self.augmentation_methods.append(random_shift)
            if self.ui.checkBoxMixup.isChecked():
                self.augmentation_methods.append(mixup)

            self.input_data['aug_data'], self.output_data['aug_data'] = data_augmentation(
                self.input_data['origin_data'], self.output_data['origin_data'], self.augmentation_methods,
                num_augments=15)

            current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.ui.textBrowserDataInfo.append(f"当前时间是: {current_time}")
            self.ui.textBrowserDataInfo.append(f"原始数据(输入变量): {self.input_data['origin_data'].shape}")
            self.ui.textBrowserDataInfo.append(f"原始数据(输出变量): {self.output_data['origin_data'].shape}")
            self.ui.textBrowserDataInfo.append(f"增强后数据(输入变量): {self.input_data['aug_data'].shape}")
            self.ui.textBrowserDataInfo.append(f"增强后数据(输出变量): {self.output_data['aug_data'].shape}")
        pass

    # SaveData, 将训练的数据存储
    def onSaveData(self):
        if self.originOrAug == True:
            # save origin data
            # 合并输入和输出数据
            merged_data = pd.concat([self.input_data['origin_data'], self.output_data['origin_data']], axis=1)
            pass
        elif self.originOrAug == False:
            # save aug data
            merged_data = pd.DataFrame(np.hstack((self.input_data['aug_data'], self.output_data['aug_data'])))
            pass

        # 保存合并后的数据为 Excel 文件
        save_file_path, _ = QFileDialog.getSaveFileName(self, "保存文件", "", "Excel Files (*.xlsx)")
        if save_file_path:
            if merged_data:
                merged_data.to_excel(save_file_path, index=False)
            QMessageBox.information(self, "提示", "数据保存成功！")
        else:
            QMessageBox.warning(self, "警告", "未选择保存路径，数据未保存！")

        pass

    # Train 开始训练
    def onTrain(self):
        # 1 读取训练参数，进行配置
        self.nn_config = {}
        self.nn_config["input_size"] = int(self.ui.lineEditInputSize.text())
        self.nn_config["hidden_sizes"] = eval(self.ui.lineEditHiddenSizes.text())
        self.nn_config["output_size"] = int(self.ui.lineEditOutputSize.text())
        activation_index = self.ui.comboBoxActivation.currentIndex()
        if activation_index == 0:
            self.nn_config["activation"] = "ReLU"
        elif activation_index == 1:
            self.nn_config["activation"] = "Sigmoid"
        elif activation_index == 2:
            self.nn_config["activation"] = "Tanh"

        losstype_index = self.ui.comboBoxLossType.currentIndex()
        if losstype_index == 0:
            self.nn_config["loss_type"] = LossFunctions.MSELoss
        elif losstype_index == 1:
            self.nn_config["loss_type"] = LossFunctions.L1Loss
        elif losstype_index == 2:
            self.nn_config["loss_type"] = LossFunctions.CrossEntropyLoss

        optimizer_index = self.ui.comboBoxOptimizerType.currentIndex()
        if optimizer_index == 0:
            self.nn_config["optimizer_type"] = Optimizers.Adam
        elif optimizer_index == 1:
            self.nn_config["optimizer_type"] = Optimizers.SGD
        elif optimizer_index == 2:
            self.nn_config["optimizer_type"] = Optimizers.RMSprop

        self.nn_config["epochs"] = int(self.ui.lineEditEpochs.text())
        self.nn_config["lr"] = float(self.ui.lineEditlr.text())
        # 2 构建模型
        self.model = GeneralNeuralNetwork(
            self.nn_config["input_size"],
            self.nn_config["hidden_sizes"],
            self.nn_config["output_size"],
            self.nn_config["activation"]
        )

        # 在这里添加plot_loss_signal到配置中
        self.nn_config["plot_loss_signal"] = self.plot_loss_signal

        # 添加训练指标信号
        self.nn_config["training_metrics_signal"] = self.training_metrics_signal

        # 3 开始训练
        if self.originOrAug == True:
            self.input_data['scaler_std'] = StandardScaler()
            self.output_data['scaler_std'] = StandardScaler()

            X_std = self.input_data['scaler_std'].fit_transform(self.input_data['origin_data'])
            y_std = self.output_data['scaler_std'].fit_transform(self.output_data['origin_data'])

            # 转为tensor
            X_train = torch.tensor(X_std, dtype=torch.float32)
            y_train = torch.tensor(y_std, dtype=torch.float32)

            train_model_log(self.model, X_train, y_train, self.nn_config, self.ui.textBrowserTrainInfo)

            self.nn_config["scaler_x_std"] = self.input_data['scaler_std']
            self.nn_config["scaler_y_std"] = self.output_data['scaler_std']

            # 评估模型在训练数据上的性能
            self.evaluate_model_performance(X_train, y_train, self.input_data['origin_data'],
                                            self.output_data['origin_data'])

        elif self.originOrAug == False:
            self.input_data['scaler_std'] = StandardScaler()
            self.output_data['scaler_std'] = StandardScaler()

            X_std = self.input_data['scaler_std'].fit_transform(self.input_data['aug_data'])
            y_std = self.output_data['scaler_std'].fit_transform(self.output_data['aug_data'])

            # 转为tensor
            X_train = torch.tensor(X_std, dtype=torch.float32)
            y_train = torch.tensor(y_std, dtype=torch.float32)

            train_model_log(self.model, X_train, y_train, self.nn_config, self.ui.textBrowserTrainInfo)

            self.nn_config["scaler_x_std"] = self.input_data['scaler_std']
            self.nn_config["scaler_y_std"] = self.output_data['scaler_std']

            # 评估模型在训练数据上的性能
            self.evaluate_model_performance(X_train, y_train, self.input_data['aug_data'], self.output_data['aug_data'])

        # 4 输出训练结果
        pass

    def evaluate_model_performance(self, X_tensor, y_tensor, X_original, y_original):
        """
        评估模型性能并显示评估结果
        :param X_tensor: 标准化后的输入张量
        :param y_tensor: 标准化后的输出张量
        :param X_original: 原始输入数据
        :param y_original: 原始输出数据
        """
        from evaluator import Evaluator

        # 创建评估器
        evaluator = Evaluator(self.model)

        # 设置模型为评估模式
        self.model.eval()

        # 使用模型进行预测
        with torch.no_grad():
            y_pred_tensor = self.model(X_tensor)

        # 将预测结果转换为numpy数组
        y_pred_std = y_pred_tensor.numpy()
        y_true_std = y_tensor.numpy()

        # 反标准化为原始数据尺度
        y_pred = self.output_data['scaler_std'].inverse_transform(y_pred_std)

        # 计算评估指标
        metrics = {}

        # 使用评估器计算标准化数据上的指标
        std_metrics = evaluator.evaluate(X_tensor, y_tensor)

        # 在原始数据尺度上计算指标
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        metrics['原始数据MSE'] = mean_squared_error(y_original, y_pred)
        metrics['原始数据RMSE'] = np.sqrt(metrics['原始数据MSE'])
        metrics['原始数据MAE'] = mean_absolute_error(y_original, y_pred)
        metrics['原始数据R²'] = r2_score(y_original, y_pred)

        # 输出评估结果到训练信息窗口
        self.ui.textBrowserTrainInfo.append("\n" + "=" * 50)
        self.ui.textBrowserTrainInfo.append("模型评估结果:")
        self.ui.textBrowserTrainInfo.append("-" * 50)

        # 显示标准化数据的评估指标
        self.ui.textBrowserTrainInfo.append("标准化数据上的评估指标:")
        for metric_name, value in std_metrics.items():
            self.ui.textBrowserTrainInfo.append(f"{metric_name}: {value:.6f}")

        # 显示原始数据的评估指标
        self.ui.textBrowserTrainInfo.append("\n原始数据上的评估指标:")
        for metric_name, value in metrics.items():
            self.ui.textBrowserTrainInfo.append(f"{metric_name}: {value:.6f}")

        # 计算准确率（对于回归问题，使用相对误差作为估计）
        relative_errors = np.abs((y_original.values - y_pred) / y_original.values)
        accuracy_threshold = 0.1  # 10%的相对误差阈值
        accuracy = np.mean(relative_errors < accuracy_threshold) * 100

        self.ui.textBrowserTrainInfo.append(f"\n预测准确率(相对误差<10%): {accuracy:.2f}%")
        self.ui.textBrowserTrainInfo.append("=" * 50)

    # SaveModel 保存训练模型pth
    def onSaveModel(self):
        if not hasattr(self, 'model'):
            QMessageBox.warning(self, "警告", "尚未训练模型，无法保存！")
            return

        # 选择保存模型的目录
        save_dir = QFileDialog.getExistingDirectory(self, "选择保存模型的目录", "")
        if not save_dir:
            QMessageBox.warning(self, "警告", "未选择保存目录，模型未保存！")
            return

        # 获取用户输入的模型名称
        model_name, ok = QInputDialog.getText(self, '保存模型', '请输入模型名称:')
        if not ok or not model_name:
            QMessageBox.warning(self, "警告", "未输入模型名称，模型未保存！")
            return

        # 保存模型
        model_path = save_model(self.model, model_name, save_dir)
        config_path = os.path.join(save_dir, f"{model_name}.pkl")

        # 创建配置的副本并移除信号
        save_config = {
            "input_size": self.nn_config["input_size"],
            "hidden_sizes": self.nn_config["hidden_sizes"],
            "output_size": self.nn_config["output_size"],
            "activation": self.nn_config["activation"],
            "loss_type": self.nn_config["loss_type"],
            "optimizer_type": self.nn_config["optimizer_type"],
            "epochs": self.nn_config["epochs"],
            "lr": self.nn_config["lr"],
            "scaler_x_std": self.nn_config["scaler_x_std"],
            "scaler_y_std": self.nn_config["scaler_y_std"]
        }

        # 保存配置
        with open(config_path, 'wb') as f:
            pickle.dump(save_config, f)

        QMessageBox.information(self, "提示", f"模型已保存为: {model_name}")

    # LoadModel，恢复模型
    def onLoadModel(self):
        # 打开文件对话框，选择后缀为 .pth 的神经网络模型文件
        options = QFileDialog.Options()
        options |= QFileDialog.DontUseNativeDialog
        model_file, _ = QFileDialog.getOpenFileName(self, "选择模型文件", "", "Model Files (*.pth)", options=options)

        if model_file:
            # 获取模型文件名（不包含后缀）
            model_name = os.path.splitext(os.path.basename(model_file))[0]

            # 构建配置文件路径
            config_file = os.path.join(os.path.dirname(model_file), model_name + ".pkl")

            if os.path.exists(config_file):
                # 读取配置文件
                with open(config_file, 'rb') as f:
                    self.load_config = pickle.load(f)

                # 解析配置文件中的字段
                input_size = self.load_config.get('input_size')
                hidden_sizes = self.load_config.get('hidden_sizes')
                output_size = self.load_config.get('output_size')
                activation = self.load_config.get('activation')

                # 加载模型
                self.loaded_model = load_model(model_file, input_size, hidden_sizes, output_size, activation)
                self.ui.pushButtonPrediction.setEnabled(True)
                self.ui.pushButtonBatchPrediction.setEnabled(True)  # 同时启用批量预测按钮
            else:
                QMessageBox.warning(self, "警告", "缺少配置文件！")
                return

        pass

    # Prediction 预测
    def onPrediction(self):
        try:
            # 使用 json.loads 将字符串转换为数组
            data = json.loads(self.ui.lineEditPredictionData.text())
        except json.JSONDecodeError:
            print("输入字符串不是有效的 JSON 格式。")
            return None
        test_data = [data]
        predictions = predict(self.loaded_model, test_data, self.load_config['scaler_x_std'],
                              self.load_config['scaler_y_std'])
        self.ui.textBrowserPredictionInfo.append(f'{predictions}')
        pass

    def update_loss_plot(self, epochs, losses):
        """更新损失曲线"""
        self.ax_loss.clear()
        self.ax_loss.plot(epochs, losses, 'b-')
        self.ax_loss.set_title('Training Loss')
        self.ax_loss.set_xlabel('Epoch')
        self.ax_loss.set_ylabel('Loss')
        self.ax_loss.grid(True)
        self.canvas.draw()

    def update_training_plots(self, metrics):
        """更新损失曲线"""
        self.ax_loss.clear()
        self.ax_loss.plot(metrics['epochs'], metrics['loss_values'], 'b-')
        self.ax_loss.set_title('Training Loss')
        self.ax_loss.set_xlabel('Epoch')
        self.ax_loss.set_ylabel('Loss')
        self.ax_loss.grid(True)
        self.canvas.draw()

    def show_context_menu(self, pos):
        """显示右键菜单"""
        # 获取点击位置的列索引
        column = self.ui.tableWidget.columnAt(pos.x())
        if column >= 0:  # 确保点击在有效列上
            self.current_column = column  # 保存当前选中的列
            global_pos = self.ui.tableWidget.mapToGlobal(pos)
            self.context_menu.exec_(global_pos)

    def set_as_input(self):
        """将选中列设置为输入变量"""
        if hasattr(self, 'current_column'):
            col_index = self.current_column
            if col_index not in self.selected_outputs:  # 确保不是输出变量
                if col_index not in self.selected_inputs:
                    self.selected_inputs.append(col_index)
                    # 对输入变量列表排序
                    self.selected_inputs.sort()
                    # 更新输入变量显示
                    self.ui.lineEditInput.setText(str(self.selected_inputs))
                    # 高亮显示输入列
                    self.highlight_column(col_index, 'input')
            else:
                QMessageBox.warning(self, "警告", "该列已被设置为输出变量！")

    def set_as_output(self):
        """将选中列设置为输出变量"""
        if hasattr(self, 'current_column'):
            col_index = self.current_column
            if col_index not in self.selected_inputs:  # 确保不是输入变量
                if col_index not in self.selected_outputs:
                    self.selected_outputs.append(col_index)
                    # 对输出变量列表排序
                    self.selected_outputs.sort()
                    # 更新输出变量显示
                    self.ui.lineEditOutput.setText(str(self.selected_outputs))
                    # 高亮显示输出列
                    self.highlight_column(col_index, 'output')
            else:
                QMessageBox.warning(self, "警告", "该列已被设置为输入变量！")

    def highlight_column(self, column, var_type):
        """高亮显示选中的列"""
        for row in range(self.ui.tableWidget.rowCount()):
            item = self.ui.tableWidget.item(row, column)
            if item:
                if var_type == 'input':
                    item.setBackground(QtGui.QColor(200, 255, 200))  # 浅绿色表示输入
                else:
                    item.setBackground(QtGui.QColor(255, 200, 200))  # 浅红色表示输出

    def clear_column_selection(self):
        """清除选中列的选择状态"""
        if hasattr(self, 'current_column'):
            col_index = self.current_column

            # 从输入变量列表中移除
            if col_index in self.selected_inputs:
                self.selected_inputs.remove(col_index)
                self.ui.lineEditInput.setText(str(self.selected_inputs))

            # 从输出变量列表中移除
            if col_index in self.selected_outputs:
                self.selected_outputs.remove(col_index)
                self.ui.lineEditOutput.setText(str(self.selected_outputs))

            # 清除高亮显示
            for row in range(self.ui.tableWidget.rowCount()):
                item = self.ui.tableWidget.item(row, col_index)
                if item:
                    item.setBackground(QtGui.QColor(255, 255, 255))  # 恢复白色背景

    def onBatchPrediction(self):
        """批量预测功能"""
        if not hasattr(self, 'loaded_model'):
            QMessageBox.warning(self, "警告", "请先加载模型！")
            return

        # 选择Excel文件
        options = QFileDialog.Options()
        options |= QFileDialog.DontUseNativeDialog
        fileName, _ = QFileDialog.getOpenFileName(self, "选择预测数据文件", "",
                                                  "Excel Files (*.xls *.xlsx)", options=options)

        if not fileName:
            return

        try:
            # 读取Excel文件
            pred_data = pd.read_excel(fileName)

            # 显示数据预览对话框
            preview_dialog = DataPreviewDialog(pred_data, self.load_config['input_size'], self)
            if preview_dialog.exec_() == QDialog.Accepted:
                # 获取选择的行索引和列索引
                selected_rows = preview_dialog.get_selected_rows()
                selected_columns = preview_dialog.get_selected_columns()

                if not selected_rows or not selected_columns:
                    QMessageBox.warning(self, "警告", "请选择要预测的数据行和输入列！")
                    return

                # 提取选中行和列的数据
                test_data = pred_data.iloc[selected_rows, selected_columns].values

                # 执行预测
                predictions = predict(self.loaded_model, test_data,
                                      self.load_config['scaler_x_std'],
                                      self.load_config['scaler_y_std'])

                # 显示预测结果
                self.ui.textBrowserPredictionInfo.append("\n批量预测结果:")
                for i, pred in enumerate(predictions):
                    self.ui.textBrowserPredictionInfo.append(
                        f"行 {selected_rows[i] + 1}: {pred}")

                # 询问是否保存预测结果
                reply = QMessageBox.question(self, '保存结果',
                                             '是否要保存预测结果？',
                                             QMessageBox.Yes | QMessageBox.No)

                if reply == QMessageBox.Yes:
                    self.save_prediction_results(pred_data, selected_rows,
                                                 selected_columns, predictions)

        except Exception as e:
            QMessageBox.critical(self, "错误", f"预测过程出错：{str(e)}")

    def save_prediction_results(self, original_data, selected_rows, selected_columns, predictions):
        """保存预测结果到Excel文件"""
        try:
            # 创建一个新的DataFrame
            result_df = pd.DataFrame()

            # 添加输入变量列，使用原始的列名和数据
            for col_idx in selected_columns:
                col_name = original_data.columns[col_idx]  # 获取原始列名
                result_df[col_name] = original_data.iloc[selected_rows, col_idx]  # 使用原始数据

            # 添加预测结果列
            for i in range(predictions.shape[1]):
                result_df[f'预测结果_{i + 1}'] = predictions[:, i]

            # 选择保存路径
            save_path, _ = QFileDialog.getSaveFileName(self, "保存预测结果", "",
                                                       "Excel Files (*.xlsx)")

            if save_path:
                # 保存数据到Excel
                result_df.to_excel(save_path, index=False)
                QMessageBox.information(self, "成功", "预测结果已保存！")

                # 在预测信息框中显示保存的文件路径
                self.ui.textBrowserPredictionInfo.append(f"\n预测结果已保存至: {save_path}")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"保存结果时出错：{str(e)}")


class DataPreviewDialog(QDialog):
    """数据预览和选择对话框"""

    def __init__(self, data, input_size, parent=None):
        super().__init__(parent)
        self.data = data
        self.input_size = input_size
        self.selected_rows = []
        self.selected_inputs = []  # 存储选择的输入列
        self.setup_ui()

    def setup_ui(self):
        self.setWindowTitle("选择预测数据")
        self.setMinimumSize(800, 600)

        layout = QVBoxLayout(self)

        # 添加说明标签
        label = QLabel(
            f"1. Please right-click to select {self.input_size} input variable columns\n2. Select data rows for prediction")
        layout.addWidget(label)

        # 创建表格
        self.table = QTableWidget()
        self.table.setColumnCount(len(self.data.columns))
        self.table.setRowCount(len(self.data))

        # 设置表头
        column_names = self.data.columns.tolist()
        formatted_column_names = [f"{i}: {name}" for i, name in enumerate(column_names)]
        self.table.setHorizontalHeaderLabels(formatted_column_names)

        # 填充数据
        for i in range(len(self.data)):
            for j in range(len(self.data.columns)):
                item = QTableWidgetItem(str(self.data.iloc[i, j]))
                self.table.setItem(i, j, item)

        # 允许多行选择
        self.table.setSelectionMode(QAbstractItemView.MultiSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)

        # 添加右键菜单
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.show_context_menu)

        # 创建右键菜单
        self.context_menu = QMenu(self)
        self.action_set_input = self.context_menu.addAction("Set as Input")
        self.action_clear = self.context_menu.addAction("Clear Selection")

        # 连接动作信号
        self.action_set_input.triggered.connect(self.set_as_input)
        self.action_clear.triggered.connect(self.clear_column_selection)

        layout.addWidget(self.table)

        # 显示已选择的输入列
        self.input_label = QLabel("Selected input columns: []")
        layout.addWidget(self.input_label)

        # 添加按钮
        button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def show_context_menu(self, pos):
        """显示右键菜单"""
        # 获取点击位置的列索引
        column = self.table.columnAt(pos.x())
        if column >= 0:  # 确保点击在有效列上
            self.current_column = column
            global_pos = self.table.mapToGlobal(pos)
            self.context_menu.exec_(global_pos)

    def set_as_input(self):
        """将选中列设置为输入变量"""
        if hasattr(self, 'current_column'):
            col_index = self.current_column
            if col_index not in self.selected_inputs:
                if len(self.selected_inputs) < self.input_size:
                    self.selected_inputs.append(col_index)
                    self.selected_inputs.sort()  # 排序
                    self.input_label.setText(f"Selected input columns: {self.selected_inputs}")
                    self.highlight_column(col_index)
                else:
                    QMessageBox.warning(self, "警告", f"最多只能选择{self.input_size}个输入变量！")

    def clear_column_selection(self):
        """清除选中列的选择状态"""
        if hasattr(self, 'current_column'):
            col_index = self.current_column
            if col_index in self.selected_inputs:
                self.selected_inputs.remove(col_index)
                self.input_label.setText(f"Selected input columns: {self.selected_inputs}")
                self.clear_highlight_column(col_index)

    def highlight_column(self, column):
        """高亮显示选中的列"""
        for row in range(self.table.rowCount()):
            item = self.table.item(row, column)
            if item:
                item.setBackground(QtGui.QColor(200, 255, 200))  # 浅绿色表示输入

    def clear_highlight_column(self, column):
        """清除列的高亮显示"""
        for row in range(self.table.rowCount()):
            item = self.table.item(row, column)
            if item:
                item.setBackground(QtGui.QColor(255, 255, 255))  # 恢复白色背景

    def get_selected_rows(self):
        """获取选中的行索引"""
        return sorted(set(item.row() for item in self.table.selectedItems()))

    def get_selected_columns(self):
        """返回选择的输入列索引"""
        return self.selected_inputs

    def accept(self):
        """确认选择前的验证"""
        if len(self.selected_inputs) != self.input_size:
            QMessageBox.warning(self, "警告",
                                f"请选择{self.input_size}个输入变量！当前已选择{len(self.selected_inputs)}个")
            return

        selected_rows = self.get_selected_rows()
        if not selected_rows:
            QMessageBox.warning(self, "警告", "请至少选择一行数据！")
            return

        super().accept()