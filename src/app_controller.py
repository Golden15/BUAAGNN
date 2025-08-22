"""
应用控制器，负责协调整个应用
"""
from data_controller import DataController
from model_controller import ModelController
from app_config import AppConfig

class AppController:
    """
    应用控制器类，负责协调整个应用
    """
    
    def __init__(self):
        """
        初始化应用控制器
        """
        self.data_controller = DataController()
        self.model_controller = ModelController()
        self.app_config = AppConfig()
        self.current_model = None
        self.scaler_x = None
        self.scaler_y = None
    
    def load_data(self, file_path, input_columns, output_columns):
        """
        加载数据
        :param file_path: 数据文件路径
        :param input_columns: 输入列索引
        :param output_columns: 输出列索引
        :return: 加载的数据
        """
        try:
            return self.data_controller.load_data(file_path, input_columns, output_columns)
        except Exception as e:
            raise Exception(f"加载数据失败: {str(e)}")
    
    def augment_data(self, methods=None, num_augments=5):
        """
        增强数据
        :param methods: 增强方法列表
        :param num_augments: 每种方法生成的新样本数量
        :return: 增强后的输入和输出数据
        """
        return self.data_controller.augment_data(methods, num_augments)
    
    def create_model(self, config_name=None, config=None):
        """
        创建模型
        :param config_name: 配置名称
        :param config: 配置字典
        :return: 创建的模型
        """
        try:
            self.current_model = self.model_controller.create_model(config_name, config)
            return self.current_model
        except Exception as e:
            raise Exception(f"创建模型失败: {str(e)}")
    
    def train_model(self, train_x, train_y, text_browser=None, plot_loss_signal=None):
        """
        训练模型
        :param train_x: 训练输入数据
        :param train_y: 训练输出数据
        :param text_browser: 文本浏览器，用于显示训练日志
        :param plot_loss_signal: 绘图信号，用于更新损失曲线
        :return: 训练指标
        """
        if self.current_model is None:
            raise Exception("模型未创建")
            
        try:
            # 创建训练配置
            train_config = {
                'text_browser': text_browser,
                'plot_loss_signal': plot_loss_signal
            }
            
            # 调用模型控制器的训练方法
            metrics = self.model_controller.train_model(
                self.current_model,
                train_x,
                train_y,
                **train_config
            )
            return metrics
        except Exception as e:
            raise Exception(f"训练模型失败: {str(e)}")
    
    def predict(self, input_data, batch=False):
        """
        预测
        :param input_data: 输入数据
        :param batch: 是否批量预测
        :return: 预测结果
        """
        if self.current_model is None:
            raise Exception("模型未加载或训练")
            
        try:
            # 标准化输入数据
            if self.scaler_x is not None:
                input_data = self.scaler_x.transform(input_data)
                
            # 预测
            predictions = self.model_controller.predict(self.current_model, input_data)
            
            # 反标准化输出数据
            if self.scaler_y is not None:
                predictions = self.scaler_y.inverse_transform(predictions)
                
            return predictions
        except Exception as e:
            raise Exception(f"预测失败: {str(e)}")
    
    def save_model(self, model_name):
        """
        保存模型
        :param model_name: 模型名称
        :return: 模型文件路径
        """
        if self.current_model is None:
            raise Exception("没有可保存的模型")
            
        try:
            return self.model_controller.save_model(self.current_model, model_name)
        except Exception as e:
            raise Exception(f"保存模型失败: {str(e)}")
    
    def load_model(self, model_name):
        """
        加载模型
        :param model_name: 模型名称
        :return: 加载的模型
        """
        try:
            self.current_model = self.model_controller.load_model(model_name)
            return self.current_model
        except Exception as e:
            raise Exception(f"加载模型失败: {str(e)}")
    
    def get_original_data(self):
        """
        获取原始数据
        :return: 原始输入和输出数据
        """
        try:
            return self.data_controller.get_original_data()
        except Exception as e:
            raise Exception(f"获取原始数据失败: {str(e)}")
    
    def get_standardized_data(self):
        """
        获取标准化后的数据
        :return: 标准化后的输入和输出数据，以及对应的标准化器
        """
        try:
            input_data, output_data, self.scaler_x, self.scaler_y = self.data_controller.get_standardized_data()
            return input_data, output_data
        except Exception as e:
            raise Exception(f"获取标准化数据失败: {str(e)}")
    
    def get_augmented_data(self):
        """
        获取增强后的数据
        :return: 增强后的输入和输出数据
        """
        return self.data_controller.get_augmented_data()
    
    def get_column_names(self):
        """
        获取列名
        :return: 输入和输出列名
        """
        return self.data_controller.get_column_names()
    
    def get_recent_files(self):
        """
        获取最近使用的文件
        :return: 文件路径列表
        """
        return self.data_controller.get_recent_files()
    
    def list_models(self):
        """
        列出所有保存的模型
        :return: 模型名称列表
        """
        return self.model_controller.list_models()
    
    def list_configs(self):
        """
        列出所有配置
        :return: 配置名称列表
        """
        return self.model_controller.list_configs()
    
    def get_config(self, config_name):
        """
        获取配置
        :param config_name: 配置名称
        :return: 配置字典
        """
        return self.model_controller.get_config(config_name) 