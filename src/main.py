"""
主程序入口，负责启动应用
"""
import sys
import os
from PyQt5.QtWidgets import QApplication

from UI_GNNWindow import UI_GNNWindow
from app_controller import AppController
from logger import Logger

def main():
    """
    主函数
    """
    # 初始化日志
    logger = Logger()
    logger.info("应用启动")
    
    # 创建应用
    app = QApplication(sys.argv)
    
    # 创建控制器
    controller = AppController()
    
    # 创建主窗口
    window = UI_GNNWindow()
    
    # 设置控制器
    window.controller = controller
    
    # 显示窗口
    window.show()
    
    # 运行应用
    sys.exit(app.exec_())

if __name__ == "__main__":
    main() 