"""
数据加载模块
负责从CSV文件加载电影数据，并进行数据清洗和预处理
"""

import pandas as pd
import os
import re


class DataLoader:
    """数据加载器类"""
    
    def __init__(self, csv_path: str):
        """
        初始化数据加载器
        
        Args:
            csv_path: CSV文件路径
        """
        self.csv_path = csv_path
        self.data = None
    
    def load_data(self, sample_size: int = None):
        """
        加载CSV数据
        
        Args:
            sample_size: 如果指定，则随机采样指定数量的数据（用于快速调试）
        
        Returns:
            DataFrame: 包含Title, Genre, Plot三列的数据框
        """
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"数据文件不存在: {self.csv_path}")
        
        # 读取CSV文件，只读取需要的三列
        print(f"正在加载数据文件: {self.csv_path}")
        df = pd.read_csv(self.csv_path, usecols=['Title', 'Genre', 'Plot'])
        
        # 去除缺失值
        print(f"原始数据量: {len(df)}")
        df = df.dropna(subset=['Title', 'Genre', 'Plot'])
        print(f"清洗后数据量: {len(df)}")
        
        # 数据采样（如果指定了采样大小）
        if sample_size is not None and sample_size < len(df):
            df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
            print(f"采样后数据量: {len(df)}")
        
        # 文本预处理：清洗Plot列
        df['Plot'] = df['Plot'].apply(self._clean_text)
        
        self.data = df
        return df
    
    def _clean_text(self, text: str) -> str:
        """
        清洗文本数据
        
        Args:
            text: 原始文本
        
        Returns:
            str: 清洗后的文本
        """
        if pd.isna(text):
            return ""
        
        # 转换为字符串
        text = str(text)
        
        # 去除多余的换行符和空白字符
        text = re.sub(r'\s+', ' ', text)
        
        # 去除首尾空白
        text = text.strip()
        
        return text
    
    def get_data(self):
        """
        获取已加载的数据
        
        Returns:
            DataFrame: 数据框
        """
        if self.data is None:
            raise ValueError("数据尚未加载，请先调用 load_data() 方法")
        return self.data

