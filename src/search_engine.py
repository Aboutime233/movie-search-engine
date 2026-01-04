"""
混合检索搜索引擎核心模块
支持BM25关键词检索、语义检索和混合检索
"""

import os
import pickle
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict

# 配置 HuggingFace 镜像源（如果环境变量未设置）
if 'HF_ENDPOINT' not in os.environ:
    # 使用 HuggingFace 中国镜像源
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import faiss


class MovieSearchEngine:
    """电影搜索引擎类"""
    
    def __init__(self, data: pd.DataFrame, model_name: str = 'all-MiniLM-L6-v2'):
        """
        初始化搜索引擎
        
        Args:
            data: 包含Title, Genre, Plot的数据框
            model_name: Sentence-Transformers模型名称
        """
        self.data = data.reset_index(drop=True)
        self.model_name = model_name
        
        # 初始化模型和索引
        self.bm25_index = None
        self.faiss_index = None
        self.encoder = None
        self.tokenized_corpus = None
        self.embeddings = None
        
        # 索引文件路径
        self.index_dir = "indices"
        self.bm25_index_path = os.path.join(self.index_dir, "bm25_index.pkl")
        self.faiss_index_path = os.path.join(self.index_dir, "faiss_index.bin")
        self.embeddings_path = os.path.join(self.index_dir, "embeddings.npy")
        self.metadata_path = os.path.join(self.index_dir, "metadata.pkl")
        
        # 创建索引目录
        os.makedirs(self.index_dir, exist_ok=True)
    
    def build_indices(self, force_rebuild: bool = False):
        """
        构建BM25索引和FAISS向量索引
        
        Args:
            force_rebuild: 如果为True，强制重新构建索引（即使索引文件已存在）
        """
        # 检查是否已有索引文件
        if not force_rebuild and self._indices_exist():
            print("检测到已有索引文件，正在加载...")
            self._load_indices()
            return
        
        print("开始构建索引...")
        
        # 准备文本语料库（将Title, Genre, Plot合并）
        corpus = []
        for idx, row in self.data.iterrows():
            # 合并Title, Genre, Plot作为检索文本
            text = f"{row['Title']} {row['Genre']} {row['Plot']}"
            corpus.append(text)
        
        # 1. 构建BM25索引
        print("正在构建BM25索引...")
        self.tokenized_corpus = [doc.lower().split() for doc in corpus]
        self.bm25_index = BM25Okapi(self.tokenized_corpus)
        print("BM25索引构建完成")
        
        # 2. 构建语义检索索引（FAISS）
        print("正在加载Sentence-Transformer模型...")
        self.encoder = SentenceTransformer(self.model_name)
        print(f"模型加载完成: {self.model_name}")
        
        print("正在生成文本向量嵌入...")
        # 批量生成嵌入向量（提高效率）
        batch_size = 32
        self.embeddings = []
        for i in range(0, len(corpus), batch_size):
            batch = corpus[i:i+batch_size]
            batch_embeddings = self.encoder.encode(batch, show_progress_bar=False)
            self.embeddings.append(batch_embeddings)
            if (i // batch_size + 1) % 100 == 0:
                print(f"已处理 {i + len(batch)} / {len(corpus)} 条数据")
        
        self.embeddings = np.vstack(self.embeddings).astype('float32')
        print(f"向量嵌入生成完成，维度: {self.embeddings.shape}")
        
        # 构建FAISS索引
        print("正在构建FAISS索引...")
        dimension = self.embeddings.shape[1]
        # 使用内积索引（适合归一化后的向量）或L2距离索引
        # 这里使用内积索引，因为sentence-transformers的向量通常已经归一化
        self.faiss_index = faiss.IndexFlatIP(dimension)
        # 归一化向量（用于内积相似度计算）
        faiss.normalize_L2(self.embeddings)
        self.faiss_index.add(self.embeddings)
        print(f"FAISS索引构建完成，包含 {self.faiss_index.ntotal} 个向量")
        
        # 保存索引
        self._save_indices()
        print("索引保存完成")
    
    def _indices_exist(self) -> bool:
        """检查索引文件是否存在且与当前数据大小匹配"""
        if not (os.path.exists(self.bm25_index_path) and 
                os.path.exists(self.faiss_index_path) and
                os.path.exists(self.embeddings_path)):
            return False
        
        # 检查元数据，确认索引大小与数据大小匹配
        if os.path.exists(self.metadata_path):
            try:
                with open(self.metadata_path, 'rb') as f:
                    metadata = pickle.load(f)
                    saved_data_size = metadata.get('data_size', None)
                    if saved_data_size is not None and saved_data_size != len(self.data):
                        print(f"警告：索引文件对应的数据大小为 {saved_data_size}，当前数据大小为 {len(self.data)}，不匹配！")
                        return False
            except Exception as e:
                print(f"读取索引元数据时出错: {e}，将重新构建索引")
                return False
        
        return True
    
    def _save_indices(self):
        """保存索引到文件"""
        # 保存BM25索引
        with open(self.bm25_index_path, 'wb') as f:
            pickle.dump({
                'bm25_index': self.bm25_index,
                'tokenized_corpus': self.tokenized_corpus
            }, f)
        
        # 保存FAISS索引
        faiss.write_index(self.faiss_index, self.faiss_index_path)
        
        # 保存嵌入向量
        np.save(self.embeddings_path, self.embeddings)
        
        # 保存元数据（数据大小）
        with open(self.metadata_path, 'wb') as f:
            pickle.dump({
                'data_size': len(self.data)
            }, f)
    
    def _load_indices(self):
        """从文件加载索引"""
        # 加载BM25索引
        with open(self.bm25_index_path, 'rb') as f:
            bm25_data = pickle.load(f)
            self.bm25_index = bm25_data['bm25_index']
            self.tokenized_corpus = bm25_data['tokenized_corpus']
        
        # 加载FAISS索引
        self.faiss_index = faiss.read_index(self.faiss_index_path)
        
        # 加载嵌入向量
        self.embeddings = np.load(self.embeddings_path)
        
        # 加载模型
        self.encoder = SentenceTransformer(self.model_name)
    
    def search(self, query: str, method: str = 'hybrid', top_k: int = 10, 
               alpha: float = 0.5) -> List[Dict]:
        """
        执行搜索
        
        Args:
            query: 查询文本
            method: 检索方法，可选 'bm25', 'semantic', 'hybrid'
            top_k: 返回结果数量
            alpha: 混合检索的权重（0-1），alpha=0.5表示BM25和语义检索各占50%
                   仅在method='hybrid'时有效
        
        Returns:
            List[Dict]: 搜索结果列表，每个结果包含Title, Genre, Plot, Score
        """
        if method not in ['bm25', 'semantic', 'hybrid']:
            raise ValueError(f"不支持的检索方法: {method}")
        
        if self.bm25_index is None or self.faiss_index is None:
            raise ValueError("索引尚未构建，请先调用 build_indices() 方法")
        
        results = []
        
        if method == 'bm25':
            # BM25关键词检索
            tokenized_query = query.lower().split()
            scores = self.bm25_index.get_scores(tokenized_query)
            top_indices = np.argsort(scores)[::-1][:top_k]
            
            for idx in top_indices:
                results.append({
                    'index': int(idx),
                    'title': self.data.iloc[idx]['Title'],
                    'genre': self.data.iloc[idx]['Genre'],
                    'plot': self.data.iloc[idx]['Plot'],
                    'score': float(scores[idx])
                })
        
        elif method == 'semantic':
            # 语义检索
            query_embedding = self.encoder.encode([query])[0].astype('float32')
            query_embedding = query_embedding.reshape(1, -1)
            faiss.normalize_L2(query_embedding)
            
            # 搜索最相似的向量
            scores, indices = self.faiss_index.search(query_embedding, top_k)
            
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx < len(self.data):
                    results.append({
                        'index': int(idx),
                        'title': self.data.iloc[idx]['Title'],
                        'genre': self.data.iloc[idx]['Genre'],
                        'plot': self.data.iloc[idx]['Plot'],
                        'score': float(score)
                    })
        
        elif method == 'hybrid':
            # 混合检索：结合BM25和语义检索的分数
            # 1. BM25检索
            tokenized_query = query.lower().split()
            bm25_scores = self.bm25_index.get_scores(tokenized_query)
            # 归一化BM25分数到[0, 1]
            bm25_scores = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min() + 1e-8)
            
            # 2. 语义检索
            query_embedding = self.encoder.encode([query])[0].astype('float32')
            query_embedding = query_embedding.reshape(1, -1)
            faiss.normalize_L2(query_embedding)
            
            # 获取所有文档的相似度分数
            semantic_scores, semantic_indices = self.faiss_index.search(query_embedding, len(self.data))
            semantic_scores = semantic_scores[0]
            
            # 创建索引到分数的映射
            semantic_score_map = {}
            for score, idx in zip(semantic_scores, semantic_indices[0]):
                if idx < len(self.data):
                    semantic_score_map[int(idx)] = float(score)
            
            # 3. 混合分数：alpha * semantic + (1 - alpha) * bm25
            hybrid_scores = {}
            for idx in range(len(self.data)):
                semantic_score = semantic_score_map.get(idx, 0.0)
                bm25_score = bm25_scores[idx]
                hybrid_score = alpha * semantic_score + (1 - alpha) * bm25_score
                hybrid_scores[idx] = hybrid_score
            
            # 按混合分数排序
            sorted_indices = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
            
            for idx, score in sorted_indices:
                # 添加边界检查，确保索引有效
                if 0 <= idx < len(self.data):
                    results.append({
                        'index': int(idx),
                        'title': self.data.iloc[idx]['Title'],
                        'genre': self.data.iloc[idx]['Genre'],
                        'plot': self.data.iloc[idx]['Plot'],
                        'score': float(score)
                    })
        
        return results

