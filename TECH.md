# 🛠️ 技术文档

本文档详细介绍了电影混合检索系统的技术实现、架构设计和技术选型。

## 📋 目录

- [系统架构](#系统架构)
- [技术栈](#技术栈)
- [核心算法](#核心算法)
- [系统设计](#系统设计)
- [性能优化](#性能优化)
- [扩展性设计](#扩展性设计)

---

## 🏗️ 系统架构

### 整体架构

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit Web界面                     │
│  (用户交互、参数配置、结果展示)                           │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│                 应用层 (app.py)                          │
│  • 页面配置与路由                                       │
│  • Session状态管理                                      │
│  • 用户交互处理                                         │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│             搜索引擎核心层 (search_engine.py)            │
│  ┌──────────────┐         ┌──────────────┐             │
│  │  BM25检索    │         │  语义检索     │             │
│  │  (关键词匹配) │         │ (向量相似度)   │             │
│  └──────────────┘         └──────────────┘             │
│           │                      │                      │
│           └──────────┬───────────┘                      │
│                      │                                  │
│              ┌───────▼────────┐                        │
│              │   混合检索融合   │                        │
│              │   (加权分数)     │                        │
│              └─────────────────┘                        │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│             数据加载层 (data_loader.py)                  │
│  • CSV数据读取                                          │
│  • 数据清洗与预处理                                      │
│  • 数据采样支持                                         │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│                   数据存储层                             │
│  • 原始数据: wiki_movie_plots_deduped.csv              │
│  • 索引文件: indices/                                   │
│    - BM25索引 (pickle)                                 │
│    - FAISS向量索引                                     │
│    - 嵌入向量矩阵 (numpy)                               │
│    - 元数据 (数据大小等)                                 │
└─────────────────────────────────────────────────────────┘
```

### 数据流

1. **索引构建流程**：
   ```
   原始数据 → 数据清洗 → 文本合并 → 
   ├─→ BM25分词索引
   └─→ 向量化 → FAISS索引构建 → 持久化保存
   ```

2. **搜索查询流程**：
   ```
   用户查询 → 
   ├─→ BM25检索 → 关键词匹配分数
   ├─→ 向量化 → FAISS检索 → 语义相似度分数
   └─→ 分数融合 → 结果排序 → 返回Top-K
   ```

---

## 🔧 技术栈

### 核心技术

#### 1. Python 3.9+

**选型理由**：
- 丰富的科学计算和机器学习生态系统
- 优秀的文本处理库支持
- Streamlit等Web框架的成熟支持

#### 2. Pandas

**用途**：
- CSV数据读取和清洗
- DataFrame数据结构管理
- 数据采样和筛选

**关键操作**：
```python
# 数据加载
df = pd.read_csv(csv_path, usecols=['Title', 'Genre', 'Plot'])
# 数据清洗
df = df.dropna(subset=['Title', 'Genre', 'Plot'])
# 数据采样
df = df.sample(n=sample_size, random_state=42)
```

#### 3. rank-bm25

**用途**：实现BM25关键词检索算法

**特点**：
- 轻量级、高效的BM25实现
- 支持自定义分词
- 计算速度快，适合大规模文本检索

**原理**：基于词频(TF)和逆文档频率(IDF)的相关性评分算法

#### 4. sentence-transformers

**用途**：将文本转换为高维向量表示（文本嵌入）

**模型选择**：`all-MiniLM-L6-v2`

**选型理由**：
- **轻量级**：模型大小约90MB，加载速度快
- **性能优秀**：在多个语义相似度任务上表现良好
- **维度适中**：384维向量，平衡精度和存储
- **速度快**：推理速度快，适合实时检索

**模型特点**：
- 基于Transformer架构
- 在大型语料库上预训练
- 能够理解语义相似性，而不仅仅是字面匹配

#### 5. FAISS (Facebook AI Similarity Search)

**用途**：高效的向量相似度搜索

**索引类型**：`IndexFlatIP` (内积索引)

**选型理由**：
- **高性能**：Facebook开发的向量检索库，优化程度高
- **支持大规模数据**：可处理百万级向量
- **内存高效**：支持多种索引类型，可根据需求选择
- **快速查询**：内积索引适合归一化向量，查询速度快

**为什么选择内积索引**：
- sentence-transformers生成的向量已经归一化
- 归一化向量的内积等于余弦相似度
- 比L2距离计算更快

#### 6. Streamlit

**用途**：构建交互式Web应用

**特点**：
- **快速开发**：纯Python实现，无需前端知识
- **交互性强**：内置丰富的交互组件
- **实时更新**：支持热重载和状态管理
- **易于部署**：支持一键部署到云平台

---

## 🧮 核心算法

### 1. BM25 检索算法

#### 算法原理

BM25 (Best Matching 25) 是一种基于概率的信息检索算法，是TF-IDF的改进版本。

**公式**：
```
BM25(q, d) = Σ IDF(qi) × (f(qi, d) × (k1 + 1)) / (f(qi, d) + k1 × (1 - b + b × |d|/avgdl))
```

其中：
- `q`: 查询词
- `d`: 文档
- `f(qi, d)`: 词qi在文档d中的词频
- `IDF(qi)`: 词qi的逆文档频率
- `k1`, `b`: 调优参数（rank-bm25默认值：k1=1.5, b=0.75）
- `|d|`: 文档长度
- `avgdl`: 平均文档长度

#### 实现细节

```python
# 1. 文本分词（简单空格分词）
tokenized_corpus = [doc.lower().split() for doc in corpus]

# 2. 构建BM25索引
bm25_index = BM25Okapi(tokenized_corpus)

# 3. 查询
tokenized_query = query.lower().split()
scores = bm25_index.get_scores(tokenized_query)
```

**优点**：
- 考虑了词频的饱和效应（词频越高，边际收益递减）
- 考虑了文档长度归一化（避免长文档的优势）
- 计算速度快，适合实时检索

**缺点**：
- 仅基于关键词匹配，无法理解语义
- 对同义词和语义相似性不敏感

### 2. 语义检索算法

#### 算法原理

语义检索基于深度学习的文本嵌入技术：

1. **文本向量化**：使用预训练的Transformer模型将文本转换为高维向量
2. **向量相似度计算**：使用余弦相似度或内积计算查询向量和文档向量的相似度
3. **排序返回**：按相似度分数排序，返回Top-K结果

#### 实现细节

```python
# 1. 加载预训练模型
encoder = SentenceTransformer('all-MiniLM-L6-v2')

# 2. 生成文档向量（索引构建时）
embeddings = encoder.encode(corpus, batch_size=32)

# 3. 归一化向量（用于内积计算）
faiss.normalize_L2(embeddings)

# 4. 构建FAISS索引
faiss_index = faiss.IndexFlatIP(384)  # 384维
faiss_index.add(embeddings)

# 5. 查询
query_embedding = encoder.encode([query])[0]
faiss.normalize_L2(query_embedding.reshape(1, -1))
scores, indices = faiss_index.search(query_embedding, top_k)
```

**优点**：
- 能够理解语义相似性
- 对同义词和语义相关词敏感
- 支持多语言查询

**缺点**：
- 计算成本较高（需要模型推理）
- 对精确关键词匹配的支持不如BM25
- 需要预先构建向量索引

### 3. 混合检索算法

#### 算法原理

混合检索结合了BM25和语义检索的优势，通过加权融合两种方法的分数。

**融合公式**：
```
hybrid_score = α × semantic_score + (1 - α) × bm25_score
```

其中：
- `α`: 语义检索权重（0-1之间）
- `semantic_score`: 语义检索分数
- `bm25_score`: BM25检索分数

#### 分数归一化

由于两种方法的分数范围不同，需要先归一化：

1. **BM25分数归一化**（到[0, 1]）：
   ```python
   bm25_scores = (bm25_scores - bm25_scores.min()) / 
                 (bm25_scores.max() - bm25_scores.min() + 1e-8)
   ```

2. **语义检索分数**（内积相似度，范围约[-1, 1]）：
   - 如果向量已归一化，内积范围在[-1, 1]
   - 通常不需要额外归一化，或可以映射到[0, 1]

#### 实现流程

```python
# 1. 分别获取BM25和语义检索分数
bm25_scores = bm25_index.get_scores(tokenized_query)
semantic_scores, semantic_indices = faiss_index.search(query_embedding, len(data))

# 2. BM25分数归一化
bm25_scores_normalized = normalize(bm25_scores)

# 3. 创建语义分数映射
semantic_score_map = {idx: score for idx, score in zip(indices, semantic_scores)}

# 4. 混合分数计算
for idx in range(len(data)):
    hybrid_score = alpha * semantic_score_map.get(idx, 0.0) + \
                   (1 - alpha) * bm25_scores_normalized[idx]

# 5. 排序返回Top-K
sorted_results = sort_by_score(hybrid_scores)[:top_k]
```

**权重选择建议**：
- `α = 0.0`：纯BM25检索（关键词精确匹配）
- `α = 0.5`：平衡两种方法（推荐默认值）
- `α = 1.0`：纯语义检索（语义理解）

---

## 🎯 系统设计

### 1. 模块化设计

系统采用清晰的模块化设计，各模块职责明确：

- **data_loader.py**: 数据加载和预处理，单一职责
- **search_engine.py**: 检索逻辑封装，支持多种检索模式
- **app.py**: UI和交互逻辑，与业务逻辑分离

### 2. 索引持久化策略

#### 索引文件设计

- **bm25_index.pkl**: BM25索引对象（包含分词后的语料库）
- **faiss_index.bin**: FAISS向量索引（二进制格式）
- **embeddings.npy**: 原始嵌入向量矩阵（用于验证和调试）
- **metadata.pkl**: 元数据（数据大小、构建时间等）

#### 索引验证机制

```python
def _indices_exist(self) -> bool:
    # 1. 检查文件是否存在
    if not all_files_exist():
        return False
    
    # 2. 验证索引大小与数据大小匹配
    metadata = load_metadata()
    if metadata['data_size'] != len(self.data):
        return False  # 索引不匹配，需要重新构建
    
    return True
```

**好处**：
- 防止索引与数据不一致导致的错误
- 支持数据变更后自动重建索引
- 提高系统健壮性

### 3. 错误处理

系统实现了完善的错误处理机制：

- **数据加载错误**：文件不存在、格式错误等
- **索引构建错误**：内存不足、模型下载失败等
- **搜索错误**：索引未构建、查询格式错误等
- **边界检查**：防止索引越界、空结果处理等

### 4. 性能优化

#### 批量处理

```python
# 向量生成使用批量处理，提高效率
batch_size = 32
for i in range(0, len(corpus), batch_size):
    batch = corpus[i:i+batch_size]
    batch_embeddings = encoder.encode(batch, show_progress_bar=False)
```

#### 索引缓存

- 索引构建后持久化保存
- 下次启动直接加载，无需重新构建
- 显著减少启动时间

#### 向量归一化

- 预先归一化向量，避免查询时重复计算
- 使用FAISS的高效内积计算

---

## ⚡ 性能优化

### 1. 向量化优化

- **批量编码**：使用batch_size=32进行批量处理，充分利用GPU/CPU并行能力
- **进度显示**：每100个batch显示进度，提升用户体验
- **内存管理**：使用numpy数组存储，节省内存

### 2. 检索优化

- **FAISS索引**：使用高效的向量索引结构，查询复杂度O(n) → O(log n)
- **Top-K限制**：只返回最相关的K个结果，减少后续处理
- **分数缓存**：混合检索中复用BM25和语义检索分数

### 3. 存储优化

- **索引压缩**：FAISS使用二进制格式，存储效率高
- **向量精度**：使用float32而非float64，减少50%存储空间
- **元数据分离**：将元数据单独存储，便于快速验证

### 4. 用户体验优化

- **异步加载**：使用Streamlit的spinner组件，显示加载状态
- **错误提示**：友好的错误信息，帮助用户理解问题
- **参数调整**：支持实时调整检索参数，即时查看效果

---

## 🔄 扩展性设计

### 1. 模型替换

系统支持替换不同的Sentence-Transformers模型：

```python
# 在MovieSearchEngine初始化时指定
engine = MovieSearchEngine(data, model_name='paraphrase-multilingual-MiniLM-L12-v2')
```

**常用模型选择**：
- **轻量级**：`all-MiniLM-L6-v2` (90MB, 384维)
- **平衡**：`all-mpnet-base-v2` (420MB, 768维)
- **多语言**：`paraphrase-multilingual-MiniLM-L12-v2` (420MB, 384维)

### 2. 检索方法扩展

可以轻松添加新的检索方法：

```python
def search(self, query, method='hybrid', ...):
    if method == 'new_method':
        # 实现新的检索逻辑
        pass
```

### 3. 数据源扩展

`DataLoader`可以扩展支持多种数据源：

- 数据库连接（MySQL、PostgreSQL等）
- API数据获取
- 实时数据流

### 4. 部署扩展

- **Docker化**：可以容器化部署
- **云平台部署**：支持Streamlit Cloud、AWS、Azure等
- **API化**：可以封装为REST API服务

---

## 🔍 技术选型对比

### BM25 vs TF-IDF

| 特性 | BM25 | TF-IDF |
|------|------|--------|
| 词频饱和处理 | ✅ | ❌ |
| 文档长度归一化 | ✅ | 部分 |
| 性能 | 高 | 高 |
| 实现复杂度 | 中等 | 低 |

**选择BM25**：更好的检索效果，尤其是对长文档的处理

### FAISS vs 其他向量库

| 特性 | FAISS | Milvus | Elasticsearch |
|------|-------|--------|---------------|
| 轻量级 | ✅ | ❌ | ❌ |
| 部署简单 | ✅ | 复杂 | 中等 |
| 性能 | 高 | 高 | 中等 |
| 功能丰富度 | 中等 | 高 | 高 |

**选择FAISS**：适合中小规模项目，部署简单，性能优秀

### Streamlit vs Flask/FastAPI

| 特性 | Streamlit | Flask/FastAPI |
|------|-----------|---------------|
| 开发速度 | 快 | 慢 |
| 交互组件 | 丰富 | 需要前端开发 |
| 部署 | 简单 | 需要前后端分离 |
| 定制化 | 有限 | 高 |

**选择Streamlit**：快速原型开发，适合数据科学项目

---

## 📊 性能指标

### 索引构建时间

- **BM25索引**：~1秒（34886条数据）
- **向量生成**：~5-10分钟（34886条数据，batch_size=32）
- **FAISS索引构建**：~1秒

### 查询性能

- **BM25检索**：<10ms（单次查询）
- **语义检索**：~50-100ms（包含向量化+搜索）
- **混合检索**：~100-150ms

### 内存占用

- **模型加载**：~200MB（sentence-transformers）
- **向量存储**：~50MB（34886条，384维，float32）
- **索引结构**：~10MB（BM25 + FAISS）

---

## 🚀 未来改进方向

1. **分布式索引**：支持大规模数据的分片索引
2. **增量更新**：支持索引的增量更新，无需全量重建
3. **缓存机制**：查询结果缓存，提升重复查询速度
4. **评估指标**：添加检索效果评估（MRR、NDCG等）
5. **用户反馈**：支持用户反馈学习，优化检索效果
6. **多模态检索**：扩展到图像、视频等多模态数据

---

## 📚 参考资料

- [BM25算法详解](https://en.wikipedia.org/wiki/Okapi_BM25)
- [Sentence-Transformers文档](https://www.sbert.net/)
- [FAISS文档](https://github.com/facebookresearch/faiss)
- [Streamlit文档](https://docs.streamlit.io/)

---

**文档版本**: v1.0  
**最后更新**: 2024-12-15

