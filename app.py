"""
Streamlit Web应用主程序
提供电影搜索引擎的交互式界面
"""

import streamlit as st
import sys
import os
from pathlib import Path

# 添加src目录到路径
sys.path.append(str(Path(__file__).parent / "src"))

from data_loader import DataLoader
from search_engine import MovieSearchEngine


# 页面配置
st.set_page_config(
    page_title="电影混合检索系统",
    page_icon="🎬",
    layout="wide"
)

# 初始化session state
if 'search_engine' not in st.session_state:
    st.session_state.search_engine = None
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False


def load_data_and_build_indices(sample_size=None):
    """加载数据并构建索引"""
    try:
        with st.spinner("正在加载数据..."):
            # 加载数据
            data_path = "data/wiki_movie_plots_deduped.csv"
            loader = DataLoader(data_path)
            data = loader.load_data(sample_size=sample_size)
            
            # 构建搜索引擎
            with st.spinner("正在构建索引（首次运行可能需要几分钟）..."):
                engine = MovieSearchEngine(data)
                engine.build_indices()
            
            st.session_state.search_engine = engine
            st.session_state.data_loaded = True
            st.success(f"数据加载完成！共 {len(data)} 部电影")
            return True
    except Exception as e:
        st.error(f"加载数据时出错: {str(e)}")
        return False


def main():
    """主函数"""
    # 标题
    st.title("🎬 电影混合检索系统")
    st.markdown("基于维基百科电影剧情数据集的混合检索引擎")
    st.markdown("---")
    
    # 侧边栏配置
    with st.sidebar:
        st.header("⚙️ 系统配置")
        
        # 数据采样选项（用于快速调试）
        use_sample = st.checkbox("使用数据采样（快速调试）", value=False)
        sample_size = None
        if use_sample:
            sample_size = st.number_input("采样数量", min_value=100, max_value=100000, 
                                         value=1000, step=100)
        
        # 如果数据未加载，显示加载按钮
        if not st.session_state.data_loaded:
            if st.button("🚀 加载数据并构建索引", type="primary"):
                load_data_and_build_indices(sample_size)
        else:
            st.success("✅ 数据已加载")
            if st.button("🔄 重新加载数据"):
                st.session_state.data_loaded = False
                st.session_state.search_engine = None
                st.rerun()
        
        st.markdown("---")
        
        # 检索方法选择
        st.header("🔍 检索设置")
        search_method = st.radio(
            "选择检索方法",
            ["hybrid", "bm25", "semantic"],
            index=0,
            help="hybrid: 混合检索（BM25 + 语义检索）\n"
                 "bm25: 关键词检索\n"
                 "semantic: 语义检索"
        )
        
        # 混合检索权重（仅在hybrid模式下显示）
        if search_method == 'hybrid':
            alpha = st.slider(
                "语义检索权重 (α)",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.1,
                help="α=0.5 表示BM25和语义检索各占50%\n"
                     "α越大，语义检索权重越高"
            )
        else:
            alpha = 0.5
        
        # 结果数量
        top_k = st.number_input(
            "返回结果数量",
            min_value=1,
            max_value=50,
            value=10,
            step=1
        )
        
        st.markdown("---")
        st.markdown("### 📊 系统信息")
        if st.session_state.search_engine:
            st.info(f"索引状态: ✅ 已构建\n"
                   f"数据量: {len(st.session_state.search_engine.data)} 部电影")
    
    # 主搜索区域
    if not st.session_state.data_loaded:
        st.info("👈 请在左侧边栏点击「加载数据并构建索引」按钮开始使用")
        st.markdown("""
        ### 使用说明
        
        1. **首次使用**: 点击侧边栏的「加载数据并构建索引」按钮
           - 首次运行需要下载模型和构建索引，可能需要几分钟
           - 索引构建完成后会自动保存，下次启动可直接使用
        
        2. **检索方法**:
           - **Hybrid (混合检索)**: 结合BM25和语义检索的优势
           - **BM25 (关键词检索)**: 基于词频的传统检索方法
           - **Semantic (语义检索)**: 基于深度学习的语义理解
        
        3. **数据采样**: 勾选后可快速测试系统（使用部分数据）
        """)
        return
    
    # 搜索框
    st.header("🔎 搜索电影")
    query = st.text_input(
        "输入查询关键词",
        placeholder="例如：科幻电影、爱情故事、动作片...",
        key="search_input"
    )
    
    # 执行搜索
    if query:
        with st.spinner("正在搜索..."):
            try:
                results = st.session_state.search_engine.search(
                    query=query,
                    method=search_method,
                    top_k=top_k,
                    alpha=alpha
                )
                
                if results:
                    st.success(f"找到 {len(results)} 个相关结果")
                    st.markdown("---")
                    
                    # 显示搜索结果
                    for i, result in enumerate(results, 1):
                        with st.container():
                            # 使用列布局
                            col1, col2 = st.columns([3, 1])
                            
                            with col1:
                                st.subheader(f"{i}. {result['title']}")
                                st.caption(f"**流派**: {result['genre']}")
                                # 显示剧情摘要（前200个字符）
                                plot_preview = result['plot'][:200]
                                if len(result['plot']) > 200:
                                    plot_preview += "..."
                                st.write(plot_preview)
                            
                            with col2:
                                st.metric("相似度分数", f"{result['score']:.4f}")
                            
                            st.markdown("---")
                else:
                    st.warning("未找到相关结果，请尝试其他关键词")
            
            except Exception as e:
                st.error(f"搜索时出错: {str(e)}")
    else:
        st.info("💡 在上方输入框中输入查询关键词开始搜索")


# Streamlit会直接执行脚本，不需要if __name__检查
main()

