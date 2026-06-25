# 音乐推荐系统实验项目说明

这是一个基于 Million Song Dataset 子集的音乐推荐系统实验项目，包含数据预处理、可视化、基于流行度/物品相似度/SVD 的推荐示例，以及离线评估脚本。

## 1. 项目目标

本项目用于演示三类常见推荐方法：

- 基于流行度的推荐
- 基于物品相似度的推荐
- 基于矩阵分解（SVD）的协同过滤推荐

同时提供了一个离线评估脚本，用于计算 Precision、Recall、NDCG 和覆盖率等指标，便于比较不同模型效果。

---

## 2. 代码依赖与环境配置

### 推荐 Python 版本

- Python 3.8 ~ 3.11

### 安装依赖

在项目根目录执行：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果 PowerShell 执行策略阻止激活环境，可以使用：

```powershell
.venv\Scripts\activate
```

### 依赖包说明

项目依赖见 [requirements.txt](requirements.txt)，主要包括：

- pandas：数据读取与清洗
- numpy：数值计算
- scipy：稀疏矩阵与 SVD 分解
- scikit-learn：训练/测试划分、评估工具
- matplotlib：绘制推荐结果与统计图
- jupyter：运行 Notebook

---

## 3. 数据准备

### 3.1 原始数据下载地址

如果你希望从原始 Million Song Dataset 重新获取数据，请下载：

- Taste Profile 数据（train_triplets.txt）：
  http://labrosa.ee.columbia.edu/millionsong/sites/default/files/challenge/train_triplets.txt.zip
- Track metadata 数据（track_metadata.db）：
  http://labrosa.ee.columbia.edu/millionsong/sites/default/files/AdditionalFiles/track_metadata.db

下载后请将文件放置在项目根目录下，文件名保持与脚本中一致：

- [train_triplets.txt](train_triplets.txt)
- [track_metadata.db](track_metadata.db)

> 注：当前脚本默认使用项目中已准备好的子集 CSV 文件，如果需要从原始数据重新生成子集，建议参考 [推荐系统.ipynb](推荐系统.ipynb) 中的数据处理单元。

---

## 4. 项目文件结构

```text
.
├── README.md
├── requirements.txt
├── recommendation_engines.py   # 主运行脚本：数据加载、可视化、推荐示例
├── Recommenders.py             # 推荐算法模块：流行度/物品相似度
├── evaluate.py                 # 离线评估脚本：Precision/Recall/NDCG/覆盖率
├── 推荐系统.ipynb              # 原始 Notebook 版本
├── eval_results/               # 评估结果输出目录

```

---

## 5. 模块划分与职责说明

### 5.1 [recommendation_engines.py](recommendation_engines.py)

这是主脚本，负责：

- 加载与整理数据
- 进行简单的数据清洗与合并
- 生成热门歌曲/艺术家可视化图表
- 实现流行度推荐示例
- 调用物品相似度模型进行推荐
- 执行 SVD 推荐示例

主要函数说明：

- `load_data()`：加载数据文件
- `clean_merge()`：将交互数据与音乐元数据合并
- `plot_top_items()`：绘制热门歌曲与艺术家图像
- `create_popularity_recommendation()`：生成流行度推荐
- `demo_item_similarity()`：运行物品相似度推荐示例
- `demo_svd()`：运行 SVD 推荐示例
- `main()`：命令行入口

### 5.2 [Recommenders.py](Recommenders.py)

这是推荐算法核心模块，包含：

- `popularity_recommender_py`：基于流行度的推荐器
- `item_similarity_recommender_py`：基于物品相似度的推荐器

其中，物品相似度推荐使用 Jaccard 相似度来衡量歌曲之间的共现关系，并根据用户历史听歌记录生成推荐结果。

### 5.3 [evaluate.py](evaluate.py)

这是离线评估脚本，负责：

- 按用户划分训练集/测试集
- 调用流行度、物品相似度、SVD 三类模型
- 计算以下指标：
  - Precision@K
  - Recall@K
  - NDCG@K
  - Coverage
- 输出评估表格和柱状图

---

## 6. 运行步骤

### 6.1 运行主推荐脚本

在项目根目录执行：

```powershell
python recommendation_engines.py --mode all
```

可选参数：

```powershell
python recommendation_engines.py --mode pop --top_n 20
python recommendation_engines.py --mode item
python recommendation_engines.py --mode svd --svd_songs 500 --svd_k 50
python recommendation_engines.py --mode plots
```

### 6.2 运行评估脚本

```powershell
python evaluate.py --data . --top_n 10 --out eval_results
```

可额外使用采样参数：

```powershell
python evaluate.py --data . --sample_frac 0.1 --top_n 10 --out eval_results
python evaluate.py --data . --max_users 5000 --top_n 10 --out eval_results
```


## 7. 运行后预期输出

运行主脚本后，项目目录下会生成：

- [popularity_recommendations.csv](popularity_recommendations.csv)：流行度推荐结果
- [item_similarity_recommendations.csv](item_similarity_recommendations.csv)：物品相似度推荐结果
- [svd_recommendations_sample.csv](svd_recommendations_sample.csv)：SVD 推荐样例结果
- [popular_songs_top20.png](popular_songs_top20.png)：热门歌曲图
- [popular_artists_top20.png](popular_artists_top20.png)：热门艺术家图

运行评估脚本后，目录 [eval_results](eval_results) 中会生成：

- `evaluation_table_top10.csv`
- `performance_bar_top10.png`
- `coverage_bar_top10.png`

---

## 8. 代码可读性与维护性说明

为了提升代码的可读性和维护性，本项目做了以下设计：

1. 使用模块化结构：
   - 数据加载与预处理放在 [recommendation_engines.py](recommendation_engines.py)
   - 推荐算法实现放在 [Recommenders.py](Recommenders.py)
   - 评估逻辑放在 [evaluate.py](evaluate.py)

2. 代码中尽量使用函数封装：
   - 每个功能单元都有明确输入与输出
   - 便于后续扩展新的推荐模型

3. 使用清晰的变量命名：
   - `user`, `song`, `listen_count` 等命名与数据语义一致
   - 避免使用过于简短或含混的变量名

4. 增加了命令行参数与输出提示：
   - 运行时可直接通过参数选择不同模式
   - 减少手动修改代码的需求

5. 保留了 Notebook 版本：
   - [推荐系统.ipynb](推荐系统.ipynb) 适合教学和展示
   - 脚本版本更适合重复实验和批量运行

---

## 9. 复现实验结果的建议

为了尽量复现本项目的实验效果，建议遵循以下步骤：

- 使用同一套 Python 版本与依赖包
- 保留项目根目录下的数据文件不变
- 使用默认参数运行主脚本与评估脚本
- 对于大规模数据，优先使用采样参数（如 `--sample_frac 0.1`）以控制内存和计算时间
- 记录输出结果文件，便于对比不同模型或不同参数下的表现

---

## 10. 常见问题

### 1）找不到数据文件

请确认以下文件位于项目根目录：

- [triplet_dataset_sub_song.csv](triplet_dataset_sub_song.csv)
- [track_metadata_df_sub.csv](track_metadata_df_sub.csv)

### 2）依赖安装失败

建议升级 `pip` 后再安装：

```powershell
python -m pip install --upgrade pip
```

### 3）运行很慢

可通过以下方式减小数据规模：

```powershell
python evaluate.py --sample_frac 0.1 --top_n 10
```

---