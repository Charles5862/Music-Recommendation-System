# -*- coding: utf-8 -*-
"""
音乐推荐系统离线评估脚本（支持数据采样）
用法示例：
    # 使用 10% 的用户数据
    python evaluate.py --data ./data --sample_frac 0.1 --top_n 10
    # 限制最多 5000 个用户
    python evaluate.py --data ./data --max_users 5000 --top_n 10
"""

import os
import argparse
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import ndcg_score, average_precision_score
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import svds
import warnings
warnings.filterwarnings('ignore')

# 导入已有的模块（需保证 Recommenders 可用）
import Recommenders as Recommenders
from recommendation_engines import load_data, clean_merge  # 复用数据加载函数

# -------------------- 工具函数 --------------------
def split_train_test_by_user(df, test_ratio=0.2, random_state=42):
    """按用户分层划分训练/测试集，确保每个用户都有测试数据"""
    train_list, test_list = [], []
    for user, group in df.groupby('user'):
        if len(group) == 1:
            train_list.append(group)
            continue
        test = group.sample(frac=test_ratio, random_state=random_state)
        train = group.drop(test.index)
        train_list.append(train)
        test_list.append(test)
    train = pd.concat(train_list, ignore_index=True)
    test = pd.concat(test_list, ignore_index=True)
    return train, test

def precision_recall_at_k(recommended, relevant, k):
    if not recommended:
        return 0.0, 0.0
    recommended = set(recommended[:k])
    relevant = set(relevant)
    if not relevant:
        return 0.0, 0.0
    hits = len(recommended & relevant)
    precision = hits / len(recommended)
    recall = hits / len(relevant)
    return precision, recall

def ndcg_at_k(recommended_scores, relevant, k):
    if not recommended_scores:
        return 0.0
    top_k = recommended_scores[:k]
    rel = [1 if item in relevant else 0 for item, _ in top_k]
    if sum(rel) == 0:
        return 0.0
    dcg = 0.0
    for i, r in enumerate(rel):
        dcg += r / np.log2(i + 2)
    ideal_rel = sorted([1 if item in relevant else 0 for item, _ in recommended_scores], reverse=True)[:k]
    idcg = 0.0
    for i, r in enumerate(ideal_rel):
        idcg += r / np.log2(i + 2)
    return dcg / idcg if idcg > 0 else 0.0

def evaluate_model(model_func, train_df, test_df, top_n=10, **kwargs):
    """对给定模型进行评估"""
    precisions, recalls, ndcgs = [], [], []
    item_cover = set()
    all_recommendations = []
    for user in test_df['user'].unique():
        relevant = test_df[test_df['user'] == user]['song'].unique().tolist()
        if not relevant:
            continue
        rec_items_scores = model_func(train_df, user, top_n, **kwargs)
        if rec_items_scores is None or len(rec_items_scores) == 0:
            continue
        rec_items = [item for item, _ in rec_items_scores]
        item_cover.update(rec_items)
        all_recommendations.append(rec_items)
        p, r = precision_recall_at_k(rec_items, relevant, top_n)
        precisions.append(p)
        recalls.append(r)
        ndcg = ndcg_at_k(rec_items_scores, relevant, top_n)
        ndcgs.append(ndcg)
    total_items = train_df['song'].nunique()
    coverage = len(item_cover) / total_items if total_items > 0 else 0.0
    return {
        'precision': np.mean(precisions) if precisions else 0,
        'recall': np.mean(recalls) if recalls else 0,
        'ndcg': np.mean(ndcgs) if ndcgs else 0,
        'coverage': coverage,
        'num_users': len(precisions)
    }

# -------------------- 模型封装函数（适配评估接口）--------------------
def popularity_model(train_df, user, top_n, **kwargs):
    """流行度推荐（全局）"""
    song_count = train_df.groupby('song')['user'].count().reset_index().rename(columns={'user':'score'})
    song_count = song_count.sort_values('score', ascending=False)
    top_songs = song_count.head(top_n)
    recs = [(row['song'], row['score']) for _, row in top_songs.iterrows()]
    return recs

def item_similarity_model(train_df, user, top_n, **kwargs):
    """物品相似度推荐"""
    model = Recommenders.item_similarity_recommender_py()
    model.create(train_df, 'user', 'song')
    rec_df = model.recommend(user)
    if isinstance(rec_df, int) and rec_df == -1:
        return None
    recs = [(row['song'], row['score']) for _, row in rec_df.iterrows()]
    return recs[:top_n]

def svd_model(train_df, user, top_n, k=50, **kwargs):
    """SVD 协同过滤"""
    # 计算 fractional_play_count
    user_tot = train_df[['user', 'listen_count']].groupby('user').sum().reset_index().rename(columns={'listen_count':'total'})
    df = train_df.merge(user_tot, on='user', how='left')
    df['frac'] = df['listen_count'] / df['total']
    users = df['user'].unique()
    songs = df['song'].unique()
    user_map = {u:i for i,u in enumerate(users)}
    song_map = {s:i for i,s in enumerate(songs)}
    rows = df['user'].map(user_map)
    cols = df['song'].map(song_map)
    data = df['frac'].values
    mat = coo_matrix((data, (rows, cols)), shape=(len(users), len(songs))).tocsr()
    k = min(k, mat.shape[0]-1, mat.shape[1]-1)
    if k <= 0:
        return None
    U, s, Vt = svds(mat, k=k)
    s_diag = np.diag(s)
    user_factors = U.dot(s_diag)
    item_factors = Vt.T
    if user not in user_map:
        return None
    u_idx = user_map[user]
    scores = user_factors[u_idx, :].dot(item_factors.T)
    heard = set(train_df[train_df['user']==user]['song'])
    top_indices = np.argsort(-scores)[:top_n*2]
    rec_songs = []
    for idx in top_indices:
        song = songs[idx]
        if song not in heard:
            rec_songs.append((song, scores[idx]))
            if len(rec_songs) >= top_n:
                break
    return rec_songs

# -------------------- 可视化 --------------------
def plot_results(results_dict, top_n, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    models = list(results_dict.keys())
    metrics = ['precision', 'recall', 'ndcg', 'coverage']
    df_table = pd.DataFrame(results_dict).T[metrics]
    print("\n========== 评估结果 ==========")
    print(df_table.round(4))
    df_table.to_csv(os.path.join(out_dir, f'evaluation_table_top{top_n}.csv'))
    # 柱状图
    df_table.plot(kind='bar', figsize=(10,6))
    plt.title(f'Model Performance Comparison (Top-{top_n})')
    plt.ylabel('Score')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'performance_bar_top{top_n}.png'))
    plt.close()
    # 覆盖率
    plt.figure(figsize=(6,4))
    plt.bar(models, [results_dict[m]['coverage'] for m in models])
    plt.title('Item Coverage')
    plt.ylabel('Coverage')
    plt.savefig(os.path.join(out_dir, f'coverage_bar_top{top_n}.png'))
    plt.close()
    print(f"图表已保存至 {out_dir}")

# -------------------- 主程序 --------------------
def main():
    parser = argparse.ArgumentParser(description='评估音乐推荐系统')
    parser.add_argument('--data', '-d', default='.', help='数据目录')
    parser.add_argument('--top_n', '-n', type=int, default=10, help='推荐列表长度')
    parser.add_argument('--test_ratio', type=float, default=0.2, help='测试集比例')
    parser.add_argument('--svd_k', type=int, default=50, help='SVD 潜在因子数')
    parser.add_argument('--out', type=str, default='eval_results', help='输出目录')
    # 新增采样参数
    parser.add_argument('--sample_frac', type=float, default=None,
                        help='采样的用户比例，例如 0.1 表示使用 10% 的用户')
    parser.add_argument('--max_users', type=int, default=None,
                        help='最多保留的用户数（若同时指定 sample_frac 和 max_users，则取两者中较小的采样数）')
    args = parser.parse_args()

    # 加载数据
    data = load_data(args.data)
    triplets = data.get('triplets')
    if triplets is None:
        print("错误：找不到 triplet_dataset_sub_song.csv，请确认数据目录。")
        return
    tracks = data.get('tracks')
    merged = clean_merge(triplets, tracks) if tracks is not None else triplets
    # 确保列名为 'user', 'song', 'listen_count'
    if 'listen_count' not in merged.columns:
        if 'play_count' in merged.columns:
            merged.rename(columns={'play_count':'listen_count'}, inplace=True)

    # ----------------- 数据采样 -----------------
    if args.sample_frac is not None or args.max_users is not None:
        users = merged['user'].unique()
        np.random.seed(42)
        n_users = len(users)
        if args.sample_frac is not None:
            sample_n = int(n_users * args.sample_frac)
        else:
            sample_n = n_users
        if args.max_users is not None:
            sample_n = min(sample_n, args.max_users)
        if sample_n < n_users:
            sampled_users = np.random.choice(users, size=sample_n, replace=False)
            merged = merged[merged['user'].isin(sampled_users)]
            print(f"采样后数据大小: {len(merged)} 行（原始 {len(users)} 用户 → {sample_n} 用户）")
        else:
            print("未进行采样（请求的用户数大于等于总用户数）")

    # 划分训练/测试
    train, test = split_train_test_by_user(merged, test_ratio=args.test_ratio, random_state=42)
    print(f"训练集大小: {len(train)}, 测试集大小: {len(test)}")

    # 评估各模型
    results = {}
    print("评估流行度推荐...")
    results['Popularity'] = evaluate_model(popularity_model, train, test, args.top_n)
    print("评估物品相似度推荐...")
    results['ItemSimilarity'] = evaluate_model(item_similarity_model, train, test, args.top_n)
    print("评估SVD推荐...")
    results['SVD'] = evaluate_model(svd_model, train, test, args.top_n, k=args.svd_k)
    # 输出和可视化
    plot_results(results, args.top_n, args.out)
    print("评估完成！")

if __name__ == '__main__':
    main()