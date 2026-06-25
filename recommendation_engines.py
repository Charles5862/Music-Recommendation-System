
# coding: utf-8

# # Load Necessary Dependencies

# In[1]:


import pandas as pd
import numpy as np
import time
import sqlite3

data_home = './'


# # Load and Process the Datasets

# ### Get more information about the Millionsong project from https://labrosa.ee.columbia.edu/millionsong/
# 
# #### Refer to Chapter 10: Section 'The Million Song Dataset Taste Profile' for more details

# ## Load Triplets data  [user, song, play_count]

# #### Get the data from http://labrosa.ee.columbia.edu/millionsong/sites/default/files/challenge/train_triplets.txt.zip

# In[2]:

"""
triplet_dataset = pd.read_csv(filepath_or_buffer=data_home+'train_triplets.txt', 
                              nrows=10000,sep='\t', header=None, 
                              names=['user','song','play_count'])


# coding: utf-8
"""

"""
可直接运行的脚本版本（由 Notebook 转换）。
用法示例：
    python recommendation_engines.py --mode all

该脚本会：
 - 从当前目录（或通过 --data 指定的目录）加载子集 CSV（`triplet_dataset_sub_song.csv`、`song_playcount_df.csv`、`user_playcount_df.csv`、`track_metadata_df_sub.csv`）
 - 提供可选的输出：热门项可视化、流行度推荐、物品相似推荐、SVD 推荐示例
 - 将推荐结果和图保存到数据目录
"""

import os
import argparse
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import svds
from sklearn.model_selection import train_test_split

try:
    import Recommenders as Recommenders
except Exception as e:
    Recommenders = None
    logging.warning("无法导入 Recommenders 模块: %s", e)


def load_csv(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    else:
        logging.warning("文件未找到: %s", path)
        return None


def load_data(data_home='.'):
    files = {
        'triplets': os.path.join(data_home, 'triplet_dataset_sub_song.csv'),
        'songs': os.path.join(data_home, 'song_playcount_df.csv'),
        'users': os.path.join(data_home, 'user_playcount_df.csv'),
        'tracks': os.path.join(data_home, 'track_metadata_df_sub.csv'),
    }
    data = {}
    for k, p in files.items():
        data[k] = load_csv(p)
    return data


def clean_merge(triplets, tracks):
    df = triplets.copy()
    # 规范列名
    if 'play_count' in df.columns and 'listen_count' not in df.columns:
        df = df.rename(columns={'play_count': 'listen_count'})
    if tracks is None:
        return df
    meta = tracks.copy()
    # 删除可能存在的无关列以减小内存
    drop_cols = ['track_id', 'artist_mbid', 'track_7digitalid', 'shs_perf', 'shs_work']
    for c in drop_cols:
        if c in meta.columns:
            meta.drop(columns=c, inplace=True)
    if 'song_id' in meta.columns:
        meta = meta.drop_duplicates('song_id')
        merged = pd.merge(df, meta, how='left', left_on='song', right_on='song_id')
        # 删除额外列
        for c in ['song_id', 'artist_id', 'duration', 'artist_familiarity', 'artist_hotttnesss']:
            if c in merged.columns:
                merged.drop(columns=c, inplace=True)
        return merged
    else:
        return df


def plot_top_items(merged, out_dir='.'):
    if merged is None:
        print("没有数据可绘图。")
        return
    os.makedirs(out_dir, exist_ok=True)
    # 热门歌曲
    if 'title' in merged.columns and 'listen_count' in merged.columns:
        popular_songs = merged[['title', 'listen_count']].groupby('title').sum().reset_index()
        top = popular_songs.sort_values('listen_count', ascending=False).head(20)
        plt.figure(figsize=(10, 6))
        plt.bar(range(len(top)), top['listen_count'], alpha=0.6)
        plt.xticks(range(len(top)), top['title'], rotation='vertical', fontsize=8)
        plt.title('Most popular songs')
        plt.tight_layout()
        p = os.path.join(out_dir, 'popular_songs_top20.png')
        plt.savefig(p)
        plt.close()
        print('Saved', p)
    # 热门艺术家
    if 'artist_name' in merged.columns and 'listen_count' in merged.columns:
        popular_artist = merged[['artist_name', 'listen_count']].groupby('artist_name').sum().reset_index()
        top = popular_artist.sort_values('listen_count', ascending=False).head(20)
        plt.figure(figsize=(10, 6))
        plt.bar(range(len(top)), top['listen_count'], alpha=0.6)
        plt.xticks(range(len(top)), top['artist_name'], rotation='vertical', fontsize=8)
        plt.title('Most popular artists')
        plt.tight_layout()
        p = os.path.join(out_dir, 'popular_artists_top20.png')
        plt.savefig(p)
        plt.close()
        print('Saved', p)


def create_popularity_recommendation(train_data, user_col='user', item_col='title', top_n=20):
    grouped = train_data.groupby([item_col]).agg({user_col: 'count'}).reset_index()
    grouped.rename(columns={user_col: 'score'}, inplace=True)
    grouped_sort = grouped.sort_values(['score', item_col], ascending=[False, True])
    grouped_sort['Rank'] = grouped_sort['score'].rank(ascending=False, method='first')
    return grouped_sort.head(top_n)


def demo_item_similarity(merged, user=None, top_n=10):
    if Recommenders is None:
        print('Recommenders 模块不可用，跳过物品相似示例。')
        return None
    train_data = merged[['user', 'title']].copy()
    model = Recommenders.item_similarity_recommender_py()
    model.create(train_data, 'user', 'title')
    if user is None:
        user = train_data['user'].iloc[206]
    print('为用户生成物品相似推荐：', user)
    recs = model.recommend(user)
    if isinstance(recs, int) and recs == -1:
        print('没有可用的推荐结果。')
        return None
    recs = recs.head(top_n)
    print(recs)
    return recs


def demo_svd(merged, n_songs=500, k=50, sample_users=5, out_dir='.'):
    if merged is None:
        print('没有数据用于 SVD 示例。')
        return None
    # 以全局播放量选取前 n_songs
    if 'listen_count' in merged.columns:
        song_counts = merged[['song', 'listen_count']].groupby('song').sum().reset_index()
        top_songs = song_counts.sort_values('listen_count', ascending=False).head(n_songs)['song'].tolist()
        sub = merged[merged['song'].isin(top_songs)].copy()
    else:
        sub = merged.copy()
    # 计算 fractional_play_count
    user_tot = sub[['user', 'listen_count']].groupby('user').sum().reset_index().rename(columns={'listen_count': 'total_listen_count'})
    sub = sub.merge(user_tot, on='user', how='left')
    sub['fractional_play_count'] = sub['listen_count'] / sub['total_listen_count']
    # 构建索引映射
    users = sub['user'].unique()
    songs = sub['song'].unique()
    user_to_idx = {u: i for i, u in enumerate(users)}
    song_to_idx = {s: i for i, s in enumerate(songs)}
    rows = sub['user'].map(user_to_idx).values
    cols = sub['song'].map(song_to_idx).values
    data = sub['fractional_play_count'].values
    if len(rows) == 0:
        print('SVD 数据不足。')
        return None
    mat = coo_matrix((data, (rows, cols)), shape=(len(users), len(songs)), dtype=float)
    num_users, num_items = mat.shape
    k_eff = min(k, num_users - 1, num_items - 1)
    if k_eff <= 0:
        print('用户/物品太少，无法执行 SVD。')
        return None
    print('Computing SVD with K=', k_eff, ' matrix:', mat.shape)
    U, s, Vt = svds(mat, k=k_eff)
    s_diag = np.diag(s)
    user_factors = U.dot(s_diag)
    item_factors = Vt.T
    user_indices = list(range(min(sample_users, num_users)))
    recommendations = {}
    for u in user_indices:
        scores = user_factors[u, :].dot(item_factors.T)
        top_idx = np.argsort(-scores)[:20]
        # 过滤掉用户已听过的歌曲
        heard = set(sub[sub['user'] == users[u]]['song'].unique())
        rec_songs = [songs[idx] for idx in top_idx if songs[idx] not in heard]
        recommendations[users[u]] = rec_songs[:20]
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'svd_recommendations_sample.csv')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('user,recommended_songs\n')
        for u, recs in recommendations.items():
            f.write(f"{u}," + "|".join([str(x) for x in recs]) + "\n")
    print('SVD 示例完成，已保存', out_path)
    return recommendations


def main():
    parser = argparse.ArgumentParser(description='运行推荐示例脚本（基于 Million Song 子集）。')
    parser.add_argument('--data', '-d', default='.', help='数据目录（默认当前目录）')
    parser.add_argument('--mode', '-m', default='all', choices=['all', 'pop', 'item', 'svd', 'plots'], help='要运行的部分')
    parser.add_argument('--top_n', type=int, default=20, help='流行度推荐的 top N')
    parser.add_argument('--svd_songs', type=int, default=500, help='SVD 使用的前多少首歌')
    parser.add_argument('--svd_k', type=int, default=50, help='SVD 潜在因子数 K')
    args = parser.parse_args()
    data = load_data(args.data)
    triplets = data.get('triplets')
    tracks = data.get('tracks')
    if triplets is None:
        print('缺少 triplet 数据集。请在数据目录中准备 triplet_dataset_sub_song.csv。')
        return
    merged = clean_merge(triplets, tracks)
    if args.mode in ('all', 'plots'):
        plot_top_items(merged, out_dir=args.data)
    if args.mode in ('all', 'pop'):
        pop = create_popularity_recommendation(merged, user_col='user', item_col='title', top_n=args.top_n)
        out = os.path.join(args.data, 'popularity_recommendations.csv')
        pop.to_csv(out, index=False, encoding='utf-8')
        print('Saved popularity recommendations to', out)
        print(pop.head(10))
    if args.mode in ('all', 'item'):
        recs = demo_item_similarity(merged, user=None, top_n=10)
        if isinstance(recs, pd.DataFrame):
            out = os.path.join(args.data, 'item_similarity_recommendations.csv')
            recs.to_csv(out, index=False, encoding='utf-8')
            print('Saved item-sim recommendations to', out)
    if args.mode in ('all', 'svd'):
        demo_svd(merged, n_songs=args.svd_songs, k=args.svd_k, sample_users=5, out_dir=args.data)


if __name__ == '__main__':
    main()