#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 CNN 特征构建 2N×2N RDM
输入：长表 (pic_name | condition | t0 | t1 …)
顺序：先 target 后 background
色带：蓝→黄，与 EEG_RDM.py 保持一致
"""
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap

# ========== 用户区 ==========
CSV_FILE = Path(r'E:\EEG-RSA\hva_feat_trainval.csv')  # 特征
KEPT_TXT = Path(r'E:\EEG-RSA\kept_pics.txt')                  # 保留图片
OUT_CSV  = Path(r'rdm_hva.csv')                               # 输出 RDM
OUT_PNG  = Path(r'rdm_hva.png')                               # 输出热力图
# ============================

def load_ordered(csv_file, kept_txt):
    """先 target 后 background，按 pic_name 排序，并过滤 kept 列表"""
    # 保留列表
    with open(kept_txt, 'r') as f:
        kept_stems = {Path(line.strip()).stem.lower() for line in f if line.strip()}

    df = pd.read_csv(csv_file)
    df['stem'] = df['pic_name'].str.lower().apply(lambda x: Path(x).stem)
    df = df[df['stem'].isin(kept_stems)]          # 过滤
    if df.empty:
        raise ValueError('❌ 过滤后 0 条，检查 pic_name 与 kept_pics.txt 是否匹配！')

    tgt = df[df['condition'] == 'target'].sort_values('pic_name')
    bkg = df[df['condition'] == 'background'].sort_values('pic_name')
    return pd.concat([tgt, bkg], ignore_index=True)

def main():
    df = load_ordered(CSV_FILE, KEPT_TXT)
    time_cols = [c for c in df.columns if c.startswith('t')]
    X = df[time_cols].values.astype(float)          # (2N, n_time)
    labels = df['pic_name'] + '_' + df['condition']

    # 常数检查
    zero_std = np.std(X, axis=1) == 0
    if np.any(zero_std):
        bad_lab = labels[zero_std].tolist()
        raise ValueError(f'❌ 以下 trial 特征全为常数：{bad_lab}')

    # RDM：1 - 皮尔逊相关系数
    rdm = 1 - np.corrcoef(X)

    # 颜色映射：蓝→黄
    blue_yellow = LinearSegmentedColormap.from_list('by', ['#0055ff', '#f7f700'])

    plt.figure(figsize=(10, 9))
    sns.heatmap(
        rdm,
        cmap=blue_yellow,
        xticklabels=False,
        yticklabels=False,
        cbar_kws={'label': '1 - Pearson r'}
    )
    plt.title('RDM: CNN whole-feature (Correlation-based, blue→yellow)')
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=300)
    plt.show()

    # 保存原始矩阵
    pd.DataFrame(rdm, index=labels, columns=labels).to_csv(OUT_CSV)
    print(f'Correlation-based RDM 已保存 → {OUT_CSV}')
    print(f'热力图已保存 → {OUT_PNG}')

if __name__ == '__main__':
    main()