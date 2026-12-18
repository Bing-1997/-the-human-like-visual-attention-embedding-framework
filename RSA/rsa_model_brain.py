#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一键计算模型-脑 RSA
输入：两个 6×6 RDM  csv（含行列标签）
输出：Spearman / Pearson / 置换检验 p 值 + 散点图
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

# ---------- 参数 ---------- #
MODEL_RDM_CSV = r'./RSM/rsm_frcnn_5.csv'   # CNN 模型 RDM  rsm_frcnn_6.csv
BRAIN_RDM_CSV = r'./RSM/rsm_EEG_all.csv'             # 脑数据 RDM
N_PERM        = 100                      # 置换次数

# ---------- 读表 ---------- #
model_rdm = pd.read_csv(MODEL_RDM_CSV, index_col=0).values
brain_rdm = pd.read_csv(BRAIN_RDM_CSV, index_col=0).values

# ---------- 拉成向量 ---------- #
mask      = np.triu_indices_from(model_rdm, k=1)
model_vec = model_rdm[mask]
brain_vec = brain_rdm[mask]

# ---------- 相关性 ---------- #
rho_s, p_s = spearmanr(model_vec, brain_vec)
rho_p, p_p = pearsonr(model_vec, brain_vec)
print(f'Spearman r = {rho_s:.3f}, p = {p_s:.3f}')
print(f'Pearson r  = {rho_p:.3f}, p = {p_p:.3f}')

# ---------- 置换检验 ---------- #
rng = np.random.default_rng(42)
rho_perm = np.array([spearmanr(rng.permutation(model_vec), brain_vec)[0]
                     for _ in range(N_PERM)])
p_perm = (np.abs(rho_perm) >= np.abs(rho_s)).mean()
print(f'Permutation p = {p_perm:.4f}')

# ---------- 可视化 ---------- #
plt.figure(figsize=(4, 4))
plt.scatter(model_vec, brain_vec, color='teal', alpha=0.8)
plt.xlabel('Model RDM (CNN)')
plt.ylabel('Brain RDM (EEG/fMRI)')
plt.title(f'Model-Brain RSA\nSpearman r = {rho_s:.3f}, p = {p_s:.3f}')
plt.tight_layout()
plt.show()