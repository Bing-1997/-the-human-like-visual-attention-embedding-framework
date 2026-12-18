import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

# ========== 用户区 ==========
ROOT_CSV   = Path(r'E:\EEG-RSA\eeglab\EFRP_all')      # 被试 CSV 根目录
LIST_FILE  = Path(r'final_cluster_k3.csv')            # 主图列表
OUT_FILE   = Path(r'E:\EEG-RSA\image_grand_erp.csv')  # 输出 grand-ERP
# 异常值剔除参数
AMP_THR    = 75      # µV，任何时刻绝对值超过即踢
DRIFT_THR  = 100     # µV，波形 max-min 超过即踢
# ============================

def load_one_subj(p):
    """只读必要列"""
    return pd.read_csv(p, usecols=lambda c: c in {'pic_name', 'marker'} or c.startswith('t'))

def reject_trials_one_group(df_group, amp_thr=AMP_THR, drift_thr=DRIFT_THR):
    """同一被试/图片/条件内剔除异常试次"""
    time_cols = [c for c in df_group.columns if c.startswith('t')]
    if not time_cols:
        return df_group.iloc[:0]

    mask_amp   = (df_group[time_cols].abs() > amp_thr).any(axis=1)
    peak2peak  = df_group[time_cols].max(axis=1) - df_group[time_cols].min(axis=1)
    mask_drift = peak2peak > drift_thr
    return df_group.loc[~(mask_amp | mask_drift)]

def is_invalid(ser):
    """全 NaN 或全 0 视为无效"""
    return ser.isna().all() or np.allclose(ser, 0.0)

def main():
    # 1. 读取主列表
    master_list = pd.read_csv(LIST_FILE, usecols=['filename'])
    master_list['pic_name'] = master_list['filename'].astype(str)
    pics = set(master_list['pic_name'])

    # 2. 收集被试文件
    csv_files = list(ROOT_CSV.glob('*_grandERP.csv'))
    if not csv_files:
        raise FileNotFoundError(f'未发现 *_grandERP.csv 于 {ROOT_CSV}')

    # 3. 逐被试清洗、平均
    erp_list = []
    for f in tqdm(csv_files, desc='被试处理'):
        df_sub = load_one_subj(f)
        df_sub = df_sub.dropna(subset=['pic_name', 'marker'])
        df_sub['pic_name'] = df_sub['pic_name'].astype(str)
        df_sub = df_sub[df_sub['pic_name'].isin(pics)]
        if df_sub.empty:
            continue

        time_cols = [c for c in df_sub.columns if c.startswith('t')]
        cleaned = (df_sub.groupby(['pic_name', 'marker'], group_keys=False)
                          .apply(reject_trials_one_group)
                          .reset_index(drop=True))
        if cleaned.empty:
            continue

        cleaned['condition'] = cleaned['marker'].map({1: 'target', 0: 'background'})
        sub_avg = (cleaned.groupby(['pic_name', 'condition'])[time_cols]
                          .mean()
                          .reset_index())
        sub_avg['subj'] = f.stem
        erp_list.append(sub_avg)

    if not erp_list:
        raise ValueError('所有被试数据均被剔除，请检查阈值或数据格式')
    df_all = pd.concat(erp_list, ignore_index=True)

    # 4. 跨被试 grand 平均
    time_cols = [c for c in df_all.columns if c.startswith('t')]
    grand = (df_all.groupby(['pic_name', 'condition'])[time_cols]
                   .mean()
                   .reset_index())

    # 5. ---------- 成对剔除空/0 向量 ----------
    # 对每组 pic_name 检查 target、background 两行是否任一全 0/NaN
    bad_mask = (grand.groupby('pic_name')[time_cols]
                .transform(lambda x: x.isna().all() | np.allclose(x, 0.0))
                .any(axis=1))
    grand = grand[~bad_mask]

    # 再保证每图同时含 target & background
    cond_cnt = grand.groupby('pic_name')['condition'].nunique()
    good_pics = cond_cnt[cond_cnt == 2].index
    grand = grand[grand['pic_name'].isin(good_pics)]
    # ----------------------------------------

    if grand.empty:
        raise ValueError('成对剔除后无合格图片，请检查数据')

    # 6. 输出
    grand.to_csv(OUT_FILE, index=False)
    print(f'条件对等的 grand-ERP 已保存 → {OUT_FILE}')

    kept_pics = grand['pic_name'].drop_duplicates().sort_values()
    kept_pics.to_csv(OUT_FILE.with_name('kept_pics.txt'), index=False, header=False)
    print(f'同时含 target&background 的图片清单 → {OUT_FILE.with_name("kept_pics.txt")}')

if __name__ == '__main__':
    main()