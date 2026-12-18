import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap

# ========== 用户区 ==========
CSV_FILE = Path(r'image_grand_erp.csv')
OUT_CSV  = Path(r'rdm_EEG.csv')
OUT_PNG  = Path(r'rdm_EEG.png')
# ============================

def load_ordered(csv_file):
    df = pd.read_csv(csv_file)
    df['pic_name'] = df['pic_name'].astype(str)
    tgt = df[df['condition'] == 'target'].sort_values('pic_name')
    bkg = df[df['condition'] == 'background'].sort_values('pic_name')
    return pd.concat([tgt, bkg], ignore_index=True)

def main():
    df = load_ordered(CSV_FILE)
    time_cols = [c for c in df.columns if c.startswith('t')]
    X = df[time_cols].values
    labels = (df['pic_name'] + '_' + df['condition']).values

    # 1. 计算 RDM
    corr_matrix = np.corrcoef(X)
    rdm = 1 - corr_matrix

    # 2. 后处理：成对剔除“全空白” trial
    # 2-1 找出全 NaN 的标签
    all_nan_mask = np.isnan(rdm).all(axis=0)
    bad_labels = set(labels[all_nan_mask])
    # 2-2 解析图片名（去掉 _target / _background）
    bad_pics = {lbl.rsplit('_', 1)[0] for lbl in bad_labels}
    # 2-3 成对剔除：同一张图不管哪个条件，全踢
    pair_mask = np.array([lbl.rsplit('_', 1)[0] in bad_pics for lbl in labels])
    if pair_mask.any():
        good_idx = ~pair_mask
        rdm_clean  = rdm[np.ix_(good_idx, good_idx)]
        labels_clean = labels[good_idx]
        print(f'成对剔除的图片数: {len(bad_pics)}，剩余 trial 数: {good_idx.sum()}')
        print('被整对剔除的图片名:')
        print(sorted(bad_pics))
    else:
        rdm_clean, labels_clean = rdm, labels
        print('后处理：未发现全空白行/列')

    # 3. 保存干净 RDM
    rdm_df = pd.DataFrame(rdm_clean, index=labels_clean, columns=labels_clean)
    rdm_df.to_csv(OUT_CSV)
    print(f'干净 RDM 已保存 → {OUT_CSV}')

    # 4. 画图
    blue_yellow_cmap = LinearSegmentedColormap.from_list('by', ['#0055ff', '#f7f700'])
    plt.figure(figsize=(10, 9))
    sns.heatmap(rdm_df, cmap=blue_yellow_cmap,
                xticklabels=False, yticklabels=False,
                cbar_kws={'label': '1 - Pearson r'})
    plt.title('RDM: ERP (成对剔除全空白, blue→yellow)')
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=300)
    plt.show()
    print(f'热力图已保存 → {OUT_PNG}')

    # 5. 输出保留清单（只留图片名，去重）
    pic_keep = pd.Series(labels_clean).str.rsplit('_', n=1).str[0].drop_duplicates().sort_values()
    pic_keep.to_csv(OUT_CSV.with_name('kept_pics.txt'), index=False, header=False)
    print(f'保留图片清单（去重）→ {OUT_CSV.with_name("kept_pics.txt")}')

if __name__ == '__main__':
    main()