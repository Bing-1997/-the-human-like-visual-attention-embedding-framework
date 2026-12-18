#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
剔除无飞机图像 → 平均面积 → K=3 聚类 → 汇总表 + 可视化
"""
import os
import xml.etree.ElementTree as ET
from glob import glob

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

XML_DIR = r"E:\EEG-RSA\label"

# ---------- 解析 ----------
def parse_one(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    areas = []
    for obj in root.iter("object"):
        if obj.findtext("name") == "airplane":
            box = obj.find("bndbox")
            xmin = int(box.findtext("xmin"))
            ymin = int(box.findtext("ymin"))
            xmax = int(box.findtext("xmax"))
            ymax = int(box.findtext("ymax"))
            areas.append((xmax - xmin) * (ymax - ymin))

    if not areas:          # 无飞机
        return None
    avg = sum(areas) / len(areas)
    filename = os.path.splitext(os.path.basename(xml_path))[0] + ".jpg"
    return filename, avg

# ---------- 主 ----------
def main():
    xml_list = glob(os.path.join(XML_DIR, "*.xml"))
    records = [parse_one(x) for x in xml_list]
    records = [r for r in records if r]              # 剔除 None
    df = pd.DataFrame(records, columns=["filename", "average_area"])
    print(f"含飞机图像共 {len(df)} 张")

    # ---- K=3 聚类 ----
    X = df[["average_area"]].values
    km = KMeans(n_clusters=3, n_init=20)
    labels = km.fit_predict(X)
    df["cluster"] = labels
    print(f"轮廓系数 = {silhouette_score(X, labels):.3f}")

    # ---- 保存结果 ----
    df.to_csv("final_cluster_k3.csv", index=False, encoding="utf-8-sig")
    print("已保存 final_cluster_k3.csv")

    # ---- 画图 ----
    plt.figure(figsize=(12, 4))

    # 子图 1：直方图
    plt.subplot(1, 2, 1)
    for k in sorted(df["cluster"].unique()):
        plt.hist(df[df["cluster"] == k]["average_area"],
                 bins=30, alpha=0.6, label=f"cluster {k}")
    plt.xlabel("average area")
    plt.ylabel("count")
    plt.legend()
    plt.title("Area distribution among 3 clusters")

    # 子图 2：散点图
    plt.subplot(1, 2, 2)
    plt.scatter(df.index, df["average_area"],
                c=df["cluster"], cmap="Set1", s=15)
    plt.xlabel("image index")
    plt.ylabel("average area")
    plt.title("Images clustered by area (K=3)")
    plt.tight_layout()
    plt.savefig("cluster_k3_plot.png", dpi=300)
    print("已保存聚类图：cluster_k3_plot.png")


if __name__ == "__main__":
    main()