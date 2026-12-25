# -*- coding: utf-8 -*-
"""Step 2b: 章节切分与章长统计（章长均值/中位/极值/P90/变异系数）

输入：work/corpus/NNN.txt、work/stats/meta.json
输出：work/stats/chapter_lengths.csv
"""
import os
import re
import json

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("WN_WORK", os.path.join(ROOT, "work"))
STAT = os.path.join(WORK, "stats")
CORPUS = os.path.join(WORK, "corpus")

CHAPTER_PAT = re.compile(
    r"^\s*(?:第\s*[0-9零一二三四五六七八九十百千万两〇]{1,12}\s*[章节回卷部集篇节]"
    r"|[【\[]?第[0-9零一二三四五六七八九十百千万两〇]{1,12}[章节回卷部集篇节][】\]]?"
    r"|卷\s*[0-9零一二三四五六七八九十百]{1,6}|Chapter\s*\d+|楔子|序章|序言|引子|后记|尾声|番外)",
    re.I,
)


def chapters_of(text):
    """按章节标题切分，返回每章汉字数列表。"""
    cjk = lambda s: sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    lens, buf = [], []
    for line in text.split("\n"):
        t = line.strip()
        if t and len(t) < 60 and CHAPTER_PAT.match(t):
            if buf:
                lens.append(cjk("\n".join(buf)))
            buf = []
        else:
            buf.append(line)
    if buf:
        lens.append(cjk("\n".join(buf)))
    # 丢掉标题后的空章与异常短章（<100 字，多为目录行）
    return [n for n in lens if n >= 100]


def main():
    metas = json.load(open(os.path.join(STAT, "meta.json"), encoding="utf-8"))
    rows = []
    for m in metas:
        p = os.path.join(CORPUS, f"{m['idx']:03d}.txt")
        if not os.path.exists(p):
            continue
        text = open(p, encoding="utf-8", errors="ignore").read()
        lens = chapters_of(text)
        if not lens:
            continue
        arr = np.array(lens, dtype=float)
        rows.append({
            "idx": m["idx"],
            "chapter_cv": round(float(arr.std() / arr.mean()), 3),
            "median_chapter_chars": int(np.median(arr)),
            "p90_chapter_chars": int(np.percentile(arr, 90)),
            "max_chapter_chars": int(arr.max()),
            "min_chapter_chars": int(arr.min()),
            "chapter_mean_chars": int(arr.mean()),
            "chapter_n_valid": int(arr.size),
        })
        print(m["idx"], m["title"], "chapters", arr.size, "median", int(np.median(arr)), flush=True)
    df = pd.DataFrame(rows).sort_values("idx")
    df.to_csv(os.path.join(STAT, "chapter_lengths.csv"), index=False, encoding="utf-8-sig")
    print("DONE books", len(df), "median cv", round(df.chapter_cv.median(), 3))


if __name__ == "__main__":
    main()
