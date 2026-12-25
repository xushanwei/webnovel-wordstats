# -*- coding: utf-8 -*-
"""生成 3 本迷你「假书」用于冒烟测试（不涉及任何真实作品内容）。

用法：python tests/make_sample_corpus.py [输出目录]
默认输出到 <repo>/books_smoke
"""
import os
import sys

SENTS = [
    "他抬起头，目光落在远处那道剑光上。",
    "“你说什么？”青年皱起眉头，似乎不太相信。",
    "瞬间，一股寒气自脚底升起，他不由自主地后退了半步。",
    "天空裂开一道缝隙，巨大的虚影缓缓降临。",
    "系统提示音在他脑海中响起，任务完成度百分之三十七。",
    "与此同时，另一边的战场上，喊杀声震天。",
    "老者微微颔首，眼中闪过一丝赞许。",
    "这一剑之后，整座山都安静了下来……",
]


def make_book(path, title, author, seed, chapters=12):
    import random
    rnd = random.Random(seed)
    out = ["内容简介：这是一本用于测试的合成文本，不含任何真实作品内容。", ""]
    for c in range(1, chapters + 1):
        out.append(f"第{c}章 第{c}段试炼")
        out.append("")
        for _ in range(rnd.randint(18, 26)):
            out.append("".join(rnd.choice(SENTS) for _ in range(rnd.randint(2, 4))))
        out.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    return path


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dst = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "books_smoke")
    os.makedirs(dst, exist_ok=True)
    specs = [
        (1, "测试之书甲", "测试作者"),
        (2, "测试之书乙", "测试作者"),
        (3, "测试之书丙", "另一作者"),
    ]
    for idx, title, author in specs:
        p = os.path.join(dst, f"{idx:03d}《{title}》作者：{author}.txt")
        make_book(p, title, author, seed=idx)
        print("written", p)
    print("共", len(specs), "本，目录：", dst)


if __name__ == "__main__":
    main()
