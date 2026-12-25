# -*- coding: utf-8 -*-
"""下载中文停用词表（来源：github.com/goto456/stopwords，MIT/公开许可）。

用法：
    python src/fetch_stopwords.py            # 装到 <repo>/work/dict
    python src/fetch_stopwords.py --dir DIR  # 自定义目录

04 / 07 脚本会在运行时自动调用 ensure_stopwords()，因此一般无需手动执行。
网络不可用时会退回内置的紧凑停用词表，保证流程不中断（分析质量略降）。
"""
import os
import sys
import urllib.request

BASE = "https://raw.githubusercontent.com/goto456/stopwords/master/"
FILES = ["cn_stopwords.txt", "hit_stopwords.txt", "baidu_stopwords.txt"]

FALLBACK = """的 了 在 是 我 有 和 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 着 没有 看 好
自己 这 那 他 她 它 们 个 中 大 为 上 来 用 们 到 时 与 及 或 而 但 却 则 因 为 所以 如果 虽然
然后 现在 已经 还是 就是 这样 那样 什么 怎么 为什么 因为 可以 这个 那个 我们 你们 他们
之 其 于 以 被 把 将 让 给 对 从 向 往 于 呢 吧 啊 吗 哦 嗯 呀 哈 嘿 唉 咦 噢 喔
地 得 过 又 再 还 才 只 更 最 太 越 很 挺 蛮 稍 略 几 许多 一些 有点 有些 一点
说道 喃喃 开口 忽然 突然 顿时 立刻 马上 瞬间 片刻 此时 此刻 这时 那时 之后 之前
""".split()


def ensure_stopwords(work_dir):
    """确保 work/dict 下三张停用词表存在，返回目录路径。"""
    d = os.path.join(work_dir, "dict")
    os.makedirs(d, exist_ok=True)
    for fn in FILES:
        p = os.path.join(d, fn)
        if os.path.exists(p) and os.path.getsize(p) > 100:
            continue
        try:
            with urllib.request.urlopen(BASE + fn, timeout=20) as r:
                data = r.read()
            if len(data) > 100:
                open(p, "wb").write(data)
                print("downloaded", fn, len(data), "bytes")
                continue
        except Exception as e:
            print("download failed", fn, e)
        # 兜底：写内置词表
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(FALLBACK))
        print("fallback written", fn)
    return d


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    work = os.path.join(root, "work")
    if "--dir" in sys.argv:
        work = sys.argv[sys.argv.index("--dir") + 1]
    d = ensure_stopwords(work)
    total = sum(len(open(os.path.join(d, f), encoding="utf-8", errors="ignore").read().splitlines()) for f in FILES)
    print("stopwords ready at", d, "lines", total)
