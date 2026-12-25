# -*- coding: utf-8 -*-
"""Step 3: jieba 全量分词（HMM 新词发现）-> 每本书词频 + 全局词频"""
import os, json, re, pickle, time, logging
from collections import Counter
from multiprocessing import Pool
import jieba

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("WN_WORK", os.path.join(ROOT, "work"))
STAT = os.path.join(WORK, "stats")
WC = os.path.join(WORK, "word_counts"); os.makedirs(WC, exist_ok=True)
meta = json.load(open(os.path.join(STAT, "meta.json"), encoding="utf-8"))
CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")
NAME_RE = re.compile(r"^[\u4e00-\u9fff·]{2,8}$")

def work(m):
    jieba.setLogLevel(logging.WARNING)
    idx = m["idx"]
    text = open(os.path.join(WORK, "corpus", f"{idx:03d}.txt"), encoding="utf-8").read()
    cnt = Counter()
    total = 0
    len_dist = Counter()
    latin_tok = 0
    for w in jieba.cut(text, HMM=True):
        if not w.strip(): continue
        if CJK_RE.match(w) and len(w) <= 10:
            cnt[w] += 1
            total += 1
            len_dist[min(len(w), 5)] += 1
        elif re.match(r"^[A-Za-z]{2,}$", w):
            latin_tok += 1
    with open(os.path.join(WC, f"{idx:03d}.pkl"), "wb") as f:
        pickle.dump(dict(cnt), f)
    top = cnt.most_common(30)
    stats = {"idx": idx, "title": m["title"], "total_tokens": total, "unique_words": len(cnt),
             "hapax_words": sum(1 for v in cnt.values() if v == 1),
             "top_words_raw": top, "len_dist": dict(len_dist), "latin_tokens": latin_tok}
    return stats

if __name__ == "__main__":
    t0 = time.time()
    res = []
    with Pool(2) as pool:
        for s in pool.imap_unordered(work, meta, chunksize=1):
            res.append(s)
            print(f"[{time.time()-t0:6.1f}s] {s['idx']:3d} {s['title']} tokens={s['total_tokens']} uniq={s['unique_words']}", flush=True)
    res.sort(key=lambda x: x["idx"])
    json.dump(res, open(os.path.join(STAT, "word_stats.json"), "w", encoding="utf-8"), ensure_ascii=False)
    # aggregate global
    g = Counter()
    for s in res:
        c = pickle.load(open(os.path.join(WC, f"{s['idx']:03d}.pkl"), "rb"))
        g.update(c)
    with open(os.path.join(STAT, "word_counts_global.pkl"), "wb") as f:
        pickle.dump(dict(g), f)
    print("GLOBAL unique words", len(g), "total tokens", sum(g.values()), "elapsed", round(time.time()-t0,1))
