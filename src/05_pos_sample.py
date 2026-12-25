# -*- coding: utf-8 -*-
"""Step 5: 词性标注抽样（每本 15 万字符，HMM=True）-> 词性分布 / 人名地名 / 成语"""
import os, json, re, time, logging, pickle
from collections import Counter
from multiprocessing import Pool
import jieba, jieba.posseg as pseg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("WN_WORK", os.path.join(ROOT, "work"))
STAT = os.path.join(WORK, "stats")
meta = json.load(open(os.path.join(STAT, "meta.json"), encoding="utf-8"))

def work(m):
    jieba.setLogLevel(logging.WARNING)
    idx = m["idx"]
    text = open(os.path.join(WORK, "corpus", f"{idx:03d}.txt"), encoding="utf-8").read()
    L = len(text); seg = 50000
    if L > 3*seg + 10000:
        mid = L//2
        samples = [text[5000:5000+seg], text[mid-seg//2:mid+seg//2], text[-seg-5000:-5000]]
    else:
        samples = [text]
    pos = Counter(); names = Counter(); places = Counter(); orgs = Counter(); nz = Counter(); idioms = Counter(); onoma = Counter()
    total = 0
    for s in samples:
        for w, p in pseg.cut(s, HMM=True):
            if not w.strip(): continue
            pos[p] += 1; total += 1
            if p in ("nr", "nrt", "nrfg") and 2 <= len(w) <= 5: names[w] += 1
            elif p == "ns" and len(w) >= 2: places[w] += 1
            elif p == "nt" and len(w) >= 2: orgs[w] += 1
            elif p == "nz" and len(w) >= 2: nz[w] += 1
            elif p == "i" and len(w) >= 3: idioms[w] += 1
            elif p == "o": onoma[w] += 1
    return {"idx": idx, "title": m["title"], "sampled_tokens": total, "pos_counts": dict(pos),
            "names": names.most_common(40), "places": places.most_common(20), "orgs": orgs.most_common(15),
            "nz": nz.most_common(20), "idioms": idioms.most_common(20), "onoma": onoma.most_common(20)}

if __name__ == "__main__":
    t0 = time.time(); res = []
    with Pool(2) as pool:
        for r in pool.imap_unordered(work, meta, chunksize=1):
            res.append(r); print(f"[{time.time()-t0:6.1f}s] {r['idx']:3d} {r['title']} tokens={r['sampled_tokens']} names={len(r['names'])}", flush=True)
    res.sort(key=lambda x: x["idx"])
    json.dump(res, open(os.path.join(STAT, "pos_sample.json"), "w", encoding="utf-8"), ensure_ascii=False)
    # aggregate POS
    agg = Counter()
    for r in res: agg.update(r["pos_counts"])
    tot = sum(agg.values())
    print("POS distribution:", {k: round(v/tot*100, 2) for k, v in agg.most_common()})
