# -*- coding: utf-8 -*-
"""Step 2: 字频全维度分析"""
import os, json, pickle, math, csv
import numpy as np, pandas as pd
from collections import Counter
from scipy import stats
from scipy.optimize import curve_fit
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("WN_WORK", os.path.join(ROOT, "work"))
STAT = os.path.join(WORK, "stats")
meta = json.load(open(os.path.join(STAT, "meta.json"), encoding="utf-8"))
d = pickle.load(open(os.path.join(STAT, "char_counts.pkl"), "rb"))
gcount = d["global"]; per_book = d["per_book"]
total = sum(gcount.values())
print("total cjk", total, "unique", len(gcount))

# ---------- global char freq ----------
items = sorted(gcount.items(), key=lambda x: (-x[1], -x[0]))
rows = []
cum = 0
for r, (ch, c) in enumerate(items, 1):
    cum += c
    rows.append({"rank": r, "char": chr(ch), "count": c, "share": c/total, "cum_share": cum/total})
cf = pd.DataFrame(rows)
cf.to_csv(os.path.join(STAT, "char_freq_global.csv"), index=False, encoding="utf-8-sig")
print(cf.head(30).to_string())

# coverage thresholds
def rank_at(frac):
    return int(cf.loc[cf.cum_share >= frac, "rank"].iloc[0])
cov = {f"{int(f*100)}%": rank_at(f) for f in [0.1,0.25,0.5,0.75,0.9,0.95,0.99,0.999]}
print("coverage", cov)
# hapax
hap1 = int((cf["count"] == 1).sum()); hap2 = int((cf["count"] == 2).sum()); le5 = int((cf["count"] <= 5).sum())
print("hapax", hap1, "<=5", le5)
rare_chars = "".join(cf.loc[cf["count"]==1, "char"].tolist())
# entropy / diversity
p = cf["count"].values / total
entropy = -(p * np.log2(p)).sum()
simpson = (p**2).sum()
print("entropy bits", entropy, "simpson", simpson, "effective vocab 2^H", 2**entropy)

# Zipf fit: rank 1..N top
top = cf[cf["rank"] <= 5000]
x = np.log(top["rank"].values); y = np.log(top["count"].values)
slope, intercept, rval, pval, se = stats.linregress(x, y)
print("zipf slope", slope, "R2", rval**2)
# Mandelbrot? skip.

# ---------- per-book char metrics + Heaps ----------
def entropy_of(counts_arr, n):
    p = counts_arr / n
    return float(-(p * np.log2(p)).sum())

book_rows = []
top_chars_rows = []
distinct_rows = []
heaps_rows = []
global_share = {chr(k): v/total for k, v in gcount.items()}
# precompute global log share dict for speed
glob_items = {k: v for k, v in gcount.items()}

for m in meta:
    idx = m["idx"]
    cc = per_book[idx]
    n = sum(cc.values())
    arr = np.array(sorted(cc.values(), reverse=True), dtype=np.float64)
    uniq = len(cc)
    h1 = int((arr == 1).sum())
    ent = entropy_of(arr, n)
    top1 = max(cc.items(), key=lambda kv: kv[1])
    top1_ch = chr(top1[0])
    top10_share = arr[:10].sum() / n
    # chars needed for 90% coverage
    cum = np.cumsum(arr); c90 = int(np.searchsorted(cum, 0.9 * n) + 1); c50 = int(np.searchsorted(cum, 0.5 * n) + 1)
    # TTR, Herdan, Zipf slope (top 1000)
    ttr = uniq / n
    herdan = math.log(uniq) / math.log(n)
    k = min(1000, uniq)
    sl, ic, rv, pv, sev = stats.linregress(np.log(np.arange(1, k+1)), np.log(arr[:k]))
    # frequency of key function chars
    def share_of(ch): return cc.get(ord(ch), 0) / n
    book_rows.append({
        "idx": idx, "title": m["title"], "author": m["author"], "cjk_chars": n, "unique_cjk": uniq,
        "hapax_count": h1, "hapax_ratio": h1 / uniq, "entropy_bits": round(ent, 3),
        "eff_vocab": round(2**ent, 1), "simpson_conc": round(float((arr/n)**2 @ np.ones_like(arr)) if False else float(((arr/n)**2).sum()), 5),
        "top1_char": top1_ch, "top1_share": round(top1[1]/n, 5), "top10_share": round(float(top10_share), 4),
        "chars_for_50pct": c50, "chars_for_90pct": c90, "ttr": round(ttr, 5), "herdan_c": round(herdan, 4),
        "zipf_slope": round(float(sl), 3), "zipf_r2": round(float(rv**2), 4),
        "share_de": round(share_of("的"), 4), "share_wo": round(share_of("我"), 4), "share_ta": round(share_of("他"), 4),
        "share_ni": round(share_of("你"), 4), "share_le": round(share_of("了"), 4), "share_zhe": round(share_of("这"), 4),
        "share_yi": round(share_of("一"), 4), "share_ren": round(share_of("人"), 4), "share_xin": round(share_of("心"), 4),
    })
    # top 15 chars (exclude none; chars are CJK)
    tc = sorted(cc.items(), key=lambda kv: -kv[1])[:15]
    top_chars_rows.append({"idx": idx, "title": m["title"], **{f"top{i+1}": f"{chr(k)}({v})" for i, (k, v) in enumerate(tc)}})
    # distinctive chars by log2 fold change of share, count >= 10
    ds = []
    for k, v in cc.items():
        if v < 10: continue
        gs = (glob_items.get(k, 1) + 100) / (total + 100*len(glob_items))
        bs = (v + 0.5) / (n + 0.5*uniq)
        l2 = math.log2(bs/gs)
        ds.append((l2, chr(k), v, round(bs*1000, 2)))
    ds.sort(reverse=True)
    for rank, (l2, ch, v, pm) in enumerate(ds[:12], 1):
        distinct_rows.append({"idx": idx, "title": m["title"], "rank": rank, "char": ch, "count": v, "per_mille": pm, "log2_fc": round(l2, 2)})
    # Heaps curve: checkpoint sampling
    txt = open(os.path.join(WORK, "corpus", f"{idx:03d}.txt"), encoding="utf-8").read()
    cjk = np.frombuffer(re.sub(r"[^\u4e00-\u9fff]", "", txt).encode("utf-32-le"), dtype="<u4") if False else None
    # faster: strip non-cjk via translate? use regex sub
    cjks = re.sub(r"[^\u4e00-\u9fff]", "", txt)
    if len(cjks) > 0:
        steps = 10
        seen = set(); pts = []
        for s in range(1, steps+1):
            seg = cjks[: int(len(cjks)*s/steps)]
            seen = set(seg)
            pts.append((len(seg), len(seen)))
        xs = np.log([p[0] for p in pts[2:]]); ys = np.log([p[1] for p in pts[2:]])
        b, a, r, pv, sev = stats.linregress(xs, ys)
        heaps_rows.append({"idx": idx, "title": m["title"], "heaps_beta": round(float(b), 4), "heaps_K": round(float(np.exp(a)), 2), "heaps_r2": round(float(r**2), 4),
                           "v_at_10pct": pts[0][1], "v_at_50pct": pts[4][1], "v_final": pts[-1][1]})

bm = pd.DataFrame(book_rows)
bm.to_csv(os.path.join(STAT, "per_book_char_metrics.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(top_chars_rows).to_csv(os.path.join(STAT, "per_book_top_chars.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(distinct_rows).to_csv(os.path.join(STAT, "per_book_distinctive_chars.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(heaps_rows).to_csv(os.path.join(STAT, "per_book_heaps.csv"), index=False, encoding="utf-8-sig")

summary = {
    "total_cjk": total, "unique_cjk": len(gcount), "coverage": cov,
    "hapax_count": hap1, "hapax_ratio_of_vocab": hap1/len(gcount), "hapax_ratio_of_total": hap1/total,
    "le5_count": le5, "entropy_bits": entropy, "perplexity": 2**entropy, "simpson": float(simpson),
    "zipf_slope": float(slope), "zipf_intercept": float(intercept), "zipf_r2": float(rval**2),
    "top100_share": float(cf.cum_share.iloc[min(99, len(cf) - 1)]),
    "top500_share": float(cf.cum_share.iloc[min(499, len(cf) - 1)]),
    "top1000_share": float(cf.cum_share.iloc[min(999, len(cf) - 1)]),
    "rare_char_sample": rare_chars[:200],
}
json.dump(summary, open(os.path.join(STAT, "char_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

print("\n=== per-book char metrics describe ===")
print(bm[["unique_cjk","hapax_ratio","entropy_bits","eff_vocab","top1_share","chars_for_90pct","herdan_c","zipf_slope","zipf_r2","share_de","share_wo","share_ta","share_ni"]].describe().round(3).to_string())
print("\n=== most unique chars ===")
print(bm.sort_values("unique_cjk", ascending=False)[["idx","title","unique_cjk","entropy_bits","hapax_ratio"]].head(10).to_string())
print("\n=== least unique chars ===")
print(bm.sort_values("unique_cjk")[["idx","title","unique_cjk","entropy_bits","hapax_ratio"]].head(10).to_string())
print("\n=== heaps ===")
print(pd.DataFrame(heaps_rows)[["heaps_beta","heaps_K","heaps_r2"]].describe().round(3).to_string())
print("summary", json.dumps(summary, ensure_ascii=False)[:800])
