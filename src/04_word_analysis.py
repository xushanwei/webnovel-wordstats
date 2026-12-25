# -*- coding: utf-8 -*-
"""Step 4: 词频全维度分析（全局/单本/题材/特征词/聚类/TF-IDF/套路短语）"""
import os, json, pickle, math, re, time
import numpy as np, pandas as pd
from collections import Counter, defaultdict
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("WN_WORK", os.path.join(ROOT, "work"))
STAT = os.path.join(WORK, "stats")
WC = os.path.join(WORK, "word_counts")
meta = json.load(open(os.path.join(STAT, "meta.json"), encoding="utf-8"))
genre_of = {m["idx"]: m["genre"] for m in meta}
title_of = {m["idx"]: m["title"] for m in meta}

def load_stopwords():
    sw = set()
    for fn in ["cn_stopwords.txt", "hit_stopwords.txt", "baidu_stopwords.txt"]:
        p = os.path.join(WORK, "dict", fn)
        if os.path.exists(p):
            for line in open(p, encoding="utf-8", errors="ignore"):
                w = line.strip()
                if w: sw.add(w)
    # 补充常见代词/虚词/网文高频泛用词
    extra = ["自己","什么","怎么","这样","那样","知道","觉得","看着","说道","笑道","一个","两个","这个","那个","这些","那些","这里","那里","时候","已经","还是","可是","但是","因为","所以","如果","虽然","然后","于是","只是","不过","出来","起来","下来","上来","过来","过去","进去","回去","一起","一样","一定","一直","一下","一点","一些","有些","所有","很多","许多","非常","十分","特别","真的","果然","竟然","居然","还是","还有","没有","不能","不会","不要","可以","可能","应该","需要","开始","成为","发现","出现","感觉","仿佛","似乎","好像","突然","忽然","立刻","马上","顿时","终于","毕竟","到底","难道","简直","几乎","甚至","而且","并且","或者","另外","同时","此时","这时","那时","现在","今天","明天","昨天","一年","一天","一次","一眼","一声","一句","一边","一边儿","众人","大家","别人","东西","事情","问题","地方"]
    sw.update(extra)
    # 纯标点/单字虚词过滤由 token 正则保证
    return sw

from fetch_stopwords import ensure_stopwords
ensure_stopwords(WORK)
SW = load_stopwords()
print("stopwords", len(SW))

g = pickle.load(open(os.path.join(STAT, "word_counts_global.pkl"), "rb"))
G = sum(g.values()); V = len(g)
print("global word tokens", G, "unique", V)
items = sorted(g.items(), key=lambda x: (-x[1], x[0]))
rows = []; cum = 0
for r, (w, c) in enumerate(items[:2000], 1):
    cum += c
    rows.append({"rank": r, "word": w, "count": c, "share": c/G, "cum_share": cum/G})
gw = pd.DataFrame(rows)
gw.to_csv(os.path.join(STAT, "word_freq_global_top2000.csv"), index=False, encoding="utf-8-sig")
print(gw.head(40).to_string())

# content words (no stopwords, len>=2? keep 1 too but filter later)
content_items = [(w,c) for w,c in items if w not in SW]
content_total = sum(c for _,c in content_items)
top_content = [x for x in content_items if len(x[0])>=2][:500]
pd.DataFrame([{"rank":i+1,"word":w,"count":c,"share":c/G,"per_10k":c/G*10000} for i,(w,c) in enumerate(top_content)]).to_csv(os.path.join(STAT, "word_freq_global_content_top500.csv"), index=False, encoding="utf-8-sig")
print("\nTOP CONTENT:")
for i,(w,c) in enumerate(top_content[:60]):
    print(f"{i+1}.{w}:{c}", end="  ")
print()

# global stats
arr = np.array([c for _,c in items], dtype=np.float64)
def entropy(arr): 
    p = arr/arr.sum(); return float(-(p*np.log2(p)).sum())
cov = {}
c0 = 0
for r,(w,c) in enumerate(items,1):
    c0 += c
    for th in [0.25,0.5,0.75,0.9,0.95,0.99,0.999]:
        key = f"{int(th*100)}%"
        if key not in cov and c0 >= th*G: cov[key] = r
hap = int((arr==1).sum())
# zipf fit on rank ranges
def zfit(k):
    a = arr[:k]
    sl,ic,rv,pv,se = stats.linregress(np.log(np.arange(1,len(a)+1)), np.log(a))
    return float(sl), float(rv**2)
zf_all = zfit(min(20000,V)); zf_mid = zfit(5000)
print("\ncoverage", cov, "hapax", hap, "entropy", entropy(arr), "zipf20k", zf_all, "zipf5k", zf_mid)

# word length distribution
wl = Counter()
for m in meta: pass
ws = json.load(open(os.path.join(STAT, "word_stats.json"), encoding="utf-8"))
for s in ws:
    for k,v in s["len_dist"].items(): wl[int(k)] += v
wl_total = sum(wl.values())
print("word len dist", {k: round(v/wl_total*100,2) for k,v in sorted(wl.items())})

# ---------- per-book ----------
book_rows=[]; top_word_rows=[]; distinct_rows=[]
book_counters={}
for m in meta:
    book_counters[m["idx"]]=pickle.load(open(os.path.join(WC,f"{m['idx']:03d}.pkl"),"rb"))
from collections import Counter as _C
DF=_C()
for _c in book_counters.values(): DF.update(_c.keys())
print("doc freq vocab", len(DF), "df==1 words", sum(1 for v in DF.values() if v==1), "df>=2", sum(1 for v in DF.values() if v>=2))
for m in meta:
    idx=m["idx"]; c=book_counters[idx]
    n=sum(c.values()); uniq=len(c)
    a=np.array(sorted(c.values(), reverse=True), dtype=np.float64)
    h1=int((a==1).sum())
    ent=entropy(a)
    content_tok=sum(v for k,v in c.items() if k not in SW)
    topitem=max(c.items(), key=lambda kv: kv[1])
    top10=float(a[:10].sum()/n)
    k=min(2000,uniq)
    sl,ic,rv,pv,se=stats.linregress(np.log(np.arange(1,k+1)), np.log(a[:k]))
    single_tok=wl_book = sum(v for k,v in c.items() if len(k)==1)
    mean_len=sum(len(k)*v for k,v in c.items())/n
    # top content words
    cw=[(w,v) for w,v in c.items() if w not in SW and len(w)>=2]
    cw.sort(key=lambda x:-x[1])
    top10c=cw[:10]
    # content share top10
    top10_share=sum(v for _,v in cw[:10])/max(1,content_tok)
    book_rows.append({"idx":idx,"title":m["title"],"author":m["author"],"genre":m["genre"],
        "total_tokens":n,"unique_words":uniq,"hapax_words":h1,"hapax_ratio":round(h1/uniq,4),
        "entropy_bits":round(ent,3),"eff_vocab":round(2**ent,1),"ttr":round(uniq/n,5),
        "herdan_c":round(math.log(uniq)/math.log(n),4),"zipf_slope":round(float(sl),3),"zipf_r2":round(float(rv**2),4),
        "top1_word":topitem[0],"top1_word_share":round(topitem[1]/n,5),"top10_word_share":round(top10,4),
        "content_token_ratio":round(content_tok/n,4),"single_char_token_ratio":round(single_tok/n,4),
        "mean_word_len":round(mean_len,3),"top10_content_share":round(top10_share,4),
        "exclusive_words":sum(1 for w in c if DF[w]==1),"exclusive_word_ratio":round(sum(1 for w in c if DF[w]==1)/uniq,4)})
    top_word_rows.append({"idx":idx,"title":m["title"],"genre":m["genre"],
        **{f"w{i+1}":f"{w}({v})" for i,(w,v) in enumerate(cw[:15])}})
    # distinctive words (log2 fold change, count>=10, len>=2, not stopword)
    ds=[]
    for w,v in c.items():
        if v<10 or len(w)<2 or w in SW: continue
        gr=(g.get(w,0)+50)/(G+50*V)
        br=(v+0.5)/(n+0.5*uniq)
        ds.append((math.log2(br/gr), w, v, round(br*1e4,2)))
    ds.sort(reverse=True)
    for rank,(l2,w,v,pm) in enumerate(ds[:15],1):
        distinct_rows.append({"idx":idx,"title":m["title"],"genre":m["genre"],"rank":rank,"word":w,"count":v,"per_10k":pm,"log2_fc":round(l2,2)})
bm=pd.DataFrame(book_rows)
bm.to_csv(os.path.join(STAT,"per_book_word_metrics.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(top_word_rows).to_csv(os.path.join(STAT,"per_book_top_words.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(distinct_rows).to_csv(os.path.join(STAT,"per_book_distinctive_words.csv"), index=False, encoding="utf-8-sig")
print("\n=== per-book word metrics ===")
print(bm[["total_tokens","unique_words","hapax_ratio","entropy_bits","ttr","herdan_c","zipf_slope","zipf_r2","content_token_ratio","single_char_token_ratio","mean_word_len","top1_word_share","top10_content_share","exclusive_words","exclusive_word_ratio"]].describe().round(3).to_string())
print("\n=== top unique words ==="); print(bm.sort_values("unique_words",ascending=False)[["idx","title","genre","unique_words","entropy_bits"]].head(8).to_string())
print("\n=== top content token ratio ==="); print(bm.sort_values("content_token_ratio",ascending=False)[["idx","title","genre","content_token_ratio","single_char_token_ratio","mean_word_len"]].head(8).to_string())
print("\n=== lowest content token ratio ==="); print(bm.sort_values("content_token_ratio")[["idx","title","genre","content_token_ratio","single_char_token_ratio","mean_word_len"]].head(8).to_string())

# ---------- genre aggregation ----------
genre_counts=defaultdict(Counter); genre_meta=defaultdict(list)
for m in meta:
    genre_counts[m["genre"]].update(book_counters[m["idx"]]); genre_meta[m["genre"]].append(m)
genre_rows=[]; genre_top=[]; genre_dist=[]
pickle.dump({k:dict(v) for k,v in genre_counts.items()}, open(os.path.join(STAT,"genre_word_counts.pkl"),"wb"))
all_genre_token=sum(sum(c.values()) for c in genre_counts.values())
for gn,c in genre_counts.items():
    n=sum(c.values())
    cw=[(w,v) for w,v in c.items() if w not in SW and len(w)>=2]; cw.sort(key=lambda x:-x[1])
    genre_top.append({"genre":gn,"books":len(genre_meta[gn]),"total_tokens":n,
                      **{f"w{i+1}":f"{w}({v})" for i,(w,v) in enumerate(cw[:20])}})
    ds=[]
    for w,v in c.items():
        if v<20 or len(w)<2 or w in SW: continue
        gr=(g.get(w,0)+50)/(G+50*V); br=(v+0.5)/(n+0.5*len(c))
        ds.append((math.log2(br/gr),w,v))
    ds.sort(reverse=True)
    for rank,(l2,w,v) in enumerate(ds[:15],1):
        genre_dist.append({"genre":gn,"rank":rank,"word":w,"count":v,"per_10k":round(v/n*1e4,2),"log2_fc":round(l2,2)})
pd.DataFrame(genre_top).to_csv(os.path.join(STAT,"genre_top_words.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(genre_dist).to_csv(os.path.join(STAT,"genre_distinctive_words.csv"), index=False, encoding="utf-8-sig")
print("\n=== genre top words ===")
for r in genre_top: print(r["genre"], r["books"], ":", " ".join([f"{r[f'w{i}']}" for i in range(1,9)]))

# ---------- TF-IDF similarity / PCA / clustering ----------
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
vocab_words=[w for w,c in content_items if len(w)>=2][:4000]
vidx={w:i for i,w in enumerate(vocab_words)}
X=np.zeros((len(meta),len(vocab_words)),dtype=np.float32)
for i,m in enumerate(meta):
    c=book_counters[m["idx"]]; n=sum(c.values())
    for w,j in vidx.items():
        v=c.get(w,0)
        if v: X[i,j]=v/n*1e4   # per 10k words term freq
idf=np.log((1+len(meta))/(1+(X>0).sum(axis=0)))+1
Xt=X*idf
Xt=Xt/np.linalg.norm(Xt,axis=1,keepdims=True)
S=cosine_similarity(Xt)
np.save(os.path.join(STAT,"book_cosine_sim.npy"), S)
sim_rows=[]
for i,m in enumerate(meta):
    s=S[i].copy(); s[i]=-1
    order=np.argsort(-s)[:5]
    sim_rows.append({"idx":m["idx"],"title":m["title"],"genre":m["genre"],
        **{f"sim{i+1}":f"{meta[j]['title']}({s[j]:.3f})" for i,j in enumerate(order)},
        "mean_sim":round(float(s.mean()),3)})
simdf=pd.DataFrame(sim_rows); simdf.to_csv(os.path.join(STAT,"book_similarity_top5.csv"), index=False, encoding="utf-8-sig")
# within-genre vs between
matches=[]
labels=[m["genre"] for m in meta]
for i in range(len(meta)):
    for j in range(i+1,len(meta)):
        matches.append((S[i,j], labels[i]==labels[j]))
mdf=pd.DataFrame(matches, columns=["sim","same_genre"])
print("\nsimilarity same-genre mean %.4f vs diff %.4f" % (mdf[mdf.same_genre].sim.mean(), mdf[~mdf.same_genre].sim.mean()))
# hierarchical clustering
Z=linkage(1-S, method="average")
clusters=fcluster(Z, t=11, criterion="maxclust")
cl=pd.DataFrame({"idx":[m["idx"] for m in meta],"title":[m["title"] for m in meta],"genre":labels,"cluster":clusters})
cl.to_csv(os.path.join(STAT,"book_clusters.csv"), index=False, encoding="utf-8-sig")
print(cl.groupby(["cluster","genre"]).size().unstack(fill_value=0).to_string())
# PCA 2D
pca=PCA(n_components=2, random_state=0).fit(Xt)
emb=pca.transform(Xt)
np.save(os.path.join(STAT,"book_pca.npy"), emb)
print("PCA explained var", pca.explained_variance_ratio_)

summary={"global_word_tokens":G,"global_unique_words":V,"content_token_ratio":content_total/G,
         "hapax_words":hap,"hapax_ratio":hap/V,"entropy_bits":entropy(arr),"perplexity":2**entropy(arr),
         "coverage":cov,"zipf_slope_20k":zf_all[0],"zipf_r2_20k":zf_all[1],"zipf_slope_5k":zf_mid[0],"zipf_r2_5k":zf_mid[1],
         "word_len_dist":{str(k):round(v/wl_total*100,2) for k,v in sorted(wl.items())},
         "same_genre_sim":float(mdf[mdf.same_genre].sim.mean()),"diff_genre_sim":float(mdf[~mdf.same_genre].sim.mean())}
json.dump(summary,open(os.path.join(STAT,"word_summary.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2)
print("\nSUMMARY:",json.dumps(summary,ensure_ascii=False)[:600])
