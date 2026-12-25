# -*- coding: utf-8 -*-
"""Step 7: 全局高频词共现网络（每本抽样 3×8 万字，句内共现 + PMI）"""
import os, json, re, time, logging, pickle, itertools, math
from collections import Counter, defaultdict
from multiprocessing import Pool
import jieba, pandas as pd, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("WN_WORK", os.path.join(ROOT, "work"))

WORK = os.environ.get("WN_WORK", os.path.join(ROOT, "work")); STAT=os.path.join(WORK,"stats")
meta=json.load(open(os.path.join(STAT,"meta.json"),encoding="utf-8"))
from fetch_stopwords import ensure_stopwords
ensure_stopwords(WORK)
# load stopwords + top content words
SW=set()
for fn in ["cn_stopwords.txt","hit_stopwords.txt","baidu_stopwords.txt"]:
    for line in open(os.path.join(WORK,"dict",fn),encoding="utf-8",errors="ignore"):
        w=line.strip()
        if w: SW.add(w)
# reuse same extra as 04 via reading script? duplicate minimal
import importlib.util
# just load global counts and select top 100 content nouns/verbs by freq (len>=2, not stopword)
g=pickle.load(open(os.path.join(WORK,"stats","word_counts_global.pkl"),"rb"))
cands=[(w,c) for w,c in g.items() if len(w)>=2 and w not in SW and re.match(r"^[\u4e00-\u9fff]+$",w)]
cands.sort(key=lambda x:-x[1])
# exclude ultra-generic verbs/pronouns by list
exclude=set("知道 看着 说道 笑道 听到 看到 发现 仿佛 似乎 然后 于是 只是 不过 因为 所以 但是 可是 如果 虽然 已经 还是 就是 于是 出来 起来 下来 上来 过来 过去 一起 一样 一定 一直 一下 一点 一些 有些 所有 很多 许多 非常 十分 特别 真的 果然 竟然 居然 还有 没有 不能 不会 不要 可以 可能 应该 需要 开始 成为 出现 感觉 好像 突然 忽然 立刻 马上 顿时 终于 毕竟 到底 难道 简直 几乎 甚至 而且 并且 或者 另外 同时 此时 这时 那时 现在 今天 明天 昨天 一年 一天 一次 一眼 一声 一句 一边 众人 大家 别人 东西 事情 问题 地方 时间 身体 眼睛 声音 手中 面前 身后 周围 心中 这是 像是 一种 只能 想要 肯定 或许 只见 变得 成了 一样 一般 之中 之下 之上 之外 之内 之间 很快 此刻 如今 刚才 刚刚 整个 不少 自然 当然 确实".split())
cands=[x for x in cands if x[0] not in exclude]
# choose top 90 as network vocab
VOC=[w for w,c in cands[:90]]; vidx={w:i for i,w in enumerate(VOC)}
print("vocab",len(VOC),VOC[:50])

def work(m):
    jieba.setLogLevel(logging.WARNING)
    idx=m["idx"]; text=open(os.path.join(WORK,"corpus",f"{idx:03d}.txt"),encoding="utf-8").read(); L=len(text); seg=80000
    if L>3*seg+2000:
        mid=L//2; samples=[text[3000:3000+seg],text[mid-seg//2:mid+seg//2],text[-seg-2000:-2000]]
    else: samples=[text]
    co=Counter(); unigram=Counter(); total=0
    for s in samples:
        # split into sentences
        for sent in re.split(r"[。！？!?…\n]+", s):
            if not sent.strip(): continue
            ws=set()
            for w in jieba.cut(sent, HMM=True):
                total+=1
                j=vidx.get(w)
                if j is not None: ws.add(j); unigram[j]+=1
            ws=list(ws)
            if len(ws)>1 and len(ws)<=15:
                for a,b in itertools.combinations(sorted(ws),2): co[(a,b)]+=1
    return dict(co), dict(unigram), total

if __name__=="__main__":
    t0=time.time()
    co_all=Counter(); uni_all=Counter(); tot_all=0
    with Pool(2) as pool:
        for i,(co,uni,tot) in enumerate(pool.imap_unordered(work, meta, chunksize=1)):
            co_all.update(co); uni_all.update(uni); tot_all+=tot
            if i%10==0: print(f"[{time.time()-t0:.0f}s] {i}/100", flush=True)
    # PMI over sentences approx: p(w) = unigram count/total; p(a,b)=co/total
    rows=[]
    for (a,b),c in co_all.items():
        if c<40: continue
        pmi=math.log2((c/tot_all)/((uni_all[a]/tot_all)*(uni_all[b]/tot_all))) if uni_all[a]>0 and uni_all[b]>0 else 0
        rows.append({"w1":VOC[a],"w2":VOC[b],"cooc":c,"pmi":round(pmi,3),"w1_count":uni_all[a],"w2_count":uni_all[b]})
    ed=pd.DataFrame(rows); ed.to_csv(os.path.join(STAT,"cooccur_edges.csv"),index=False,encoding="utf-8-sig")
    print("edges",len(ed),"total sampled tokens",tot_all)
    print(ed.sort_values("cooc",ascending=False).head(20).to_string())
