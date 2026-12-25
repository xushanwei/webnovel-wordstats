# -*- coding: utf-8 -*-
"""Step 8b: 文风、聚类、相似度、题材、网络、词性、套路词等图表"""
import os, json, pickle, math, itertools
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Patch
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.metrics.pairwise import cosine_similarity

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("WN_WORK", os.path.join(ROOT, "work")); STAT = os.path.join(WORK, "stats")
FIG = os.path.join(WORK, "figs")
from fonts_util import register_all
register_all()
sns.set_theme(style="whitegrid")
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC"]; plt.rcParams["axes.unicode_minus"] = False
GENRES = ["仙侠修真","玄幻奇幻","无限流悬疑","科幻","都市","历史","二次元同人","武侠","轻小说日常","游戏电竞","军事谍战"]
COLORS = {"仙侠修真":"#2E8B57","玄幻奇幻":"#8E44AD","无限流悬疑":"#34495E","科幻":"#2980B9","都市":"#E67E22","历史":"#B8860B","二次元同人":"#E84393","武侠":"#C0392B","轻小说日常":"#16A085","游戏电竞":"#7F8C8D","军事谍战":"#6D4C41"}
INK="#1f2937"
m = pd.read_csv(os.path.join(STAT, "master_table.csv"))
meta = json.load(open(os.path.join(STAT, "meta.json"), encoding="utf-8"))

# ---------- 5. 文风地图 ----------
fig, ax = plt.subplots(figsize=(12.5, 8), dpi=140)
for g in GENRES:
    s = m[m.genre==g]
    ax.scatter(s.avg_sentence_len, s.dialogue_ratio*100, s=np.sqrt(s.cjk_chars)/55, color=COLORS[g], alpha=.78,
               edgecolors="white", linewidths=.8, label=g, zorder=3)
notes = {77:(8,-14),18:(-10,10),15:(-40,-16),73:(8,8),47:(-36,12),99:(8,6),94:(8,-12),87:(8,8),81:(8,6),22:(8,8),50:(8,-14),96:(8,6),14:(8,8),13:(8,6),62:(8,8),93:(8,-14),10:(8,8),1:(8,6)}
for idx,(dx,dy) in notes.items():
    if not (m.idx==idx).any():
        continue  # 语料规模与默认 100 本不同时，跳过不存在的书目
    r = m[m.idx==idx].iloc[0]
    ax.annotate(r.title, (r.avg_sentence_len, r.dialogue_ratio*100), xytext=(dx,dy), textcoords="offset points", fontsize=8.5, color=INK,
                arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=.6))
ax.set_xlabel("平均句长（汉字/句）", fontsize=12); ax.set_ylabel("对话字数占比（%）", fontsize=12)
ax.set_title("文风地图：平均句长 × 对话占比（气泡大小 = 汉字总量）", fontsize=16, fontweight="bold", loc="left", color=INK, pad=12)
ax.legend(fontsize=8.5, ncol=4, frameon=False, loc="upper right", title="题材", title_fontsize=9)
sns.despine(); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "05_文风地图.png")); plt.close(fig)

# ---------- 6. PCA 题材聚类 ----------
emb = np.load(os.path.join(STAT, "book_pca.npy")); S = np.load(os.path.join(STAT, "book_cosine_sim.npy"))
fig, ax = plt.subplots(figsize=(13.5, 9.5), dpi=140)
for g in GENRES:
    ii = [i for i,x in enumerate(meta) if x["genre"]==g]
    ax.scatter(emb[ii,0], emb[ii,1], s=55, color=COLORS[g], alpha=.85, edgecolors="white", linewidths=.7, label=g, zorder=3)
from adjustText import adjust_text
from scipy.spatial.distance import cdist
D=cdist(emb,emb); np.fill_diagonal(D, 1e9); nn=D.min(axis=1)
toplen=set(np.argsort([-x["cjk_chars"] for x in meta])[:12].tolist())
show=[i for i in range(len(meta)) if nn[i]>np.percentile(nn,58) or i in toplen]
texts=[ax.text(emb[i,0], emb[i,1], meta[i]["title"], fontsize=6.6, color="#374151") for i in show]
adjust_text(texts, ax=ax, expand_points=(1.2,1.2), force_text=(0.35,0.45), force_points=(0.15,0.2), limit=300, arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.4, alpha=.55))
ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
ax.set_title("用 4000 个高频实词的 TF-IDF 向量做 PCA：100 本书自动抱团", fontsize=16, fontweight="bold", loc="left", color=INK, pad=12)
ax.legend(fontsize=8.5, ncol=4, frameon=False, loc="best")
sns.despine(); ax.grid(alpha=.2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "06_题材聚类PCA.png")); plt.close(fig)

# ---------- 7. 相似度热图 ----------
labels = [f"{x['idx']:03d} {x['title']}" for x in meta]
genres = [x["genre"] for x in meta]
row_colors = pd.Series([COLORS[g] for g in genres], index=labels, name="题材")
Z = linkage(1 - S, method="average")
cg = sns.clustermap(pd.DataFrame(S, index=labels, columns=labels), row_linkage=Z, col_linkage=Z,
                    cmap="mako_r", figsize=(14.5, 13.5), xticklabels=True, yticklabels=True,
                    row_colors=row_colors, col_colors=row_colors, dendrogram_ratio=(0.10,0.10), colors_ratio=0.018,
                    cbar_pos=(0.025, 0.86, 0.022, 0.10), cbar_kws={"label":"余弦相似度"})
cg.ax_heatmap.set_xticklabels(cg.ax_heatmap.get_xticklabels(), fontsize=4.6, rotation=90)
cg.ax_heatmap.set_yticklabels(cg.ax_heatmap.get_yticklabels(), fontsize=4.6)
cg.ax_heatmap.set_xlabel(""); cg.ax_heatmap.set_ylabel("")
cg.fig.suptitle("100 本书两两余弦相似度热图（词频 TF-IDF，层次聚类排序；色条=题材）", fontsize=16, fontweight="bold", x=0.02, ha="left", y=1.01)
cg.fig.savefig(os.path.join(FIG, "07_相似度热图.png"), bbox_inches="tight"); plt.close(cg.fig)

# ---------- 8. 题材 × 高频词热图 ----------
genre_counts = pickle.load(open(os.path.join(STAT, "genre_word_counts.pkl"), "rb"))
gwc = pd.read_csv(os.path.join(STAT, "word_freq_global_content_top500.csv"))
words = [w for w in gwc["word"].head(30).tolist() if len(w)>=2]
mat = pd.DataFrame(index=GENRES, columns=words, dtype=float)
for g in GENRES:
    c = genre_counts.get(g, {}); n = max(1, sum(c.values()))
    for w in words: mat.loc[g, w] = c.get(w,0)/n*10000
z = (mat - mat.mean(axis=0)) / (mat.std(axis=0).replace(0,1))
fig, ax = plt.subplots(figsize=(17, 6.8), dpi=140)
sns.heatmap(z.astype(float), cmap="RdBu_r", center=0, annot=mat.round(1).astype(str), fmt="", annot_kws={"fontsize":7},
            linewidths=.4, linecolor="white", cbar_kws={"label":"列内 Z 分数（红=高于题材均值）"}, ax=ax)
ax.set_title("11 大题材 × 全局 Top 30 内容词：每万字出现次数（颜色为列内标准化）", fontsize=15, fontweight="bold", loc="left", pad=12)
ax.set_xlabel(""); ax.set_ylabel("")
ax.set_xticklabels(ax.get_xticklabels(), fontsize=8.5, rotation=45, ha="right"); ax.set_yticklabels(ax.get_yticklabels(), fontsize=10, rotation=0)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "08_题材词频热图.png")); plt.close(fig)

# ---------- 9. 共现网络 ----------
import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities
ed = pd.read_csv(os.path.join(STAT, "cooccur_edges.csv"))
ed = ed[(ed.pmi > 0.3)].sort_values("cooc", ascending=False).head(150)
G = nx.Graph()
node_cnt = {}
for r in ed.itertuples():
    G.add_edge(r.w1, r.w2, weight=float(r.cooc), pmi=float(r.pmi))
    node_cnt[r.w1] = r.w1_count; node_cnt[r.w2] = r.w2_count
# keep largest component
G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
comms = greedy_modularity_communities(G, weight="weight")
comm_map = {n:i for i,c in enumerate(comms) for n in c}
palette = ["#ef4444","#3b82f6","#10b981","#f59e0b","#8b5cf6","#ec4899","#14b8a6","#f97316","#6366f1","#84cc16"]
pos = nx.spring_layout(G, k=0.58, iterations=160, seed=42, weight="weight")
fig, ax = plt.subplots(figsize=(15, 10.5), dpi=140)
for u,v,d in G.edges(data=True):
    ax.plot([pos[u][0],pos[v][0]],[pos[u][1],pos[v][1]], color="#94a3b8", alpha=0.18+0.25*min(d["weight"]/ed["cooc"].max(),1), lw=0.4+2.4*min(d["weight"]/ed["cooc"].max(),1), zorder=1)
for n in G.nodes():
    ax.scatter(pos[n][0], pos[n][1], s=60+(node_cnt[n]/max(node_cnt.values()))**0.55*900, color=palette[comm_map[n]%len(palette)], alpha=.9, edgecolors="white", linewidths=1.2, zorder=3)
    ax.annotate(n, (pos[n][0], pos[n][1]), ha="center", va="center", fontsize=8+min(6, node_cnt[n]/max(node_cnt.values())*8), color="#111827", zorder=5,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=.55))
ax.axis("off")
ax.set_title("全局高频内容词共现网络（句内共现，Top 150 边；颜色=社区，节点大小=词频）", fontsize=16, fontweight="bold", loc="left", color=INK, pad=12)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "09_共现网络.png")); plt.close(fig)

# ---------- 10. 套路短语 ----------
cs = pd.read_csv(os.path.join(STAT, "cliche_phrases_summary.csv")).sort_values("mean_per_10k", ascending=False).head(24).iloc[::-1]
cat_colors = {"表情动作":"#f97316","心理情绪":"#ef4444","过渡衔接":"#3b82f6","程度方式":"#10b981","网文套话":"#8b5cf6"}
fig, ax = plt.subplots(figsize=(11.5, 8.5), dpi=140)
bars = ax.barh(cs["phrase"], cs["mean_per_10k"], color=[cat_colors[c] for c in cs["category"]], height=.72)
for b,v in zip(bars, cs["mean_per_10k"]): ax.text(b.get_width()+0.04, b.get_y()+b.get_height()/2, f"{v:.2f}", va="center", fontsize=8.5)
ax.set_xlabel("平均每万字出现次数（100 本书均值）")
ax.set_title("男频网文“套路短语” TOP 24：平均每万字出现次数", fontsize=16, fontweight="bold", loc="left", color=INK, pad=12)
ax.legend(handles=[Patch(facecolor=c, label=k) for k,c in cat_colors.items()], frameon=False, fontsize=9, loc="lower right")
ax.set_xlim(0, cs.mean_per_10k.max()*1.18); sns.despine(left=True); ax.grid(axis="y", visible=False); ax.grid(axis="x", alpha=.25)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "10_套路短语TOP24.png")); plt.close(fig)

# ---------- 11. 词性分布 ----------
ps = json.load(open(os.path.join(STAT, "pos_sample.json"), encoding="utf-8"))
from collections import Counter
pc = Counter()
for r in ps: pc.update(r["pos_counts"])
tot = sum(pc.values())
NAME = {"n":"名词","v":"动词","a":"形容词","d":"副词","u":"助词","r":"代词","p":"介词","c":"连词","m":"数词","q":"量词","f":"方位词","ad":"副形词","vn":"名动词","an":"名形词","nr":"人名","ns":"地名","nz":"专名","i":"成语","l":"习用语","x":"标点/非语素","t":"时间词","s":"处所词","b":"区别词","z":"状态词","o":"拟声词","e":"叹词","y":"语气词","k":"后缀","h":"前缀","g":"语素","j":"简称","df":"副词性语素","nrfg":"人名","nrt":"人名","nl":"名词性惯用语","ng":"名语素","vg":"动语素","ag":"形语素","tg":"时间语素","mq":"数量词","qv":"动量词","qt":"时量词","rz":"代词","rg":"代语素","zz":"状态词","uz":"助词","ud":"助词","ul":"助词","ug":"助词","uj":"助词","dg":"副语素","yg":"语气语素"}
items = pc.most_common(22)
labels=[f"{k} {NAME.get(k,'')}" for k,v in items][::-1]; vals=[v/tot*100 for k,v in items][::-1]
fig, ax = plt.subplots(figsize=(11, 7.5), dpi=140)
bars=ax.barh(labels, vals, color=plt.cm.viridis(np.linspace(.85,.25,len(vals))), height=.72)
for b,v in zip(bars, vals): ax.text(b.get_width()+0.12, b.get_y()+b.get_height()/2, f"{v:.2f}%", va="center", fontsize=8.5)
ax.set_xlabel("占全部词次比例（%，每本抽样 15 万字符，共 1500 万字符）")
ax.set_title("词性分布：男频网文里名词、动词、副词、代词各占多少？", fontsize=15, fontweight="bold", loc="left", color=INK, pad=12)
ax.set_xlim(0, max(vals)*1.16); sns.despine(left=True); ax.grid(axis="y", visible=False); ax.grid(axis="x", alpha=.25)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "11_词性分布.png")); plt.close(fig)

# ---------- 12. 词汇多样性 ----------
fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), dpi=140)
ax=axes[0]
for g in GENRES:
    s=m[m.genre==g]; ax.scatter(s.total_tokens, s.unique_words, s=45, color=COLORS[g], alpha=.85, edgecolors="white", linewidths=.6, label=g)
for idx in [77,18,15,93,14,13,68,9,87,99]:
    if not (m.idx==idx).any():
        continue
    r=m[m.idx==idx].iloc[0]; ax.annotate(r.title, (r.total_tokens, r.unique_words), xytext=(4,4), textcoords="offset points", fontsize=7.5, color=INK)
ax.set_xscale("log"); ax.set_xlabel("总词次（对数）"); ax.set_ylabel("不重复词数")
ax.set_title("词汇增长：书越长，词种越多但增速递减", fontsize=13, fontweight="bold", loc="left")
ax.legend(fontsize=6.5, ncol=2, frameon=False)
sx=np.log(m.total_tokens); sy=np.log(m.unique_words); sl,ic,r,p,se=stats.linregress(sx,sy)
xx=np.linspace(sx.min(),sx.max(),50); ax.plot(np.exp(xx), np.exp(ic+sl*xx), ls="--", color=INK, lw=1.3, label=f"幂律拟合 β={sl:.3f}")
ax.legend(fontsize=6.5, ncol=2, frameon=False, loc="upper left")
ax=axes[1]
top = m.sort_values("exclusive_word_ratio", ascending=False).head(15).iloc[::-1]
bars=ax.barh(top.title, top.exclusive_word_ratio*100, color=[COLORS[g] for g in top.genre], height=.7)
for b,v in zip(bars, top.exclusive_word_ratio*100): ax.text(b.get_width()+0.4, b.get_y()+b.get_height()/2, f"{v:.1f}%", va="center", fontsize=8.5)
ax.set_xlabel("本书独有词占本书词种数的比例（%）")
ax.set_title("“独家词”最多的 15 本书（全书系仅此书出现的词）", fontsize=13, fontweight="bold", loc="left")
ax.set_xlim(0, top.exclusive_word_ratio.max()*100*1.18); sns.despine(left=True); ax.grid(axis="y", visible=False); ax.grid(axis="x", alpha=.25)
for ax in axes: sns.despine() if ax is axes[0] else None
fig.suptitle("词汇多样性：规模效应与“独家词”", fontsize=16, fontweight="bold", x=0.02, ha="left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "12_词汇多样性.png"), bbox_inches="tight"); plt.close(fig)

# ---------- 13. Heaps β + TTR ----------
fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=140)
ax=axes[0]; order = m.groupby("genre").heaps_beta.mean().sort_values().index.tolist()
sns.boxplot(data=m, y="genre", x="heaps_beta", order=order, palette=[COLORS[g] for g in order], ax=ax, width=.6, showfliers=False)
sns.stripplot(data=m, y="genre", x="heaps_beta", order=order, color="#111827", size=4, alpha=.55, ax=ax)
ax.set_title("Heaps 定律指数 β：各题材的“新词产出率”", fontsize=13, fontweight="bold", loc="left"); ax.set_xlabel("β（V = K·n^β）"); ax.set_ylabel("")
ax=axes[1]
for g in GENRES:
    s=m[m.genre==g]; ax.scatter(s.total_tokens, s.unique_words/s.total_tokens*100, s=45, color=COLORS[g], alpha=.85, edgecolors="white", linewidths=.6)
ax.set_xscale("log"); ax.set_xlabel("总词次（对数）"); ax.set_ylabel("词种/词次（每百词去重词数）")
ax.set_title("类符-形符比随着篇幅变长而下降", fontsize=13, fontweight="bold", loc="left")
for ax in axes: sns.despine(); ax.grid(alpha=.25)
fig.suptitle("词汇增长规律（Heaps 定律）", fontsize=16, fontweight="bold", x=0.02, ha="left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "13_Heaps定律.png"), bbox_inches="tight"); plt.close(fig)

# ---------- 14. 题材标记热图 ----------
tm = pd.read_csv(os.path.join(STAT, "theme_matrix.csv"))
tm["gorder"] = tm.genre.map({g:i for i,g in enumerate(GENRES)})
tm = tm.sort_values(["gorder","idx"])
theme_cols = [c for c in tm.columns if c not in ("idx","title","genre","gorder")]
z = (tm[theme_cols]-tm[theme_cols].mean())/tm[theme_cols].std()
fig, ax = plt.subplots(figsize=(10.5, 17), dpi=130)
sns.heatmap(z, cmap="YlOrRd", ax=ax, yticklabels=[f"{r.idx:03d} {r.title}" for r in tm.itertuples()], xticklabels=theme_cols,
            linewidths=.15, linecolor="white", cbar_kws={"label":"列内 Z 分数"})
ax.tick_params(axis="y", labelsize=5.8); ax.tick_params(axis="x", labelsize=9, rotation=30)
ax.set_title("100 本书 × 12 类题材标记词：每万字命中率（列内标准化）", fontsize=15, fontweight="bold", loc="left", pad=12)
ax.set_xlabel(""); ax.set_ylabel("")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "14_主题标记热图.png")); plt.close(fig)

# ---------- 15. 人称视角 ----------
fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), dpi=140)
ax=axes[0]; top=m.sort_values("share_wo", ascending=False).head(15).iloc[::-1]
bars=ax.barh(top.title, top.share_wo*100, color=[COLORS[g] for g in top.genre], height=.7)
for b,v in zip(bars, top.share_wo*100): ax.text(b.get_width()+0.03, b.get_y()+b.get_height()/2, f"{v:.2f}%", va="center", fontsize=8.5)
ax.set_xlabel("“我”字占全书汉字比例（%）"); ax.set_title("“我”字占比 TOP 15：第一人称叙事", fontsize=13, fontweight="bold", loc="left")
ax.set_xlim(0, top.share_wo.max()*100*1.2); sns.despine(left=True); ax.grid(axis="y", visible=False); ax.grid(axis="x", alpha=.25)
ax=axes[1]
for g in GENRES:
    s=m[m.genre==g]; ax.scatter(s.share_wo*100, s.share_ta*100, s=46, color=COLORS[g], alpha=.85, edgecolors="white", linewidths=.6)
ax.set_xlabel("“我”占比（%）"); ax.set_ylabel("“他”占比（%）"); ax.set_title("“我” vs “他”：叙事视角与主角密度", fontsize=13, fontweight="bold", loc="left")
sns.despine(); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "15_人称视角.png")); plt.close(fig)

# ---------- 16. 题材 × 标点/对话 ----------
agg = m.groupby("genre").agg(exclaim=("exclaim","sum"), question=("question","sum"), ellipsis=("ellipsis","sum"), cjk=("cjk_chars","sum"), dialogue=("dialogue_ratio","mean"), sent=("avg_sentence_len","mean")).reindex(GENRES)
agg["感叹号"] = agg.exclaim/agg.cjk*10000; agg["问号"] = agg.question/agg.cjk*10000; agg["省略号"] = agg.ellipsis/agg.cjk*10000
fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), dpi=140)
ax=axes[0]; x=np.arange(len(GENRES)); w=.26
for i,(col,c) in enumerate(zip(["感叹号","问号","省略号"],["#ef4444","#3b82f6","#10b981"])):
    bars=ax.bar(x+(i-1)*w, agg[col], w, label=col, color=c, alpha=.9)
ax.set_xticks(x); ax.set_xticklabels(GENRES, rotation=28, ha="right", fontsize=9); ax.set_ylabel("每万字出现次数")
ax.set_title("情感标点密度：感叹号 / 问号 / 省略号", fontsize=13, fontweight="bold", loc="left"); ax.legend(frameon=False, fontsize=9)
ax=axes[1]; bars=ax.bar(x, agg.dialogue*100, color=[COLORS[g] for g in GENRES], width=.68)
for b,v in zip(bars, agg.dialogue*100): ax.text(b.get_x()+b.get_width()/2, v+0.5, f"{v:.1f}%", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(GENRES, rotation=28, ha="right", fontsize=9); ax.set_ylabel("对话字数占比（%，题材均值）")
ax.set_title("对话占比：谁最“话痨”？", fontsize=13, fontweight="bold", loc="left")
for ax in axes: sns.despine(); ax.grid(axis="x", visible=False); ax.grid(axis="y", alpha=.25)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "16_标点与对话.png")); plt.close(fig)

# ---------- 17. 同作者 vs 同题材相似度 ----------
rows=[]; pairs=[]
N = len(meta)  # 书目数（默认 100，可按实际语料变化）
for i in range(N):
    for j in range(i+1, N):
        same_author = meta[i]["author"]==meta[j]["author"]
        same_genre = meta[i]["genre"]==meta[j]["genre"]
        pairs.append({"a":meta[i]["title"],"b":meta[j]["title"],"sim":S[i,j],"same_author":same_author,"same_genre":same_genre})
pdf=pd.DataFrame(pairs)
same_auth=pdf[pdf.same_author]; same_gen=pdf[(~pdf.same_author)&pdf.same_genre]; diff=pdf[(~pdf.same_author)&(~pdf.same_genre)]
fig, ax = plt.subplots(figsize=(10, 4.6), dpi=140)
def _stat(df):
    if len(df) == 0:
        return float("nan"), 0.0
    return float(df.sim.mean()), float(df.sim.std() / np.sqrt(len(df)))
(sa_m, sa_e), (sg_m, sg_e), (df_m, df_e) = _stat(same_auth), _stat(same_gen), _stat(diff)
vals=[sa_m, sg_m, df_m]; errs=[sa_e, sg_e, df_e]
bars=ax.bar(["同作者不同书","同题材不同作者","跨题材"], vals, yerr=errs, color=["#dc2626","#f59e0b","#64748b"], width=.55, capsize=4)
for b,v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+0.012, f"{v:.3f}" if v==v else "n/a", ha="center", fontsize=10)
ax.set_ylabel("词频 TF-IDF 余弦相似度")
_finite = [v for v in vals if v == v and v > 0]
if _finite:
    ax.set_ylim(0, max(_finite)*1.25)
ax.set_title("同作者、同题材、跨题材：谁的用词更像？", fontsize=15, fontweight="bold", loc="left")
sns.despine(); ax.grid(axis="x", visible=False); ax.grid(axis="y", alpha=.25)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "17_作者相似度.png")); plt.close(fig)
print("same author pairs:", len(same_auth), "mean", same_auth.sim.mean())
print(same_auth.sort_values("sim",ascending=False).to_string())
same_auth.to_csv(os.path.join(STAT,"same_author_pairs.csv"),index=False,encoding="utf-8-sig")

# ---------- 19. 高频内容词 TOP20 条形图 ----------
gwc = pd.read_csv(os.path.join(STAT, "word_freq_global_content_top500.csv"))
top=gwc.head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(11, 6.8), dpi=140)
bars=ax.barh(top.word, top.per_10k, color=plt.cm.plasma(np.linspace(.2,.8,len(top))), height=.7)
for b,v in zip(bars, top.per_10k): ax.text(b.get_width()+1, b.get_y()+b.get_height()/2, f"{v:.1f}", va="center", fontsize=8.5)
ax.set_xlabel("每 10 万词出现次数"); ax.set_title("全书系最高频的 20 个实词（已剔除停用词）", fontsize=15, fontweight="bold", loc="left")
ax.set_xlim(0, top.per_10k.max()*1.15); sns.despine(left=True); ax.grid(axis="y", visible=False); ax.grid(axis="x", alpha=.25)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "19_高频内容词TOP20.png")); plt.close(fig)
print("charts 5-19 done")
