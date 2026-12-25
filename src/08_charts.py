# -*- coding: utf-8 -*-
"""Step 8: 汇总主表 + 全部统计图表"""
import os, json, pickle, math
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Patch
import seaborn as sns
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("WN_WORK", os.path.join(ROOT, "work"))
STAT = os.path.join(WORK, "stats")
FIG = os.path.join(WORK, "figs"); os.makedirs(FIG, exist_ok=True)
FONT_R = os.path.join(ROOT, "assets", "fonts", "NotoSansSC-Regular.otf")
FONT_B = os.path.join(ROOT, "assets", "fonts", "NotoSansSC-Bold.otf")
fm.fontManager.addfont(FONT_R); fm.fontManager.addfont(FONT_B)
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid")
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False

GENRES = ["仙侠修真","玄幻奇幻","无限流悬疑","科幻","都市","历史","二次元同人","武侠","轻小说日常","游戏电竞","军事谍战"]
COLORS = {"仙侠修真":"#2E8B57","玄幻奇幻":"#8E44AD","无限流悬疑":"#34495E","科幻":"#2980B9","都市":"#E67E22","历史":"#B8860B","二次元同人":"#E84393","武侠":"#C0392B","轻小说日常":"#16A085","游戏电竞":"#7F8C8D","军事谍战":"#6D4C41"}
INK = "#1f2937"; ACCENT = "#d9480f"

# ---------- master table ----------
meta = pd.DataFrame(json.load(open(os.path.join(STAT, "meta.json"), encoding="utf-8")))
cm = pd.read_csv(os.path.join(STAT, "per_book_char_metrics.csv"))
wm = pd.read_csv(os.path.join(STAT, "per_book_word_metrics.csv"))
hp = pd.read_csv(os.path.join(STAT, "per_book_heaps.csv"))
ch = pd.read_csv(os.path.join(STAT, "chapter_lengths.csv"))
master = meta.drop(columns=["cjk_chars","unique_cjk"]).merge(cm, on=["idx","title","author"], how="left")
master = master.merge(wm.drop(columns=["title","author","genre"], errors="ignore"), on="idx", how="left", suffixes=("","_w"))
master = master.merge(hp[["idx","heaps_beta","heaps_K","heaps_r2"]], on="idx", how="left")
master = master.merge(ch[["idx","chapter_cv","median_chapter_chars","chapter_mean_chars","max_chapter_chars","chapter_n_valid"]], on="idx", how="left")
master.to_csv(os.path.join(STAT, "master_table.csv"), index=False, encoding="utf-8-sig")
print("master", master.shape)

# ---------- 1. 字数排行 Top20 ----------
top = master.sort_values("cjk_chars", ascending=False).head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(12, 7), dpi=140)
bars = ax.barh(top["title"], top["cjk_chars"]/1e4, color=[COLORS[g] for g in top["genre"]], edgecolor="white", height=0.72)
for b, v in zip(bars, top["cjk_chars"]):
    ax.text(b.get_width()+12, b.get_y()+b.get_height()/2, f"{v/1e4:.0f} 万", va="center", fontsize=9, color=INK)
ax.set_xlabel("汉字数（万字，不含标点）", fontsize=11)
ax.set_title("100 本男频网文 · 汉字总量 TOP 20", fontsize=16, fontweight="bold", loc="left", color=INK, pad=14)
handles = [Patch(facecolor=COLORS[g], label=g) for g in GENRES if g in set(top["genre"])]
ax.legend(handles=handles, ncol=4, fontsize=9, frameon=False, loc="lower right")
ax.set_xlim(0, top["cjk_chars"].max()/1e4*1.13)
sns.despine(left=True, bottom=True); ax.grid(axis="x", alpha=.25); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "01_字数排行_TOP20.png")); plt.close(fig)

# ---------- 2. 题材分布 ----------
gagg = master.groupby("genre").agg(books=("idx","count"), chars=("cjk_chars","sum")).reindex(GENRES).dropna().sort_values("chars")
fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), dpi=140, gridspec_kw={"wspace":0.35})
col = [COLORS[g] for g in gagg.index]
bars = axes[0].barh(gagg.index, gagg["books"], color=col, height=0.68)
for b, v in zip(bars, gagg["books"]): axes[0].text(v+0.15, b.get_y()+b.get_height()/2, f"{int(v)} 本", va="center", fontsize=9)
axes[0].set_title("各题材书数（共 100 本）", fontsize=13, fontweight="bold", loc="left"); axes[0].set_xlim(0, gagg.books.max()*1.22)
bars = axes[1].barh(gagg.index, gagg["chars"]/1e8, color=col, height=0.68)
for b, v in zip(bars, gagg["chars"]): axes[1].text(b.get_width()+0.02, b.get_y()+b.get_height()/2, f"{v/1e8:.2f} 亿字", va="center", fontsize=9)
axes[1].set_title("各题材汉字总量（亿字）", fontsize=13, fontweight="bold", loc="left"); axes[1].set_xlim(0, gagg.chars.max()/1e8*1.28)
for ax in axes: sns.despine(left=True, bottom=True); ax.grid(axis="y", visible=False); ax.grid(axis="x", alpha=.25)
fig.suptitle("题材分布：书数 vs 总字数", fontsize=16, fontweight="bold", x=0.02, ha="left", y=1.02)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "02_题材分布.png"), bbox_inches="tight"); plt.close(fig)

# ---------- 3. 字频 Zipf + 覆盖率 ----------
cf = pd.read_csv(os.path.join(STAT, "char_freq_global.csv"))
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), dpi=140)
ax = axes[0]
ax.loglog(cf["rank"], cf["count"], color="#2563eb", lw=1.2, alpha=.9)
for a, b, c in [(1,100,"#ef4444"), (100,3000,"#f59e0b"), (500,5000,"#10b981")]:
    sl, ic, r, p, se = stats.linregress(np.log(cf["rank"][a-1:b]), np.log(cf["count"][a-1:b]))
    ax.loglog(cf["rank"][a-1:b], np.exp(ic)*cf["rank"][a-1:b].values**sl, color=c, ls="--", lw=1.4,
              label=f"排名 {a}–{b}：斜率 {sl:.2f}（R²={r*r:.3f}）")
ax.set_xlabel("字频排名（对数）"); ax.set_ylabel("出现次数（对数）")
ax.set_title("汉字频率 Zipf 曲线：三段式长尾", fontsize=13, fontweight="bold", loc="left")
ax.legend(fontsize=8.5, frameon=False)
ax = axes[1]
ax.plot(cf["rank"], cf["cum_share"]*100, color="#7c3aed", lw=2)
ax.fill_between(cf["rank"], cf["cum_share"]*100, color="#7c3aed", alpha=.10)
for n, txt in [(131,"131 字 → 50%"),(1084,"1084 字 → 90%"),(1594,"1594 字 → 95%"),(4129,"4129 字 → 99%")]:
    ax.scatter([n],[cf.cum_share[n-1]*100], s=22, color="#7c3aed", zorder=5)
    ax.annotate(txt, (n, cf.cum_share[n-1]*100), xytext=(n*0.98+20, cf.cum_share[n-1]*100-9 if n>500 else cf.cum_share[n-1]*100+7),
                fontsize=8.5, color=INK)
ax.set_xscale("log"); ax.set_xlabel("累计字数排名（对数）"); ax.set_ylabel("累计覆盖率（%）"); ax.set_ylim(0, 102)
ax.set_title("汉字覆盖率：多少字能读懂 3.19 亿字？", fontsize=13, fontweight="bold", loc="left")
for ax in axes: sns.despine(); ax.grid(alpha=.25)
fig.suptitle("字频分布规律（319,322,917 个汉字 · 8,084 个不同汉字）", fontsize=16, fontweight="bold", x=0.02, ha="left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "03_字频Zipf与覆盖率.png"), bbox_inches="tight"); plt.close(fig)

# ---------- 4. 词频 Zipf + 词长 ----------
gw = pd.read_csv(os.path.join(STAT, "word_freq_global_top2000.csv"))
ws = json.load(open(os.path.join(STAT, "word_summary.json"), encoding="utf-8"))
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), dpi=140)
ax = axes[0]
ranks = np.arange(1, len(gw)+1)
ax.loglog(ranks, gw["count"], color="#dc2626", lw=1.2)
sl, ic, r, p, se = stats.linregress(np.log(ranks[:1000]), np.log(gw["count"][:1000]))
ax.loglog(ranks[:1000], np.exp(ic)*ranks[:1000]**sl, ls="--", lw=1.4, color="#111827", label=f"前 1000 词拟合：斜率 {sl:.2f}（R²={r*r:.3f}）")
ax.set_xlabel("词频排名（对数）"); ax.set_ylabel("出现次数（对数）")
ax.set_title("词频 Zipf 曲线（jieba 分词，Top 2000）", fontsize=13, fontweight="bold", loc="left")
ax.legend(fontsize=8.5, frameon=False)
ax = axes[1]
ld = ws["word_len_dist"]; keys = sorted(ld, key=lambda x:int(x)); vals = [ld[k] for k in keys]
labels = [f"{k} 字" if k!="5" else "5 字及以上" for k in keys]
bars = ax.bar(labels, vals, color=["#fdba74","#fb923c","#f97316","#ea580c","#c2410c"], width=.62)
for b,v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+1, f"{v:.1f}%", ha="center", fontsize=9)
ax.set_ylabel("词次占比（%）"); ax.set_ylim(0, max(vals)*1.18)
ax.set_title(f"分词后词长分布（总词次 {ws['global_word_tokens']/1e8:.2f} 亿）", fontsize=13, fontweight="bold", loc="left")
for ax in axes: sns.despine(); ax.grid(alpha=.25)
fig.suptitle("词频分布规律", fontsize=16, fontweight="bold", x=0.02, ha="left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "04_词频Zipf与词长.png"), bbox_inches="tight"); plt.close(fig)
print("charts 1-4 done")
