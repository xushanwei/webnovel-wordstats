# -*- coding: utf-8 -*-
"""Step 12: 扩展维度图表（25–36），风格与 08/09 保持一致"""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from wordcloud import WordCloud

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("WN_WORK", os.path.join(ROOT, "work"))
STAT = os.path.join(WORK, "stats")
FIG = os.environ.get("WN_FIGS", os.path.join(ROOT, "figures"))
WFIG = os.path.join(WORK, "figs"); os.makedirs(WFIG, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# 字体：复用 fonts_util（自动下载 Noto SC → 退回系统 CJK 字体）；必须在 sns.set_theme 之后设置 font.family
sns.set_theme(style="whitegrid")
try:
    import fonts_util
    FONT_R, FONT_B = fonts_util.FONT_R, fonts_util.FONT_B
    FONT_FAMILY = fonts_util.register_all()
except Exception as _e:  # 无网络且系统也没有中文字体：退回 DejaVu，图能出但中文会变方框
    print("fonts_util 不可用（%s），退回系统字体" % _e, flush=True)
    FONT_R = os.path.join(ROOT, "assets", "fonts", "NotoSansSC-Regular.otf")
    FONT_B = os.path.join(ROOT, "assets", "fonts", "NotoSansSC-Bold.otf")
    FONT_FAMILY = "DejaVu Sans"
    for cand in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]:
        if os.path.exists(cand):
            fm.fontManager.addfont(cand)
            FONT_FAMILY = fm.FontProperties(fname=cand).get_name()
            break
FONT_WC = FONT_R if os.path.exists(FONT_R) else "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
plt.rcParams["font.family"] = FONT_FAMILY
plt.rcParams["font.sans-serif"] = [FONT_FAMILY]
plt.rcParams["axes.unicode_minus"] = False
INK = "#1f2937"; ACCENT = "#d9480f"; NAVY = "#1f3864"; TEAL = "#0f766e"
PUB_COLORS = ["#2E8B57", "#8E44AD", "#34495E", "#2980B9", "#E67E22", "#B8860B",
              "#E84393", "#C0392B", "#16A085", "#7F8C8D", "#6D4C41"]


def load(name):
    return pd.read_csv(os.path.join(STAT, name), encoding="utf-8-sig")


def load_stopwords():
    """与 04_word_analysis.py 同源的停用词口径（若已下载三表则复用）"""
    sw = set()
    for fn in ["cn_stopwords.txt", "hit_stopwords.txt", "baidu_stopwords.txt"]:
        p = os.path.join(WORK, "dict", fn)
        if os.path.exists(p):
            sw.update(x.strip() for x in open(p, encoding="utf-8", errors="ignore") if x.strip())
    sw.update("自己 什么 怎么 这样 那样 知道 觉得 看着 说道 笑道 一个 两个 这个 那个 这些 那些 这里 那里 时候 已经 还是 可是 但是 因为 所以 如果 虽然 然后 于是 只是 不过 出来 起来 下来 上来 过来 过去 进去 回去 一起 一样 一定 一直 一下 一点 一些 有些 所有 很多 许多 非常 十分 特别 真的 果然 竟然 居然 还有 没有 不能 不会 不要 可以 可能 应该 需要 开始 成为 发现 出现 感觉 仿佛 似乎 好像 突然 忽然 立刻 马上 顿时 终于 毕竟 到底 难道 简直 几乎 甚至 而且 并且 或者 另外 同时 此时 这时 那时 现在 今天 明天 昨天 众人 大家 别人 东西 事情 问题 地方 一道 一声 一次".split())
    return sw


def save(fig, name):
    fig.tight_layout()
    for d in (FIG, WFIG):
        fig.savefig(os.path.join(d, name), dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("  ->", name, flush=True)


def barh(ax, labels, vals, color=NAVY, fmt="{:,}", label_size=9):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=color, height=0.72)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=label_size)
    m = max(vals) if len(vals) else 1
    for yi, v in zip(y, vals):
        ax.text(v + m * 0.015, yi, fmt.format(v), va="center", fontsize=8, color=INK)
    ax.set_xlim(0, m * 1.16)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", alpha=0.25)
    sns.despine(left=True, bottom=True, ax=ax)


def main():
    ext = json.load(open(os.path.join(STAT, "extended_summary.json"), encoding="utf-8"))
    print("charts for", ext["books"], "books", flush=True)

    # 25 全量二字接续
    bg = load("bigram_global_top5000.csv").head(40)
    fig, ax = plt.subplots(figsize=(9, 11))
    barh(ax, bg["bigram"], bg["count"], color="#7c3aed")
    ax.set_title("全量汉字二字接续（2-gram）TOP 40", fontsize=15, fontweight="bold", loc="left", color=INK, pad=12)
    save(fig, "25_全量二字接续TOP40.png")

    # 26 句首 / 句末字
    sb = load("sent_boundary_chars.csv")
    a = sb[sb["type"] == "句首"].head(25); b = sb[sb["type"] == "句末"].head(25)
    fig, axes = plt.subplots(1, 2, figsize=(13, 8))
    barh(axes[0], a["char"], a["count"], color=ACCENT, fmt="{:,.0f}")
    axes[0].set_title("句首高频字 TOP 25（叙事起笔）", fontsize=13, fontweight="bold", loc="left")
    barh(axes[1], b["char"], b["count"], color=TEAL, fmt="{:,.0f}")
    axes[1].set_title("句末高频字 TOP 25（语气收束）", fontsize=13, fontweight="bold", loc="left")
    fig.suptitle("句首字 vs 句末字：叙事如何起笔与收束", fontsize=15, fontweight="bold", x=0.01, ha="left", y=1.01)
    save(fig, "26_句首句末字对比.png")

    # 27 对话 vs 叙述词云对比
    dw = load("dialogue_vs_narration.csv")
    sw = load_stopwords()
    d_top = [(w, c) for w, c in zip(dw[dw["type"] == "对话"]["word"], dw[dw["type"] == "对话"]["count"])
             if len(str(w)) >= 2 and str(w) not in sw][:140]
    n_top = [(w, c) for w, c in zip(dw[dw["type"] == "叙述"]["word"], dw[dw["type"] == "叙述"]["count"])
             if len(str(w)) >= 2 and str(w) not in sw][:140]
    f_d = dict(d_top) or {'无对话词': 1}; f_n = dict(n_top) or {'无叙述词': 1}
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    for ax, freq, name, cm in [(axes[0], f_d, "对话语体高频实词", "OrRd"), (axes[1], f_n, "叙述语体高频实词", "Blues")]:
        wc = WordCloud(font_path=FONT_WC if os.path.exists(FONT_WC) else None, width=800, height=620,
                       background_color="white", colormap=cm, max_words=110, min_font_size=9,
                       max_font_size=60, random_state=7, collocations=False).generate_from_frequencies(freq)
        ax.imshow(wc, interpolation="bilinear"); ax.axis("off")
        ax.set_title(name, fontsize=13, fontweight="bold", loc="left", color=INK)
    fig.suptitle("对话语体 vs 叙述语体：两套词汇系统", fontsize=15, fontweight="bold", x=0.01, ha="left", y=1.01)
    save(fig, "27_对话与叙述词云对比.png")

    # 28 对话引导词
    cues = load("dialogue_cues.csv").head(25)
    fig, ax = plt.subplots(figsize=(9, 9))
    barh(ax, cues["cue"], cues["count"], color="#E67E22")
    ax.set_title("对话引导词 TOP 25（引号前后窗口）", fontsize=15, fontweight="bold", loc="left", color=INK, pad=12)
    save(fig, "28_对话引导词TOP25.png")

    # 29 情绪：每本正负密度散点 + 全局情绪词
    sp = load("sentiment_per_book.csv")
    ss = json.load(open(os.path.join(STAT, "sentiment_summary.json"), encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1, 1.15]})
    axes[0].scatter(sp["pos_per_10k"], sp["neg_per_10k"], c=sp["pos_neg_ratio"], cmap="coolwarm",
                    s=55, alpha=0.85, edgecolor="white", linewidth=0.6)
    for _, r in sp.nlargest(3, "pos_per_10k").iterrows():
        axes[0].annotate(r["title"][:10], (r["pos_per_10k"], r["neg_per_10k"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    axes[0].set_xlabel("正面词密度（每万字）"); axes[0].set_ylabel("负面词密度（每万字）")
    axes[0].set_title("100 本情绪词密度分布", fontsize=13, fontweight="bold", loc="left")
    axes[0].grid(alpha=0.25)
    pt = ss["pos_top"][:12][::-1]; nt = ss["neg_top"][:12][::-1]
    y = np.arange(24)
    axes[1].barh(y[:12], [x["count"] for x in pt], color="#16A085", height=0.7)
    axes[1].barh(y[12:], [x["count"] for x in nt], color="#C0392B", height=0.7)
    axes[1].set_yticks(y); axes[1].set_yticklabels([x["word"] for x in pt] + [x["word"] for x in nt], fontsize=9)
    axes[1].set_xscale("log"); axes[1].set_xlabel("出现次数（对数轴）")
    axes[1].set_title("正 / 负情绪词 Top 12", fontsize=13, fontweight="bold", loc="left")
    axes[1].grid(axis="x", alpha=0.25)
    fig.suptitle("情绪词典法全书统计：正面 %s 次 vs 负面 %s 次" % (f"{ss['pos_total']:,}", f"{ss['neg_total']:,}"),
                 fontsize=14, fontweight="bold", x=0.01, ha="left", y=1.01)
    save(fig, "29_情绪词密度分布.png")

    # 30 章节情感曲线（4 本代表作）
    cs = load("chapter_sentiment.csv")
    climax_rank = cs.groupby("title")["climax_per_10k"].mean().sort_values(ascending=False)
    picks = sp.sort_values("pos_neg_ratio", ascending=False).head(1)["title"].tolist() + \
            sp.sort_values("pos_neg_ratio").head(1)["title"].tolist() + \
            climax_rank.head(4).index.tolist()
    picks = list(dict.fromkeys(picks))[:4]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    for ax, t in zip(axes.flat, picks):
        d = cs[cs["title"] == t].sort_values("chapter_no")
        x = np.linspace(0, 100, len(d))
        win = 15
        pos_s = pd.Series(d["pos_per_10k"].values).rolling(win, center=True, min_periods=1).mean()
        neg_s = pd.Series(d["neg_per_10k"].values).rolling(win, center=True, min_periods=1).mean()
        cli_s = pd.Series(d["climax_per_10k"].values).rolling(win, center=True, min_periods=1).mean()
        ax.plot(x, pos_s, color="#16A085", lw=1.6, label="正面词")
        ax.plot(x, neg_s, color="#C0392B", lw=1.6, label="负面词")
        ax.plot(x, cli_s, color="#E67E22", lw=1.2, ls="--", label="爽点词")
        ax.set_title(f"《{t}》({len(d)} 章)", fontsize=11, fontweight="bold", loc="left")
        ax.grid(alpha=0.25); ax.set_ylabel("每万字频次")
        if ax is axes[1, 0] or ax is axes[1, 1]: ax.set_xlabel("章节进度（%）")
    axes[0, 0].legend(fontsize=8, frameon=False, ncol=3)
    fig.suptitle("章节级情感与爽点节奏曲线（15 章滑动平均）", fontsize=15, fontweight="bold", x=0.01, ha="left", y=1.01)
    save(fig, "30_章节情感曲线样例.png")

    # 31 语义词簇
    cl = load("semantic_clusters.csv").sort_values("total_count")
    fig, ax = plt.subplots(figsize=(10, 6.2))
    barh(ax, cl["cluster"], cl["total_count"] / 1e4, color=PUB_COLORS[:len(cl)], fmt="{:.1f}万")
    ax.set_xlabel("簇内关键词合计出现次数（万次）")
    ax.set_title("11 大语义词簇频次对比", fontsize=15, fontweight="bold", loc="left", color=INK, pad=12)
    save(fig, "31_语义词簇频次.png")

    # 32 偏旁 + Unicode 区块
    rad = load("radical_summary.csv").head(20)
    fb = load("char_freq_bins.csv")
    order = ['>10万次', '1万-10万次', '1001-1万次', '101-1000次', '21-100次', '6-20次', '2-5次', '1次']
    fb = fb.set_index("freq_bin").reindex(order).dropna().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))
    barh(axes[0], rad["radical"], rad["count"] / 1e6, color="#2980B9", fmt="{:.1f}M")
    axes[0].set_title("康熙部首 Top 20（百万次）", fontsize=12, fontweight="bold", loc="left")
    barh(axes[1], fb["freq_bin"], fb["share_of_types"] * 100, color="#E67E22", fmt="{:.1f}%")
    axes[1].set_title("汉字频次分层（占 8,084 字种）", fontsize=12, fontweight="bold", loc="left")
    fig.suptitle("汉字构形与长尾：康熙部首分布 + 字种频次分层（全部位于 CJK 基本区）",
                 fontsize=14, fontweight="bold", x=0.01, ha="left", y=1.01)
    save(fig, "32_部首与频次分层.png")

    # 33 字频跨书分布 DF
    cdf = load("char_df_top5000.csv")
    top = cdf.head(1200)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.scatter(np.log10(top["count"]), top["df"], c=top["spread_pct"], cmap="coolwarm", s=28, alpha=0.85)
    ax.set_xlabel("全语料字频（log10）"); ax.set_ylabel("出现在多少本书中（DF，共 100 本）")
    ax.grid(alpha=0.25)
    for _, r in cdf.head(10).iterrows():
        ax.annotate(r["char"], (np.log10(r["count"]), r["df"]), xytext=(4, 4), textcoords="offset points", fontsize=10, color=NAVY)
    cb = plt.colorbar(ax.collections[0], ax=ax); cb.set_label("跨书占比标准差（越暖越依赖特定作品）")
    ax.set_title("高频汉字跨书分布：通用核心字 vs 作品专属字", fontsize=15, fontweight="bold", loc="left", color=INK, pad=12)
    save(fig, "33_字频跨书分布_DF.png")

    # 34 数量表达 + 叠词
    nq = load("num_quant_top500.csv").head(25)
    rd = load("reduplication_top300.csv").head(25)
    fig, axes = plt.subplots(1, 2, figsize=(13, 8))
    barh(axes[0], nq["expression"], nq["count"], color="#B8860B")
    axes[0].set_title("数量 / 时间表达 TOP 25", fontsize=12, fontweight="bold", loc="left")
    barh(axes[1], rd["word"], rd["count"], color="#E84393")
    axes[1].set_title("叠词（AA / AABB）TOP 25", fontsize=12, fontweight="bold", loc="left")
    fig.suptitle("量化表达与叠词：网文节奏的微观标记", fontsize=15, fontweight="bold", x=0.01, ha="left", y=1.01)
    save(fig, "34_数量表达与叠词.png")

    # 35 段落长度 + 章节标题词
    pb = load("paragraph_length_dist.csv")
    tw = load("chapter_title_words.csv").head(25)
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))
    axes[0].bar(pb["bin"], pb["share"] * 100, color=PUB_COLORS[:len(pb)])
    axes[0].set_ylabel("段落占比 (%)"); axes[0].set_title("段落长度分布", fontsize=12, fontweight="bold", loc="left")
    axes[0].tick_params(axis="x", rotation=20)
    for i, v in enumerate(pb["share"] * 100): axes[0].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=8)
    barh(axes[1], tw["word"], tw["count"], color="#34495E")
    axes[1].set_title("章节标题高频词 TOP 25", fontsize=12, fontweight="bold", loc="left")
    fig.suptitle("排版与分章：段落长度与章节标题用词", fontsize=15, fontweight="bold", x=0.01, ha="left", y=1.01)
    save(fig, "35_段落长度与标题用词.png")

    # 36 高频成语
    idm = load("idioms_top200.csv").head(30)
    fig, ax = plt.subplots(figsize=(9, 10))
    barh(ax, idm["idiom"], idm["count"], color="#2E8B57")
    ax.set_title("高频四字成语 TOP 30", fontsize=15, fontweight="bold", loc="left", color=INK, pad=12)
    save(fig, "36_高频成语TOP30.png")
    print("EXTENDED CHARTS DONE", flush=True)


if __name__ == "__main__":
    main()
