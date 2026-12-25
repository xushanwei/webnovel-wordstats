# -*- coding: utf-8 -*-
"""Step 9: 字云、词云、题材词云墙、百书词云天图"""
import os, json, re, pickle, random, math
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
from wordcloud import WordCloud
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("WN_WORK", os.path.join(ROOT, "work")); STAT = os.path.join(WORK, "stats")
FIG = os.path.join(WORK, "figs"); WC_DIR = os.path.join(WORK, "wordclouds"); os.makedirs(WC_DIR, exist_ok=True)
from fonts_util import FONT_B, FONT_R
meta = json.load(open(os.path.join(STAT, "meta.json"), encoding="utf-8"))
GENRES = ["仙侠修真","玄幻奇幻","无限流悬疑","科幻","都市","历史","二次元同人","武侠","轻小说日常","游戏电竞","军事谍战"]
GENRE_COL = {"仙侠修真":"#2E8B57","玄幻奇幻":"#8E44AD","无限流悬疑":"#34495E","科幻":"#2980B9","都市":"#E67E22","历史":"#B8860B","二次元同人":"#E84393","武侠":"#C0392B","轻小说日常":"#16A085","游戏电竞":"#7F8C8D","军事谍战":"#6D4C41"}

def load_sw():
    sw=set()
    for fn in ["cn_stopwords.txt","hit_stopwords.txt","baidu_stopwords.txt"]:
        p=os.path.join(WORK,"dict",fn)
        if os.path.exists(p):
            for line in open(p,encoding="utf-8",errors="ignore"):
                w=line.strip()
                if w: sw.add(w)
    extra=["自己","什么","怎么","这样","那样","知道","觉得","看着","说道","笑道","一个","两个","这个","那个","这些","那些","这里","那里","时候","已经","还是","可是","但是","因为","所以","如果","虽然","然后","于是","只是","不过","出来","起来","下来","上来","过来","过去","进去","回去","一起","一样","一定","一直","一下","一点","一些","有些","所有","很多","许多","非常","十分","特别","真的","果然","竟然","居然","还有","没有","不能","不会","不要","可以","可能","应该","需要","开始","成为","发现","出现","感觉","仿佛","似乎","好像","突然","忽然","立刻","马上","顿时","终于","毕竟","到底","难道","简直","几乎","甚至","而且","并且","或者","另外","同时","此时","这时","那时","现在","今天","明天","昨天","一年","一天","一次","一眼","一声","一句","一边","众人","大家","别人","东西","事情","问题","地方"]
    sw.update(extra); return sw
SW=load_sw()

def color_func(palette):
    def cf(word, font_size, position, orientation, random_state=None, **kwargs):
        # deterministic by character ord sum
        return palette[sum(ord(c) for c in word) % len(palette)]
    return cf

def add_caption(img_path, out_path, title, subtitle, title_color="#f8fafc", sub_color="#cbd5e1", bg="#0b1220", footer=None):
    img = Image.open(img_path).convert("RGB")
    W,H = img.size
    pad_top = int(H*0.13); pad_bot = int(H*0.08)
    canvas = Image.new("RGB",(W, H+pad_top+pad_bot), bg)
    canvas.paste(img,(0,pad_top))
    d = ImageDraw.Draw(canvas)
    f1 = ImageFont.truetype(FONT_B, int(W*0.036)); f2 = ImageFont.truetype(FONT_R, int(W*0.0175)); f3 = ImageFont.truetype(FONT_R, int(W*0.014))
    d.text((int(W*0.035), int(pad_top*0.22)), title, font=f1, fill=title_color)
    d.text((int(W*0.035), int(pad_top*0.62)), subtitle, font=f2, fill=sub_color)
    if footer:
        d.text((int(W*0.035), H+pad_top+int(pad_bot*0.25)), footer, font=f3, fill="#94a3b8")
    canvas.save(out_path, quality=95)
    print("saved", out_path, canvas.size)

# ---------- 1. 全局字云 ----------
cf = pd.read_csv(os.path.join(STAT,"char_freq_global.csv"))
freq = {r.char: r["count"] for _,r in cf.head(560).iterrows()}
vmax = max(freq.values())
freq_s = {w: (f/vmax)**0.72 for w,f in freq.items()}   # 压缩长尾，保证中频字可见
pal = ["#7dd3fc","#38bdf8","#60a5fa","#a5b4fc","#c4b5fd","#f0abfc","#fda4af","#fcd34d","#fde68a","#fca5a5","#86efac","#ffffff","#e2e8f0"]
wc = WordCloud(font_path=FONT_B, width=1800, height=1500, background_color="#0b1220", max_words=560, prefer_horizontal=0.92,
               margin=3, random_state=7, max_font_size=300, min_font_size=10, relative_scaling=0.55, color_func=color_func(pal), collocations=False).generate_from_frequencies(freq_s)
p=os.path.join(WC_DIR,"raw_char_cloud.png"); wc.to_file(p)
add_caption(p, os.path.join(FIG,"20_全局字云.png"), "书海字云 · 100 本男频网文的 3.19 亿汉字",
            "字号 ∝ 字频（Top 560 字）｜“的”出现 1,214 万次居首；前 131 字覆盖 50% 文本，前 1,084 字覆盖 90%",
            footer="数据：100 本完结男频网文 · 汉字 319,322,917 个 · 不同汉字 8,084 个")

# ---------- 2. 全局词云 ----------
gwc = pd.read_csv(os.path.join(STAT,"word_freq_global_content_top500.csv"))
gw = gwc[gwc.word.str.len()>=2].head(330)
vmax = gw.per_10k.max()
wfreq = {r.word: (r.per_10k/vmax)**0.72 for _,r in gw.iterrows()}
pal2 = ["#0f172a","#1f2937","#7c2d12","#991b1b","#b91c1c","#9a3412","#0f766e","#115e59","#1d4ed8","#1e3a8a","#4338ca","#6d28d9","#9d174d","#be185d","#065f46"]
wc = WordCloud(font_path=FONT_B, width=1900, height=1300, background_color="#fbf7ef", max_words=330, prefer_horizontal=0.90,
               margin=3, random_state=11, max_font_size=260, min_font_size=10, relative_scaling=0.55, color_func=color_func(pal2), collocations=False).generate_from_frequencies(wfreq)
p=os.path.join(WC_DIR,"raw_word_cloud.png"); wc.to_file(p)
add_caption(p, os.path.join(FIG,"21_全局词云.png"), "书海词云 · 100 本男频网文高频实词",
            "已剔除停用词与单字词｜jieba 全量分词（HMM 新词发现）｜字号 ∝ 词频（Top 330 实词）",
            title_color="#111827", sub_color="#44403c", bg="#fbf7ef", footer="数据：100 本完结男频网文 · 词次约 1.8 亿 · 不同词种约 130 万")

# ---------- 3. 题材词云墙 ----------
genre_counts = pickle.load(open(os.path.join(STAT,"genre_word_counts.pkl"),"rb"))
cells=[]
for g in GENRES:
    c=genre_counts.get(g)
    if not c:
        continue  # 当前语料没有该题材的书
    n=sum(c.values())
    items=[(w,v) for w,v in c.items() if w not in SW and len(w)>=2]
    items.sort(key=lambda x:-x[1]); items=items[:150]
    vmax=items[0][1]
    freq={w:(v/vmax)**0.72 for w,v in items}
    wc=WordCloud(font_path=FONT_B, width=880, height=560, background_color="#ffffff", max_words=150, prefer_horizontal=0.90,
                 margin=2, random_state=23, max_font_size=130, min_font_size=8, relative_scaling=0.55, color_func=color_func(pal2 if g not in ("仙侠修真","玄幻奇幻") else pal), collocations=False).generate_from_frequencies(freq)
    cp=os.path.join(WC_DIR,f"genre_{g}.png"); wc.to_file(cp); cells.append((g,cp,len([m for m in meta if m["genre"]==g]),n))
# compose grid 4x3 (last cell legend)
CW,CH=900,650; cols,rows=4,3; top=140; gap=14
canvas=Image.new("RGB",(cols*CW+gap*(cols+1), top+rows*CH+gap*(rows+1)+40),"#f4efe4")
d=ImageDraw.Draw(canvas)
fT=ImageFont.truetype(FONT_B,58); fS=ImageFont.truetype(FONT_R,26); fG=ImageFont.truetype(FONT_B,30); fI=ImageFont.truetype(FONT_R,20)
d.text((30,24),"题材词云墙 · 11 大题材的高频实词",font=fT,fill="#1c1917")
d.text((32,96),"每格：该题材全部作品的词频聚合；字号 ∝ 词频（Top 150 实词，已剔除停用词与单字）",font=fS,fill="#57534e")
for i,(g,cp,nb,n) in enumerate(cells):
    r,c=divmod(i,cols); x=gap+c*(CW+gap); y=top+gap+r*(CH+gap)
    d.rectangle([x,y,x+CW,y+CH],fill="#ffffff",outline=GENRE_COL[g],width=5)
    img=Image.open(cp).resize((880,560)); canvas.paste(img,(x+10,y+66))
    d.text((x+18,y+14),f"{g}  ·  {nb} 本  ·  {n/1e6:.1f}M 词次",font=fG,fill=GENRE_COL[g])
# legend cell
r,c=divmod(len(cells),cols); x=gap+c*(CW+gap); y=top+gap+r*(CH+gap)
d.rectangle([x,y,x+CW,y+CH],fill="#faf7f0",outline="#d6d3d1",width=2)
d.text((x+26,y+22),"如何读这张图",font=ImageFont.truetype(FONT_B,30),fill="#1c1917")
lines=["• 每个题材使用自己的配色，颜色不代表高低","• 仙侠/玄幻题材高频词集中在修炼、境界、宗门","• 科幻/无限流题材集中出现飞船、文明、副本","• 都市/历史题材则被公司、皇帝、朝廷等词占据","• 完整 Top 20 词表与独有词见数据表","• 共 100 本 / 11 大类 / 319,322,917 汉字"]
for i,line in enumerate(lines): d.text((x+26,y+80+i*52),line,font=fI,fill="#44403c")
canvas.save(os.path.join(FIG,"22_题材词云墙.png"),quality=95)
print("saved genre wall", canvas.size)

# ---------- 4. 百书词云天图 ----------
pw = pd.read_csv(os.path.join(STAT,"per_book_top_words.csv"))
title_of={m["idx"]:m["title"] for m in meta}; genre_of={m["idx"]:m["genre"] for m in meta}
CELL_W,CELL_H=460,330; COLS,ROWS=10,10; TOP=150; GAP=10
canvas=Image.new("RGB",(COLS*CELL_W+GAP*(COLS+1), TOP+ROWS*CELL_H+GAP*(ROWS+1)),"#f4efe4")
d=ImageDraw.Draw(canvas)
d.text((28,24),"百书词云天图 · 100 本男频网文，一书一云",font=ImageFont.truetype(FONT_B,56),fill="#1c1917")
d.text((30,96),"每格取该书 Top 15 实词（剔除停用词与单字），字号 ∝ 词频；按编号 001–100 排列；边框色=题材",font=ImageFont.truetype(FONT_R,25),fill="#57534e")
# legend genres at top right
lx=canvas.width-980; ly=92
for i,g in enumerate(GENRES):
    xx=lx+(i%4)*240; yy=ly-14+(i//4)*24
    d.rectangle([xx,yy,xx+16,yy+16],fill=GENRE_COL[g]); d.text((xx+21,yy-5),g,font=ImageFont.truetype(FONT_R,17),fill="#44403c")
fc=ImageFont.truetype(FONT_B,21); fg=ImageFont.truetype(FONT_R,15)
for k,row in pw.iterrows():
    idx=int(row["idx"]); title=row["title"]; g=row["genre"]
    items=[]
    for j in range(1,16):
        v=row.get(f"w{j}")
        if not isinstance(v,str): continue
        mm=re.match(r"(.+)\((\d+)\)$",v)
        if mm: items.append((mm.group(1),int(mm.group(2))))
    if not items: continue
    vmax=items[0][1]; freq={w:(v/vmax)**0.7 for w,v in items}
    wc=WordCloud(font_path=FONT_B,width=CELL_W-20,height=CELL_H-58,background_color="#ffffff",max_words=15,prefer_horizontal=0.95,
                 margin=1,random_state=idx,max_font_size=74,min_font_size=8,relative_scaling=0.55,color_func=color_func(pal2),collocations=False).generate_from_frequencies(freq)
    r,c=divmod(idx-1,COLS); x=GAP+c*(CELL_W+GAP); y=TOP+GAP+r*(CELL_H+GAP)
    d.rectangle([x,y,x+CELL_W,y+CELL_H],fill="#ffffff",outline=GENRE_COL[g],width=3)
    canvas.paste(wc.to_image(),(x+10,y+50))
    label=f"{idx:03d} {title}"
    if len(label)>16: label=label[:15]+"…"
    d.text((x+10,y+12),label,font=fc,fill="#1c1917"); d.text((x+10,y+35),g,font=fg,fill=GENRE_COL[g])
outp=os.path.join(FIG,"23_百书词云天图.jpg"); canvas.save(outp,quality=90,optimize=True)
print("saved 100-book atlas", canvas.size)
