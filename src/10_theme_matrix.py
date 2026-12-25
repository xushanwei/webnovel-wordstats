# -*- coding: utf-8 -*-
"""Step 10: 题材标记词矩阵（每本书各题材词频，每万字）"""
import os, json, pickle
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("WN_WORK", os.path.join(ROOT, "work"))
WORK = os.environ.get("WN_WORK", os.path.join(ROOT, "work")); STAT=os.path.join(WORK,"stats")
meta=json.load(open(os.path.join(STAT,"meta.json"),encoding="utf-8"))
THEMES={
"系统流":["系统","面板","签到","奖励","宿主","兑换","任务"],
"穿越重生":["穿越","重生","前世","异世界","原主","现代"],
"修真仙侠":["修仙","修真","修炼","灵力","灵气","真元","法宝","飞剑","丹药","宗门","境界","渡劫","元婴","元神","金丹","修士","仙人"],
"西方奇幻":["魔法","魔力","法师","骑士","帝国","王国","巨龙","精灵","矮人","神明","神祇","教廷","领主","城堡"],
"科幻":["科技","飞船","宇宙","星球","基因","机甲","战舰","人工智能","文明","太空","能量","数据","粒子","机器人"],
"历史":["皇帝","朝廷","陛下","天下","臣","将军","大军","大明","大宋","大唐","郡","知府","宰相","圣旨"],
"游戏电竞":["游戏","玩家","副本","装备","技能","公会","比赛","战队","职业选手","荣耀","NPC","BOSS"],
"悬疑灵异":["鬼","诡异","恐怖","尸体","死亡","诅咒","怪物","鲜血","灵魂","阴阳","阴气","怨灵","凶宅"],
"军事":["红军","鬼子","部队","战士","团长","师长","步枪","大炮","战争","战场","阵地","冲锋","军旅"],
"都市日常":["公司","老板","手机","大学","同学","警察","医院","房子","工作","项目","合同"],
"二次元":["舰娘","提督","替身","漫威","动漫","二次元","漫画","萝莉"],
"恋爱":["老婆","女朋友","结婚","恋爱","媳妇","约会","表白","女友"],
}
rows=[]; summary=[]
for m in meta:
    idx=m["idx"]; c=pickle.load(open(os.path.join(WORK,"word_counts",f"{idx:03d}.pkl"),"rb")); n=sum(c.values())
    row={"idx":idx,"title":m["title"],"genre":m["genre"]}
    for th,ws in THEMES.items():
        cnt=sum(c.get(w,0) for w in ws)
        row[th]=round(cnt/n*10000,2)
        summary.append({"theme":th,"word":ws,"book":m["title"],"rate_per_10k":round(cnt/n*10000,2)})
    rows.append(row)
df=pd.DataFrame(rows)
df.to_csv(os.path.join(STAT,"theme_matrix.csv"),index=False,encoding="utf-8-sig")
sd=pd.DataFrame(summary)
agg=sd.groupby("theme")["rate_per_10k"].agg(["mean","max"]).sort_values("mean",ascending=False)
print(agg.round(2).to_string())
# top book per theme
for th in THEMES:
    sub=sd[sd.theme==th].sort_values("rate_per_10k",ascending=False).head(3)
    print(th, [(r.book, r.rate_per_10k) for r in sub.itertuples()])
print("\ndominant theme per book matches manual genre:")
for m in meta:
    row=df[df.idx==m["idx"]].iloc[0]
    tmax=max(THEMES, key=lambda th: row[th])
    print(f"{m['idx']:3d} {m['title']} | 手工:{m['genre']} | 主题词最高:{tmax}({row[tmax]})")
