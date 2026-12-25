# -*- coding: utf-8 -*-
"""Step 6: 网文套路短语 / 拟声词 / 表达习惯统计"""
import os, json, re
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("WN_WORK", os.path.join(ROOT, "work"))
STAT=os.path.join(WORK,"stats")
meta=json.load(open(os.path.join(STAT,"meta.json"),encoding="utf-8"))
PHRASES={
"表情动作":["嘴角","微微一笑","淡淡一笑","冷笑","苦笑","笑了笑","摇了摇头","点了点头","叹了口气","深吸一口气","眉头","眯起眼睛","眼中闪过","目光","脸色一变","脸色苍白","脸色铁青","嘴角勾起","露出一丝","若有所思","意味深长","不置可否","喃喃自语","哈哈大笑","目瞪口呆","面面相觑","脸色阴沉","嘴角微微"],
"心理情绪":["心中一动","心中一惊","心头一凛","不由得","不由自主","竟然","居然","果然","仿佛","似乎","莫名","一股寒意","杀意","毛骨悚然","倒吸一口凉气","心有余悸","不寒而栗","心神", "心中一凛"],
"过渡衔接":["与此同时","下一刻","下一秒","紧接着","另一边","不知不觉","不知过了多久","刹那间","顷刻间","转眼间","在这一刻","时间仿佛","空气凝固","死一般的寂静","落针可闻","片刻之后","许久","半晌"],
"程度方式":["微微","缓缓","轻轻","默默","淡淡地","冷冷道","沉声道","开口道","淡淡道","静静地","缓缓地","狠狠地","猛地","骤然","陡然","瞬间"],
"网文套话":["恐怖如斯","气势","气息","杀意","恐怖","强大","可怕","震撼","不可思议","难以想象","无法形容","前所未有","匪夷所思","深不可测","高深莫测"],
}
rows=[]; ono_rows=[]; ono_chars=["轰","砰","噗","嗡","叮","咔嚓","唰","嗖","嘭","噼里啪啦","吱呀","咕噜","噗通","轰隆","嗒","噔"]
for m in meta:
    idx=m["idx"]
    text=open(os.path.join(WORK,"corpus",f"{idx:03d}.txt"),encoding="utf-8").read()
    base=len(text)
    row={"idx":idx,"title":m["title"],"genre":m["genre"],"clean_chars":base}
    for cat,ps in PHRASES.items():
        for p in ps:
            row[p]=round(text.count(p)/base*10000,3)
    rows.append(row)
    orow={"idx":idx,"title":m["title"],"genre":m["genre"]}
    for c in ono_chars: orow[c]=round(text.count(c)/base*10000,3)
    ono_rows.append(orow)
df=pd.DataFrame(rows); df.to_csv(os.path.join(STAT,"cliche_phrases_per_book.csv"),index=False,encoding="utf-8-sig")
pd.DataFrame(ono_rows).to_csv(os.path.join(STAT,"onomatopoeia_per_book.csv"),index=False,encoding="utf-8-sig")
allp=[p for ps in PHRASES.values() for p in set(ps)]
summary=[]
for cat,ps in PHRASES.items():
    for p in dict.fromkeys(ps):
        total=sum(r[p] for r in rows)/len(rows)
        summary.append({"category":cat,"phrase":p,"mean_per_10k":round(total,3),"max_book":max(rows,key=lambda r:r[p])["title"],"max_rate":max(r[p] for r in rows)})
sd=pd.DataFrame(summary).sort_values("mean_per_10k",ascending=False)
sd.to_csv(os.path.join(STAT,"cliche_phrases_summary.csv"),index=False,encoding="utf-8-sig")
print(sd.head(30).to_string())
