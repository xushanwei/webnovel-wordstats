# -*- coding: utf-8 -*-
"""Step 1: 解码 -> 清洗广告 -> 统一UTF-8语料 + 结构与字符统计"""
import os, re, glob, json, pickle
import numpy as np
from multiprocessing import Pool
from collections import Counter
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("WN_WORK", os.path.join(ROOT, "work"))
SRC = os.environ.get("WN_BOOKS", os.path.join(ROOT, "books"))
CORPUS = os.path.join(WORK, "corpus")
os.makedirs(CORPUS, exist_ok=True)
os.makedirs(os.path.join(WORK, "stats"), exist_ok=True)

def parse_list():
    """优先读取书目列表文件；没有则从文件名 <编号>《书名》…作者：X.txt 推断。"""
    # 书目列表：优先 WN_LIST 指定；否则在 SRC 里找第一个 *列表*.txt（兼容任意批次命名）
    cands = ([os.environ["WN_LIST"]] if os.environ.get("WN_LIST") else
             sorted(glob.glob(os.path.join(SRC, "*列表*.txt"))))
    list_path = cands[0] if cands else os.path.join(SRC, "100本完结男频网文列表.txt")
    items = []
    if os.path.exists(list_path):
        txt = open(list_path, encoding="utf-8-sig", errors="ignore").read()
        for line in txt.splitlines():
            line = line.strip()
            m = re.match(r"^(\d+)[\.、]\s*(.+?)\s*[-－—]\s*(.+)$", line)
            if m:
                items.append((int(m.group(1)), m.group(2).strip().strip("《》"), m.group(3).strip()))
    if not items:
        for f in sorted(glob.glob(os.path.join(SRC, "*.txt"))):
            base = os.path.basename(f)
            if "列表" in base:
                continue
            m = re.match(r"^(\d{1,3})\s*《?(.+?)》?\s*(?:（.*?）)?\s*(?:作者[:：]\s*(.+?))?\.txt$", base)
            if m:
                title = m.group(2).strip().strip("《》")
                author = (m.group(3) or "佚名").strip()
                items.append((int(m.group(1)), title, author))
    items.sort()
    return items


def load_genres():
    """读取人工题材标注（data/genres.csv，列：idx,title,author,genre）。没有则返回空表。
    可用环境变量 WN_GENRES 指向其它批次的题材表（多批次语料不互相污染）。"""
    p = os.environ.get("WN_GENRES") or os.path.join(ROOT, "data", "genres.csv")
    if not os.path.exists(p):
        return {}
    import csv as _csv
    out = {}
    with open(p, encoding="utf-8-sig") as f:
        for row in _csv.DictReader(f):
            try:
                out[int(row["idx"])] = row.get("genre", "").strip()
            except (KeyError, ValueError):
                continue
    return out


AD_PAT = re.compile(r"(知轩藏书|zxcs\.zip|txt80\.com|八零电子书|看帮网|kanbang\.cc|搜书吧|更多精校|精校小说|用户上传之内容结束|本书为.*用户上传|请勿用于商业|版权归原作者|请支持正版|本书由|https?://|www\.|免费下载|全文阅读|最新章节|小说下载|书香门第|仅供试阅|24小时删除|广告合作|电子书下载|TXT下载|哔哔小说|笔趣|顶点小说|新笔趣阁|飘天文学|奇书网|68txt|biqu|盗版|正版订阅|起点中文网|纵横中文网|创世中文|本书首发|转载请保留|更多精彩|手机阅读|下载地址|内容简介[:：]?\s*$)")
SEP_PAT = re.compile(r"^[\s=\-—\*＊~～_·\.…#☆★]{8,}$")
CHAPTER_PAT = re.compile(r"^\s*(?:第\s*[0-9零一二三四五六七八九十百千万两〇]{1,12}\s*[章节回卷部集篇节]|[【\[]?第[0-9零一二三四五六七八九十百千万两〇]{1,12}[章节回卷部集篇节][】\]]?|卷\s*[0-9零一二三四五六七八九十百]{1,6}|Chapter\s*\d+|楔子|序章|序言|引子|后记|尾声|番外)", re.I)

def decode_file(path):
    b = open(path, "rb").read()
    if b.startswith(b"\xef\xbb\xbf"):
        return b.decode("utf-8-sig"), "utf-8-sig"
    try:
        return b.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return b.decode("gb18030"), "gb18030"

def clean_text(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    kept = []
    removed = 0
    for ln in lines:
        s = ln.strip()
        if SEP_PAT.match(ln):
            removed += 1
            continue
        if len(s) < 160 and AD_PAT.search(s):
            removed += 1
            continue
        kept.append(ln.rstrip())
    return "\n".join(kept), removed

def process(args):
    idx, title, author, path = args
    try:
        text, enc = decode_file(path)
    except Exception as e:
        return {"idx": idx, "error": str(e), "path": path}
    raw_chars = len(text)
    cleaned, ad_removed = clean_text(text)
    out_path = os.path.join(CORPUS, f"{idx:03d}.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(cleaned)
    # ---- structural stats ----
    lines = cleaned.split("\n")
    nonempty = [l.strip() for l in lines if l.strip()]
    paras = len(nonempty)
    chapters = sum(1 for l in nonempty if CHAPTER_PAT.match(l) and len(l) < 60)
    # dialogue: count chars inside “...” 「...」 『...』 "..."
    dq = 0
    for m in re.finditer(r"“([^”]{0,5000})”", cleaned):
        dq += len(m.group(1))
    for m in re.finditer(r"「([^」]{0,5000})」", cleaned):
        dq += len(m.group(1))
    for m in re.finditer(r"『([^』]{0,5000})』", cleaned):
        dq += len(m.group(1))
    emo = len(re.findall(r"!|！", cleaned))
    qm = len(re.findall(r"\?|？", cleaned))
    ell = len(re.findall(r"…|\.\.\.|。。。", cleaned))
    # ---- character counts via numpy ----
    arr = np.frombuffer(cleaned.encode("utf-32-le"), dtype="<u4")
    nonws = arr[~np.isin(arr, [10, 13, 32, 9, 12288, 0x3000, 0x00a0])]
    cjk_mask = (arr >= 0x4E00) & (arr <= 0x9FFF)
    cjk = arr[cjk_mask]
    bc = np.bincount((cjk - 0x4E00).astype(np.int32), minlength=0x9FFF-0x4E00+1)
    char_counts = {int(i + 0x4E00): int(c) for i, c in enumerate(bc) if c > 0}
    # category counts for non-CJK
    other = arr[~cjk_mask]
    vals, cnts = np.unique(other, return_counts=True)
    cat_counts = Counter()
    for v, c in zip(vals.tolist(), cnts.tolist()):
        ch = chr(v)
        if ch in "\n\r\t ": cat_counts["whitespace"] += c
        elif ch == "\u3000": cat_counts["whitespace"] += c
        elif '0' <= ch <= '9' or '０' <= ch <= '９': cat_counts["digit"] += c
        elif ('a' <= ch <= 'z') or ('A' <= ch <= 'Z') or ('ａ' <= ch <= 'ｚ') or ('Ａ' <= ch <= 'Ｚ'): cat_counts["latin"] += c
        elif unicodedata.category(ch).startswith("P") or unicodedata.category(ch).startswith("S") or ch in "“”‘’「」『』…—":
            cat_counts["punct"] += c
        else:
            cat_counts["other"] += c
    cjk_total = int(cjk.size)
    punct = cat_counts.get("punct", 0)
    digits = cat_counts.get("digit", 0)
    latin = cat_counts.get("latin", 0)
    ws = cat_counts.get("whitespace", 0)
    other_c = cat_counts.get("other", 0)
    # sentence estimate
    sents = len(re.findall(r"[。！？!?…]+[”」』\"']?", cleaned))
    meta = {
        "idx": idx, "title": title, "author": author, "filename": os.path.basename(path),
        "encoding": enc, "raw_bytes": os.path.getsize(path), "raw_chars": raw_chars,
        "clean_chars": len(cleaned), "nonws_chars": len(cleaned) - ws - cleaned.count("\u3000"),
        "cjk_chars": cjk_total, "unique_cjk": len(char_counts),
        "punct_chars": punct, "digit_chars": digits, "latin_chars": latin,
        "whitespace_chars": ws, "other_chars": other_c, "ad_lines_removed": ad_removed,
        "lines": len(lines), "paragraphs": paras, "chapters": chapters,
        "dialogue_chars": dq, "dialogue_ratio": round(dq / max(1, cjk_total + punct), 4),
        "exclaim": emo, "question": qm, "ellipsis": ell, "sentences": sents,
        "avg_sentence_len": round(cjk_total / max(1, sents), 2),
        "avg_para_len": round(len(cleaned) / max(1, paras), 1),
    }
    return meta, char_counts, out_path

if __name__ == "__main__":
    items = parse_list()
    files = sorted(glob.glob(os.path.join(SRC, "*.txt")))
    files = [f for f in files if "列表" not in f]
    # map idx prefix to file
    fmap = {}
    for f in files:
        m = re.match(r"^(\d{3})", os.path.basename(f))
        if m: fmap[int(m.group(1))] = f
    missing = [i for i, _, _ in items if i not in fmap]
    if missing:
        print("WARN 缺少文件:", missing)
    tasks = [(idx, title, author, fmap[idx]) for idx, title, author in items if idx in fmap]
    print("tasks", len(tasks))
    metas = []
    global_char = Counter()
    per_book_chars = {}
    with Pool(2) as pool:
        for res in pool.imap_unordered(process, tasks, chunksize=1):
            if isinstance(res, dict):
                print("ERROR", res); continue
            meta, cc, out_path = res
            metas.append(meta)
            global_char.update(cc)
            per_book_chars[meta["idx"]] = cc
            print(meta["idx"], meta["title"], meta["cjk_chars"], "uniq", meta["unique_cjk"], "ch", meta["chapters"], flush=True)
    metas.sort(key=lambda x: x["idx"])
    genres = load_genres()
    for mt in metas:
        mt["genre"] = genres.get(mt["idx"], "未标注")
    with open(os.path.join(WORK, "stats", "meta.json"), "w", encoding="utf-8") as f:
        json.dump(metas, f, ensure_ascii=False, indent=1)
    with open(os.path.join(WORK, "stats", "char_counts.pkl"), "wb") as f:
        pickle.dump({"global": dict(global_char), "per_book": per_book_chars}, f)
    print("DONE", len(metas), "global unique cjk", len(global_char), "total cjk", sum(global_char.values()))
