# -*- coding: utf-8 -*-
"""中文字体解析：优先用 assets/fonts 下的 Noto Sans/Serif SC，缺失则自动下载，
再不行退到系统里的任意 CJK 字体（避免 matplotlib 画出「豆腐块」）。

字体为 Noto（SIL Open Font License 1.1），可自由分发，但体积大（单文件 ~16MB），
因此仓库默认不提交字体文件，由本模块按需拉取。
"""
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT_DIR = os.path.join(ROOT, "assets", "fonts")

SOURCES = {
    "NotoSansSC-Regular.otf":
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/SimplifiedChinese/NotoSansSC-Regular.otf",
    "NotoSansSC-Bold.otf":
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/SimplifiedChinese/NotoSansSC-Bold.otf",
    "NotoSerifSC-Bold.otf":
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/SimplifiedChinese/NotoSerifSC-Bold.otf",
}


def _system_cjk_font():
    """在系统里找一个能显示中文的字体做兜底。"""
    try:
        from matplotlib import font_manager as fm
        prefer = ["Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Zen Hei",
                  "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti SC", "Arial Unicode MS"]
        have = {f.name: f.fname for f in fm.fontManager.ttflist}
        for name in prefer:
            if name in have:
                return have[name]
        for f in fm.fontManager.ttflist:
            if any(k in f.name for k in ("CJK", "Han", "Hei", "Song", "Ming")):
                return f.fname
    except Exception:
        pass
    return None


def ensure_font(name):
    """返回可用字体路径；下载失败则退回系统 CJK 字体。"""
    p = os.path.join(FONT_DIR, name)
    if os.path.exists(p) and os.path.getsize(p) > 100_000:
        return p
    os.makedirs(FONT_DIR, exist_ok=True)
    if os.environ.get("WN_NO_DOWNLOAD") != "1":
        try:
            print(f"[fonts] 下载 {name} …", file=sys.stderr)
            tmp = p + ".part"
            with urllib.request.urlopen(SOURCES[name], timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            if os.path.getsize(tmp) > 100_000:
                os.replace(tmp, p)
                return p
            os.remove(tmp)
        except Exception as e:
            print(f"[fonts] 下载失败（{e}），改用系统字体", file=sys.stderr)
    fb = _system_cjk_font()
    if fb:
        return fb
    raise RuntimeError("找不到中文字体：请把 NotoSansSC-Regular.otf 放进 assets/fonts/ 或安装任意中文字体")


FONT_R = ensure_font("NotoSansSC-Regular.otf")
FONT_B = ensure_font("NotoSansSC-Bold.otf")
FONT_SERIF = ensure_font("NotoSerifSC-Bold.otf")


def register_all():
    """把字体注册进 matplotlib，返回 sans-serif 字体名。"""
    from matplotlib import font_manager as fm
    for p in (FONT_R, FONT_B, FONT_SERIF):
        try:
            fm.fontManager.addfont(p)
        except Exception:
            pass
    try:
        return fm.FontProperties(fname=FONT_B).get_name()
    except Exception:
        return "DejaVu Sans"


if __name__ == "__main__":
    print("regular:", FONT_R)
    print("bold   :", FONT_B)
    print("serif  :", FONT_SERIF)
