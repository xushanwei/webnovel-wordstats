#!/usr/bin/env bash
# 冒烟测试：用 3 本合成小书跑 01→04，验证流程能跑通并产出非空结果。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
export WN_BOOKS="$TMP/books"
export WN_WORK="$TMP/work"
export WN_NO_DOWNLOAD=1

python "$ROOT/tests/make_sample_corpus.py" "$WN_BOOKS" >/dev/null

for step in 01_preprocess 02_char_analysis 02b_chapter_stats 03_word_count 04_word_analysis; do
  echo "---- $step"
  python "$ROOT/src/${step}.py" >/dev/null
done

python - <<'PY'
import json, os, sys, pandas as pd
work = os.environ["WN_WORK"]
meta = json.load(open(os.path.join(work, "stats", "meta.json"), encoding="utf-8"))
assert len(meta) == 3, f"应处理 3 本，实际 {len(meta)}"
assert all(m["cjk_chars"] > 0 for m in meta), "存在空书"
char_freq = pd.read_csv(os.path.join(work, "stats", "char_freq_global.csv"))
assert len(char_freq) > 100, "字种过少"
words = pd.read_csv(os.path.join(work, "stats", "word_freq_global_top2000.csv"))
assert len(words) > 50, "词种过少"
ch = pd.read_csv(os.path.join(work, "stats", "chapter_lengths.csv"))
assert ch.chapter_n_valid.min() >= 5, "章节切分异常"
print("SMOKE OK：", len(meta), "本 /", int(sum(m['cjk_chars'] for m in meta)), "汉字 /",
      len(char_freq), "字种 /", len(words), "词种")
PY

rm -rf "$TMP"
