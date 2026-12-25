#!/usr/bin/env bash
# 一键跑完全流程：01 → 12
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d books ] || [ -z "$(ls -A books 2>/dev/null)" ]; then
  echo "请先把语料放进 books/（.txt），或设置 WN_BOOKS 指向语料目录" >&2
  exit 1
fi

for step in 01_preprocess 02_char_analysis 02b_chapter_stats 03_word_count \
            04_word_analysis 05_pos_sample 06_cliche_phrases 07_cooccur \
            08_charts 08b_charts 09_wordclouds 10_theme_matrix \
            11_extended_dimensions 12_extended_charts; do
  echo "==== $step ===="
  python "src/${step}.py"
done

echo "完成：中间产物在 work/，图表在 work/figs/"
