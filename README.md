# 中文网络小说字词统计（webnovel-wordstats）

> 用一套可复现的脚本，把 **100 本完结男频网文（约 3.19 亿汉字 / 1.89 亿词次）** 拆成字频、词频、文风、题材、共现、套路短语、词汇多样性等多维指标，并自动出 35 张图。
> v2 新增 Step 11–12：全量二字接续、字词跨书 DF、句首/句末字、对话语体对比、情感与章节爽点曲线、数量表达、叠词称谓、偏旁构形、作者功能词指纹等 23 张统计表 + 12 张图，详见 [对比报告](docs/comparison.md)。
> 面向：文本计量、网文研究、写作风格分析、中文 NLP 教学与练手。

<p>
  <img alt="python" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="data" src="https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey">
  <img alt="corpus" src="https://img.shields.io/badge/corpus-319M%20chars%20%7C%20100%20books-orange">
</p>

**本项目不含任何小说原文。** 仓库只发布代码、聚合统计结果（字频/词频等都是不可逆的统计量）与图表；语料需你自备（见 [语料要求](#语料要求)）。

---

## 一眼看结论

| 指标 | 数值 |
|---|---|
| 语料规模 | 100 本 / **319,322,917** 汉字 / 392,814,404 字符 / 116,656 章 |
| 字种（不重复汉字） | **8,084**（GB2312 一级+二级共 6,763，说明用字已覆盖到三级生僻字） |
| 词次 | **188,895,389**；词种 **1,053,303** |
| 覆盖率 | 前 **131** 字覆盖 50% 文本，前 **1,084** 字覆盖 90% |
| 词覆盖率 | 前 **457** 词覆盖 50%，前 **20,512** 词覆盖 90% |
| 字熵 | **9.562 bit**（困惑度 756） |
| 词熵 | **12.112 bit** |
| 高频词垄断度 | 单字「的」占全部汉字 **3.80%**；Top10 字合计 **15.4%** |
| 词种长尾 | hapax（只出现一次）词 **536,294**，占词种 50.9% |
| 独家性 | **695,130** 个词只在 1 本书里出现过，占全部词种 66% |
| 同作者相似度 | 同作者不同书 **0.065**；同题材不同作者 **0.037**；跨题材 **0.029** |

完整报告：[docs/report.html](docs/report.html)（单页，含初版 23 张 + v2 新增 12 张共 35 张图）｜方法细节：[docs/methodology.md](docs/methodology.md)｜发现清单：[docs/findings.md](docs/findings.md)｜**v2 扩展与口径对比：[docs/comparison.md](docs/comparison.md)**

### 几张代表作

| 全局字云 | 全局词云 |
|---|---|
| ![](figures/20_全局字云.png) | ![](figures/21_全局词云.png) |

| 百书词云天图（一书一云） | 文风地图（句长 × 对话占比） |
|---|---|
| ![](figures/23_百书词云天图.jpg) | ![](figures/05_文风地图.png) |

全部图表见 [`figures/`](figures)。

---

## 语料要求

脚本默认读取 `books/`（可用 `WN_BOOKS` 覆盖）里的 `.txt` 文件，命名建议：

```
001《惊悚乐园》（校对版全本）作者：三天两觉.txt
002《文化入侵异世界》作者：姐姐的新娘.txt
```

- 文件名里的 `001` 编号用于排序和对应 `data/genres.csv` 的题材标签；`《书名》` 与 `作者：X` 会被自动解析，缺作者记为「佚名」。
- 若目录里有 `100本完结男频网文列表.txt`（每行 `序号. 书名 - 作者`），优先按它解析。
- 编码：UTF-8 / UTF-8-BOM / GB18030 自动识别。
- 题材标签在 `data/genres.csv`（`idx,title,author,genre`），换成自己的语料时改这张表即可；不做标注则全部记为「未标注」，题材相关图表会跳过该分组。

> 用别人的语料前请确认你有权处理这些文本；本仓库不提供、不缓存任何原文。

---

## 安装与运行

```bash
git clone https://github.com/<you>/webnovel-wordstats.git
cd webnovel-wordstats
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) 放语料
mkdir -p books && cp /path/to/*.txt books/

# 2) 跑全流程（01 → 12）
bash run_all.sh
# 只想快速补齐 v2 扩展维度（需先有 books/ 与 work/corpus）：
python src/01_preprocess.py
python src/11_extended_dimensions.py
python src/12_extended_charts.py
# 或逐步执行
python src/01_preprocess.py      # 解码/清洗/章节识别 → work/corpus
python src/02_char_analysis.py   # 字频、覆盖率、熵、Zipf
python src/02b_chapter_stats.py  # 章长统计
python src/03_word_count.py      # jieba 分词 → 全局词频
python src/04_word_analysis.py   # 词频分析、TF-IDF、聚类、相似度
python src/05_pos_sample.py      # 词性抽样（每本 15 万字）
python src/06_cliche_phrases.py  # 套路短语 / 拟声词
python src/07_cooccur.py         # 词共现网络 + PMI
python src/08_charts.py          # 图表 01–04 + 主表
python src/08b_charts.py         # 图表 05–19
python src/09_wordclouds.py      # 字云 / 词云（20–24）
python src/10_theme_matrix.py    # 题材标记词矩阵
python src/11_extended_dimensions.py  # v2 扩展统计（23 张新表）
python src/12_extended_charts.py      # v2 扩展图表（25–36）
```

- 全量 100 本在 2 核机器上约 **15–25 分钟**（jieba 分词是瓶颈）。
- 中文字体首次运行会自动下载到 `assets/fonts/`（Noto Sans/Serif SC，约 50MB）；不想联网可设 `WN_NO_DOWNLOAD=1` 并自备字体，或直接装系统中文字体。
- 停用词表首次运行自动从 [goto456/stopwords](https://github.com/goto456/stopwords) 拉取到 `work/dict/`；离线时用内置紧凑词表兜底（`src/fetch_stopwords.py`）。

### 环境变量

| 变量 | 作用 | 默认 |
|---|---|---|
| `WN_BOOKS` | 语料目录 | `./books` |
| `WN_WORK` | 中间产物目录（corpus/stats/figs） | `./work` |
| `WN_NO_DOWNLOAD` | `1` = 不联网下载字体 | 未设置 |
| `WN_GENRES` | 题材标注表（多批次语料时指向本批次表，如 `data/genres_b2.csv`） | `./data/genres.csv` |
| `WN_LIST` | 书目列表文件（不设时自动找语料目录下第一个 `*列表*.txt`） | 自动 |

---

## 目录结构

```
├── src/                  # 01–12 分析脚本（编号即执行顺序）+ 工具脚本
├── data/
│   ├── genres.csv        # 100 本书的题材人工标注
│   ├── char_radicals.json # Unihan kRSUnicode 康熙部首映射（Step 11 用）
│   └── results/          # 已发布的聚合统计结果（CSV/JSON，含 v2 扩展 23 表）
├── figures/              # 35 张成品图（PNG/JPG）
├── docs/                 # report.html 报告、方法论、发现清单、v2 对比报告
├── assets/fonts/         # 字体缓存（不入库，运行时下载）
└── run_all.sh
```

## 输出什么

| 产物 | 位置 | 说明 |
|---|---|---|
| 统一 UTF-8 语料 | `work/corpus/001.txt…` | 去掉站点广告串、分隔线后的正文 |
| 元数据 | `work/stats/meta.json` | 每本的编码、字符构成、章数、对话比、标点密度等 |
| 字频/词频 | `work/stats/char_freq_global.csv`、`word_freq_global_top2000.csv` | 全量频次、每万字频次 |
| 单本指标 | `work/stats/master_table.csv` | 79 列 × 每本一行 |
| 相似度/聚类 | `book_cosine_sim.npy`、`book_pca.npy`、`book_similarity_top5.csv` | TF-IDF 4000 维余弦 + PCA |
| 套路短语 | `cliche_phrases_summary.csv`、`cliche_phrases_per_book.csv` | 87 个短语 × 每万字 |
| 共现网络 | `cooccur_edges.csv` | 句内共现 + PMI |
| v2 扩展统计 | `char_df_top5000.csv`、`bigram_global_top5000.csv`、`sentiment_per_book.csv`、`chapter_sentiment.csv`、`author_function_words.csv` 等 23 表 | 跨书 DF、全量 2-gram、句首/句末、对话语体、情感/爽点曲线、数量叠词、偏旁构形、作者指纹等 |
| 图表 | `work/figs/*.png` → `figures/` | 35 张（01–17、19–36） |

`data/results/` 里放的是**已跑完的 100 本结果**，可以直接拿去做二次分析，不必重跑。

---

## 方法要点

1. **清洗**：正则剔除「知轩藏书 / 八零电子书 / 最新章节 / 请支持正版」等 2,830 行站点广告与分隔线，正文不做其他改动（不删标点、不做繁简转换）。
2. **字频**：汉字限定 `U+4E00–U+9FFF`；非汉字按 空白/数字/拉丁/标点/其他 分类计数。
3. **分词**：jieba 精确模式 + HMM 新词发现，全量 3.19 亿字一次跑完，不做抽样。
4. **实词**：剔除三张停用词表 + 单字虚词后的 Top500 内容词用于 TF-IDF、共现、词云。
5. **相似度**：每本取全局 Top4000 实词的 TF-IDF 向量，两两余弦；再用 PCA 降到 2 维看聚类。
6. **熵**：字/词分布香农熵 \(H=-\sum p_i\log_2 p_i\)，困惑度 \(2^H\)。
7. **Zipf**：对 `log(rank)`–`log(freq)` 做最小二乘，报告斜率与 \(R^2\)。
8. **Heaps 定律**：\(V = K N^{\beta}\)，逐本拟合看词汇增长速度。
9. **章长**：以「第N章 / 卷X / 楔子 / 番外」等标题切章，剔除 <100 字的目录行，统计中位/极值/P90/变异系数。
10. **词性**：每本抽 15 万字做 `jieba.posseg` 标注（HMM=True），得到词性分布、人名地名候选、成语。

指标定义与口径细节见 [docs/methodology.md](docs/methodology.md)。

---

## 已知局限

- **分词口径**：jieba 会把「不由得」「缓缓地」等切成固定搭配，也会把生造词切碎；不同分词器（pkuseg、LTP、HanLP）结果不可直接比数值，只能比趋势。
- **词性抽样**：为控时只抽每本 15 万字，比例类指标有 ±0.3pp 量级的抽样误差，不要当作精确值。
- **题材标签**：`data/genres.csv` 是人工标注，一本书只给一个主标签，跨题材作品会被强行归类。
- **图表文案**：部分图标题写死了「100 本」「1.8 亿」等默认语料的措辞；换语料后指标会按实际数据重算，但标题文字需要自己改。
- **相似度绝对值**：TF-IDF 余弦受词表规模影响，`0.065` 这类数字只在同一套流程内可比较，不能跨论文直接引用。
- **情感词典法**：Step 11 的章节情感与爽点曲线基于内置正负/冲突/爽点词典，非监督模型，对反讽与语境无能为力；仅作量化趋势参考。
- **无句法/深层语义层**：未做依存句法、实体关系抽取；句式复杂度与笔画字典仍属开放项。

---

## Roadmap（欢迎 PR）

- [x] 章节级情感曲线与爽点节奏（Step 11 `chapter_sentiment.csv` + 图 30）
- [x] 情感词典与情绪密度分析（Step 11 `sentiment_per_book.csv` + 图 29）
- [x] 标题用词与命名套路（Step 11 `chapter_title_words.csv` + 图 35）
- [x] 新造词 / 网络用语自动挖掘（Step 11 `novel_coined_words.csv`，df≤3 且高频）
- [x] 作者功能词指纹（Step 11 `author_function_words.csv` + `author_fingerprint.json`）
- [ ] 多分词器对照（pkuseg / HanLP / LTP），量化口径差异
- [ ] 人物共现网络与关系图（把 `names_candidates.csv` 升级成角色网络）
- [ ] 对话归属（谁说了一句），做角色语言指纹
- [ ] 字形复杂度（笔画字典）与句式依存句法复杂度
- [ ] 增量模式：只处理新增书目，不重跑全量
- [ ] 输出 Parquet + DuckDB 查询示例

---

## 数据与合规

- **代码**：MIT（见 [LICENSE](LICENSE)）。
- **聚合统计结果与图表**：CC BY 4.0，转载注明来源即可。
- **不包含原文**。仓库内所有 `.csv/.json/.png` 都是词频、章节长度、相似度这类统计量；`.gitignore` 已排除 `books/`、`work/`、`*.7z/*.zip`、`*.txt`，防止误提交小说全文。
- 如需在自己机器上复现，请自行准备**你有权使用**的文本；请勿把清洗后的全文推进公开仓库。

## 引用

```bibtex
@misc{webnovel-wordstats,
  title  = {中文网络小说字词统计：100 本完结男频网文的字频、词频与文风量化},
  author = {xushanwei},
  year   = {2025},
  url    = {https://github.com/xushanwei/webnovel-wordstats}
}
```
