# 参与贡献

欢迎 PR。几条硬规则：

1. **不要提交任何小说原文**。`.txt`、压缩包一律不进仓库；CI 里有一条检查会直接把这类文件判为失败。
2. 新增/修改指标时，同步更新 `docs/methodology.md` 的口径说明（定义、分母、已知偏差）。
3. 新图请连同生成代码一起提，图放在 `figures/`，命名沿用 `NN_中文名.png` 的编号风格。
4. 换分词器、改停用词表这类会影响绝对值口径的改动，请在 PR 描述里说明「趋势是否可比」。
5. 提交前至少跑通：

```bash
python -m py_compile src/*.py
bash tests/smoke_run.sh
```

## 想加新分析？先看这几个入口

- 新的字/词指标 → `src/02_char_analysis.py`、`src/04_word_analysis.py`
- 新的文风维度（视角、时态、语域）→ `src/08b_charts.py`
- 新的套路词表 → `src/06_cliche_phrases.py` 顶部的 `PHRASES` 字典
- 新的题材标记词 → `src/10_theme_matrix.py` 顶部的 `THEMES` 字典
