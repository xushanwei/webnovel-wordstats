# 字体目录

本目录默认是空的：中文字体体积大（Noto Sans/Serif SC 合计约 50MB），不随仓库分发。

首次运行 `08b_charts.py` / `09_wordclouds.py` 时，`src/fonts_util.py` 会自动从
[notofonts/noto-cjk](https://github.com/notofonts/noto-cjk) 下载以下文件到这里：

- `NotoSansSC-Regular.otf`
- `NotoSansSC-Bold.otf`
- `NotoSerifSC-Bold.otf`

也可手动放置（文件名必须一致），或设 `WN_NO_DOWNLOAD=1` 让脚本退回系统中文字体
（如 Noto Sans CJK SC、思源黑体、文泉驿、微软雅黑、苹方）。

字体许可：SIL Open Font License 1.1。
