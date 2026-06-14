# 数据

原始数据文件：

`raw/NepalEqUSGSGallen.gpkg`

- 来源：https://zenodo.org/records/14626080
- 直接下载：https://zenodo.org/records/14626080/files/NepalEqUSGSGallen.gpkg?download=1
- SHA-256：`26410160d422e8a9edf955b74bd5670c3b0f676db9661caa897fff0fcd8978ca`
- 原始记录数：16,533
- 按论文条件筛选 `Slp_m > 10` 后：14,925
- 滑坡正样本：3,227

训练脚本通过 Python 标准库 `sqlite3` 读取 GeoPackage 属性表
`NepalEqUSGSGallen`，因此核心实验不要求安装 GeoPandas。

