# 实验结果归档

训练输出不提交到 Git 历史。下列本地压缩包可上传为 GitHub Release 附件：

| 文件 | 内容 | 大小 | SHA-256 |
|---|---|---:|---|
| `landslide-pinn-results-20260612.tar.gz` | 主模型、随机/空间十折、Bootstrap 与环境记录 | 58 MB | `0cc05a149b68a1821065693129cee78548ffd7552e1571118a93394bcd7cf1d7` |
| `mlp-improved-results.tar.gz` | MLP 与组合改进 PINN | 1.8 MB | `7092d81c6f079367b976f01e4ec0bea2fe166cc9f2eb2f14ad5c6a2dbf8d4df0` |
| `dropout-ablation-results.tar.gz` | Dropout 0.05 和 0.10 单次划分消融 | 2.2 MB | `3aea99b1732ed4be4fb5e5b83f0d0f4132b78e1e8ec21f0ccff75be53da863da` |
| `spatial-dropout005-results.tar.gz` | Dropout 0.05 空间十折 | 6.1 MB | `7b91ed9af60c40248843628b744863635183e99f44549b31e44a8eb9c8660416` |

上传前可在 macOS 上重新校验：

```bash
shasum -a 256 \
  landslide-pinn-results-20260612.tar.gz \
  mlp-improved-results.tar.gz \
  dropout-ablation-results.tar.gz \
  spatial-dropout005-results.tar.gz
```

Linux/WSL2 使用 `sha256sum`。原始 GeoPackage 应从 Zenodo 下载，不建议重新分发；
论文 PDF 只提供 DOI 链接。
