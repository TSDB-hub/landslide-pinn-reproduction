# 实验配置

当前复现统一使用命令行参数配置，完整可执行命令见
[`../docs/REPRODUCTION_COMMANDS.md`](../docs/REPRODUCTION_COMMANDS.md)。

每次运行都会把实际参数写入输出目录中的 `run_config.json`。该文件与
`checkpoint/history.csv`、`test_metrics.json` 和逐样本预测应一起归档，不能只依赖
命令行历史。批量实验可以在本目录保存 Shell 启动脚本，但不要修改 `vendor/` 中的
官方代码。
