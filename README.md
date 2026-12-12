# LLM-Tune-Apply

## 成员 1 · 原始基座诊断

Qwen2.5-0.5B Base 在课程诊断集答对 27/500 题（5.40%）。[新版交付报告](stage1/阶段一工作报告.pdf) · [五类成绩](stage1/baseline/summary.json) · [脚本与复现步骤](stage1/README.md)

从仓库根目录运行以下命令即可核对全部 500 条判定。需要 Python 3.11+ 和课程提供的 `benchmark/` 目录，默认放在仓库的上一级。其他位置可追加 `--benchmark 路径`。

```shell
python stage1/verify_results.py stage1/baseline
```
