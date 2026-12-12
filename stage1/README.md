# 成员 1 · 环境、统一评测与基座诊断

## 组员快速复核

克隆后将课包中的 `benchmark/`、`train/` 放在与仓库并列的位置。仓库内 [baseline](baseline/) 提供 500 条原始生成、token ID、判定、环境和汇总。共享副本省去题面和参考答案，运行脚本会从课程包按 ID 读取。原机器上的完整日志另含提示与答案。首次复核只需 Python 3.11+ 标准库，在仓库根目录运行

```shell
python stage1/verify_results.py stage1/baseline
python stage1/verify_results.py stage1/baseline --inspect-objects
```

预期输出为 `500 per-question judgments and the summary were reproduced.`。第二条命令另列出以对象开头的 376 条输出中，首个完整对象单独作为调用时内容匹配的 132 个 ID，仅用于诊断。按 ID 对比各阶段，避免按生成顺序连接。编码统计见 [训练审计](baseline/training_stats.json)，单样本检查见 [LoRA 记录](baseline/lora_environment_probe.json)。训练语料、测试集、模型与虚拟环境由组员在本地准备。

## 细粒度错误归因（选做）

第二条命令还会输出 [七类统计与逐题 ID](baseline/object_analysis.json)。其中 `first_object_ids` 按首个对象的辅助判定分组，`trailing_text_ids` 标出对象之后还有额外文本的子集。132 题匹配中有 40 题存在续写。88 题仅凭首个对象无法覆盖所需次数，其中 42 题仍有后文。该统计独立于正式评分。可用 `--object-report 新文件.json` 导出结果。

## 文件与工作目录

所有命令均从作业根目录运行，根目录包含 `LLM-Tune-Apply/`、`benchmark/`、`train/` 和 `models/`。课程发放的训练及评测数据已位于对应目录，保留原始文件。GitHub 项目克隆在 `LLM-Tune-Apply/`，上游提交为 `f64ee44d1ba7d3cf9022e857ac985b958e7cf0a9`。

- `protocol.py` 提供提示拼接、监督编码和整题评分规则。
- `evaluate.py` 支持直接加载原始模型或在同一 Base 上加载本地 PEFT 适配器。
- `audit_training.py` 检查训练数据与来源 ID 对齐，并导出首条训练样本的编码证据。
- `probe_lora.py` 用首条训练样本检验 GPU 上的 LoRA 前向、反向和梯度。
- `verify_results.py` 从原始输出和课程数据重新计算逐题判定与汇总。
- 正式基线产物位于 `results/stage1/base_dev/`。逐题 JSONL 含题目 ID、输入提示、生成 token ID、原始输出、参考答案、预测、停止原因与判定。写入顺序按输入 token 数批处理，`index` 为课程文件顺序。

## 环境

实测软件见正式产物的 `run.json`。本项目采用 PyTorch、Hugging Face Transformers 和 PEFT，微调方法选用 LoRA。现有环境保存在 `.venv-stage1/`。在另一台 Windows CUDA 设备上，可从作业根目录执行以下安装命令。其他平台请安装对应平台的 PyTorch CUDA 版。

```powershell
python -m venv .venv-stage1
$stage1Python = ".\.venv-stage1\Scripts\python.exe"
& $stage1Python -m pip install "torch==2.6.0+cu126" --index-url https://download.pytorch.org/whl/cu126
& $stage1Python -m pip install -r LLM-Tune-Apply/stage1/requirements.txt
$env:HF_HOME = Join-Path (Get-Location) ".cache-stage1/huggingface"
```

模型已下载到 `models/Qwen2.5-0.5B/`。迁移环境时可复制该目录，或从 [Qwen 官方模型仓库](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) 下载固定版本。该版本的 `model.safetensors` SHA-256 为 `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342`。

```powershell
& $stage1Python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B', revision='060db6499f32faf8b98477b0a26969ef7d8b9987', local_dir='models/Qwen2.5-0.5B', allow_patterns=['*.json','*.txt','model.safetensors','LICENSE','README.md'])"
```

## 复现

```powershell
$stage1Python = ".\.venv-stage1\Scripts\python.exe"
$env:HF_HOME = Join-Path (Get-Location) ".cache-stage1/huggingface"
& $stage1Python LLM-Tune-Apply/stage1/audit_training.py --output results/stage1/data_audit.json
& $stage1Python LLM-Tune-Apply/stage1/probe_lora.py --output results/repro/lora_environment_probe.json
& $stage1Python LLM-Tune-Apply/stage1/evaluate.py --split quick100 --limit 3 --batch-size 3 --output results/repro/smoke
& $stage1Python LLM-Tune-Apply/stage1/evaluate.py --split dev --output results/repro/base_dev
& $stage1Python LLM-Tune-Apply/stage1/verify_results.py results/repro/base_dev
```

`quick100` 是诊断集的子集，调试结果独立保存。正式运行使用完整的 500 道诊断题。每次生成指定一个新的输出目录。脚本逐批写入原始结果，成功跑完后生成 `summary.json` 并把 `run.json` 标为 `complete`。

## 三阶段共用的评测设置

- 使用课包提供的 system 文本和 user 模板，按原顺序紧凑序列化工具定义，保留原始 query。用显式的 Qwen ChatML 角色标记包装，不加示例，以 assistant 起始标记后的换行为生成边界。输入左填充并附 attention mask，丢弃完整的批内输入宽度后保存生成内容。
- 主对照使用 BF16、SDPA、贪心解码、缓存、每题最多生成 256 个 token，默认批量 16。两类停止 token 是 `<|endoftext|>`（151643）和 `<|im_end|>`（151645）。保存停止 token 和生成文本，裁掉批内填充。数组闭合后仍按相同停止条件生成，评分时只读开头首个完整数组。
- 解析允许前导空白，数组内每个对象须含字符串 `name` 和对象 `arguments`。数组之后的文字保留在日志中。前置解释、Markdown、残缺 JSON 或无效调用对象均为格式失败。
- 工具名要求使用题目定义的全名。参考答案先试全名，再尝试唯一的点分名末段，例如 `simple_363` 的 `find_closest` 映射到 `restaurant_search.find_closest`。
- 参数候选列表中任一候选值匹配即可。逐层比较类型和值，区分布尔值、字符串、整数和浮点数，保留字符串大小写、数组内元素顺序，忽略对象键顺序。只在该参数非必填且候选含空串时允许省略。额外参数判错。
- 调用之间用二分匹配找完整的一一对应，允许换序，保留调用次数和重复调用。合法空数组用于无适用工具。整题只记一个结果，先检查格式，再检查误调用或漏调用、调用次数、工具名多重集、参数。五类准确率各以该类全部题目为分母。

## 交接给阶段二和阶段三

训练时导入 `protocol.training_encoding(tokenizer, row["messages"])`，让训练输入与评测前缀一致。该函数输出 `input_ids`、`attention_mask` 和 `labels`，前缀标签为 `-100`，assistant JSON 和末尾的 `<|im_end|>` 参与监督。批量填充时将填充标签设为 `-100`。记录实际 LoRA 配置、训练步数、损失和选点依据。阶段二和阶段三从同一份官方 Base 分别初始化。

本地适配器产出后，在诊断集上复用评测入口。将命令中的适配器路径替换为实际产物。

```powershell
& $stage1Python LLM-Tune-Apply/stage1/evaluate.py --split dev --adapter checkpoints/stage2 --output results/stage2/dev
```

方案定型后，成员 3 用 `--split test` 分别运行 Base、阶段二适配器、阶段三适配器，保持主对照配置一致并指定各自的输出目录。阶段二和阶段三的训练、最终测试及三阶段总报告由对应分工接续。

框架文档见 [Transformers 生成接口](https://huggingface.co/docs/transformers/v4.48.3/en/main_classes/text_generation) 和 [PEFT v0.15.2 LoRA 文档](https://github.com/huggingface/peft/blob/v0.15.2/docs/source/developer_guides/lora.md)。
