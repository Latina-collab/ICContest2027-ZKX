# ICContest2027-ZKX 协作指南

本仓库用于第十一届集创赛中科芯企业命题备赛。当前公开脚本用 COCO128 复测 YOLO11 在 Windows 笔记本上的训练显存和吞吐量。结果仅代表本机资源消耗，不能据此判断比赛精度、CKS 量化效果或部署可行性。

默认用中文交流和写文档，保留代码标识符及技术术语原名。只改与任务相关的文件。以下命令均在仓库根目录用 PowerShell 7 执行。

## 文件与提交范围

- [项目说明](.github/README.md) 包含实测环境、数据和权重准备步骤、实测表。更新表格时，只引用本次审计通过且能追溯到具体运行的 `experiments/vram/summary.csv` 数据，禁止估算或编造。
- [`.gitignore`](.gitignore) 采用白名单。不要强制添加被忽略的文件。新增公开文件需先确认发布范围，再逐项放行。
- `.docs/`、`data/`、`models/`、`experiments/`、`.cache/`、`Ultralytics/` 和 `.python-path.local` 仅供本地使用。不要提交私有资料、绝对路径、数据集、权重或运行产物。

## 入口和参数

优先用 [test_vram.ps1](src/test_vram.ps1) 启动。解释器选择顺序为 `-Python` → `$env:ZKX_PYTHON` → `.python-path.local` → PATH 中的 `python.exe`。保留 `PYTHONUTF8=1` 及原值恢复、日志和非零退出码处理。

| PowerShell 参数 | 允许值 | 默认值 |
| --- | --- | --- |
| `-Model` | `yolo11n`、`yolo11s`、`yolo11m` | `yolo11s` |
| `-Size` | 640、960 | 640 |
| `-Batch` | 4、8、16 | 8 |
| `-Epochs` | 1–20 | 5 |

[probe_vram.py](src/probe_vram.py) 仅对模型限定选项，数值参数只解析为整数，直接调用时默认训练 **1 轮**。新增模型时同步检查两端参数校验和 [audit_vram.py](src/audit_vram.py) 的排序键 `'nsm'.index(...)`。新增批大小必须能整除 112，且每轮超过两批，以便测量预热后的速度。

## 训练和审计约定

- **训练**保持 `YOLO_OFFLINE=true`、`YOLO_AUTOINSTALL=false` 和 Windows 下的 `workers=0`、`CREATE_NO_WINDOW`。将 128 张 JPG 排序后用 `random.Random(42)` 打乱，取 112 张训练、16 张验证。沿用 CUDA、AMP、AdamW 和内存缓存。
- **审计**只用 Python 标准库。更改 `result.json` 或 `gpu.csv` 时同步核对数据划分、原始权重 SHA-256、采样阶段与极值、训练指标、逐轮 AMP、批大小、优化器步数和输出权重的检查。保持 `summary.csv` 使用 `utf-8-sig` 编码。
- **整卡峰值**来自 GPU 0 上约每 150 ms 一次的 `nvidia-smi` 采样，包含后台占用，可能漏掉瞬时峰值。不要用 PyTorch 预留显存替代。
- **训练吞吐量**按总训练图片数除以各轮训练秒数之和计算。README 使用 `train_img_s`，包含首批开销，排除验证和保存时间。不要混用去掉前两批的 `warm_img_s`。

## 按改动验证

**只改文档**时，核对路径、命令、默认值和数据来源，无需训练。

**修改脚本**后，先做无 GPU 的语法检查。不要导入探针或用它的 `--help` 做检查。它在解析参数前就会切换到 `models/`，并可能改写已有的 `Ultralytics/settings.json`。

```powershell
python.exe -B -c "from pathlib import Path; [compile(p.read_bytes(), str(p), 'exec') for p in map(Path, ('src/probe_vram.py', 'src/audit_vram.py'))]"
if ($LASTEXITCODE -ne 0) { throw 'Python 语法检查失败' }
$parseErrors = $null
[void][System.Management.Automation.Language.Parser]::ParseFile(
    (Resolve-Path .\src\test_vram.ps1).Path, [ref]$null, [ref]$parseErrors)
if ($parseErrors) { throw $parseErrors[0] }
```

**修改运行或审计逻辑**后，在环境齐备时完成一次最小复测。改动启动脚本还要检查非法参数和子进程失败时的行为。两份 Python 脚本均依赖 `assert`，不要启用 `-O` 或 `PYTHONOPTIMIZE`。

需要可用的 `nvidia-smi`、支持 CUDA 的 Python 环境、COCO128 图片与标签、`models/yolo11n.pt` 和 AMP 检查权重 `models/yolo26n.pt`。示例假设 PATH 中的 Python 已装好依赖。

```powershell
$python = (Get-Command python.exe -ErrorAction Stop).Source
.\src\test_vram.ps1 -Python $python -Model yolo11n -Size 640 -Batch 8 -Epochs 1
& $python -B .\src\audit_vram.py
if ($LASTEXITCODE -ne 0) { throw '审计失败，请勿使用旧汇总表' }
```

审计扫描 `experiments/vram/*/result.json`，跳过 `status` 非 `pass` 的运行，成功后重写汇总表。`Verified N runs` 包含历史实验。**确认本次 `result.json` 的 `tag` 出现在新表的 `run` 列中。**

缺少 GPU、数据或权重时，完成可做的检查并说明未验证项和原因。不要为通过检查而自动下载资产、删除历史实验或跳过断言。
