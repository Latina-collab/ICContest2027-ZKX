# ICContest2027-ZKX

第十一届集创赛[中科芯企业命题](https://univ.ciciec.com/zhongke-xin.html)备赛项目。当前公开部分用于复测 Windows 笔记本上的目标检测训练显存与吞吐量。

## RTX 5060 Laptop 8 GB 实测

采用 COCO128 的 112 张图片训练、16 张验证。六组短程微调均完成参数更新、验证和权重保存。下表仅反映本机资源消耗，正式比赛的检测精度和 CKS 量化结果需另行验证。

| 模型 | 输入 | 每批张数 | 轮数 | 整卡峰值占用 MiB | 最少空闲 MiB | 训练张/秒 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| YOLO11n | 640×640 | 8 | 1 | 3668 | 4143 | 35.8 |
| YOLO11n | 640×640 | 16 | 2 | 4896 | 2915 | 50.9 |
| YOLO11s | 640×640 | 4 | 2 | 4485 | 3326 | 27.9 |
| YOLO11s | 640×640 | 8 | 5 | 5582 | 2229 | 36.8 |
| YOLO11m | 640×640 | 4 | 3 | 5851 | 1960 | 21.9 |
| YOLO11s | 960×960 | 4 | 2 | 6340 | 1471 | 18.1 |

使用混合精度、AdamW 和内存缓存。整卡数据由 nvidia-smi 约每 150 毫秒采样，包含桌面和后台应用，短时峰值可能漏采。训练速度包含首批开销，排除初始化、验证和保存时间。

## 本地复测

1. 准备 Windows、PowerShell 7、可运行 nvidia-smi 的 NVIDIA 显卡和支持 CUDA 的 Python 环境。实测版本为 Python 3.11.9、PyTorch 2.7.0+cu128、torchvision 0.22.0+cu128、Ultralytics 8.4.98，另需 PyYAML。
2. 解压 [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) 到 data 目录，确保存在 `data/coco128/images/train2017` 和对应标签。
3. 将 [YOLO11s 权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt) 和 [混合精度检查权重](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt) 放入 `models/`。测试其他规模时另备同名权重。
4. 在仓库根目录运行以下命令。将 Python 路径换成已安装上述依赖的解释器。

```powershell
$python = (Get-Command python.exe).Source
.\src\test_vram.ps1 -Python $python -Model yolo11s -Size 640 -Batch 8 -Epochs 5
& $python .\src\audit_vram.py
```

每组测试在 `experiments/vram/` 下生成独立目录。核查脚本检查数据划分、原始权重摘要、GPU 采样、训练指标和输出权重，汇总到 `experiments/vram/summary.csv`。数据集、权重和第三方工具按各自许可获取。
