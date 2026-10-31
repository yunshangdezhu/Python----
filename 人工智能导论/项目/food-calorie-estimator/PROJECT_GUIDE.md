# 项目结构详解 — food-calorie-estimator

本文档逐模块解释项目中每个文件/目录的作用，帮助快速理解整个系统。
---

## 整体架构

```
图片输入 → 预处理 → EfficientNet-B0 分类 → 营养库查询 → 结果展示
                           份量估算（HSV 面积法）
                           Grad-CAM 热力图）

---

## 目录：`configs/` — 配置文件

| 文件 | 作用 |
|------|------|
| `classes.txt` | 64 个食物类别的英文名，每行一个，**顺序固定**（索引 = 模型输出类别 ID）。修改此文件后需重新训练。|
| `nutrition_db.json` | 营养数据库。每个类别包含：中文名、每 100g 的热量、蛋白/脂肪/碳水、典型份量克数与描述、健康建议、数据来源。由 `src/nutrition.py` 加载。|
| `train_config.yaml` | 训练超参数：随机种子、batch_size、学习率、epoch 数、模型名、冻结策略、每类采样上限等。|

---

## 目录：`src/` — 核心源码

### `labels.py` — 类别定义
- `CLASSES`?4 个英文类别的有序列表（index ?模型输出：- `EN2ZH`：英文→中文字典
- `ZH2EN`：中文→英文字典
- `NUM_CLASSES`：类别数（当?64?
### `utils.py` — 通用工具
- `set_seed(seed)`：设置全局随机种子（Python / NumPy / PyTorch），保证可复； `get_device()`：自动选择 CUDA GPU ?CPU
- `build_train_transform()`：训练数据增强（Resize→RandomResizedCrop→翻转→色彩抖动→归一化）
- `build_eval_transform()`：推理预处理（Resize→CenterCrop→归一化），与训练的归一化参数一致- `save_json()` / `load_json()`：JSON 读写
- `load_image_rgb()`：统一的图片加载接口（支持路径/ndarray/PIL； 各目录路径常量（`DATA_DIR`、`MODELS_DIR` 等）

### `download_data.py` — 数据下载
- 通过 `torchvision.datasets.Food101` 自动下载 Food-101（~5GB）到 `data/raw/`
- 已存在则跳过
- 网络失败时输出手动下载链接- `--quick` 标记后续使用子集

### `preprocess.py` — 数据预处； 解析 Food-101 ?`meta/train.txt` ?`meta/test.txt`，只保留 64 ； 按类采样：`--quick` 每类 300/100，完整模?750/250
- 输出 `data/processed/train_samples.txt` / `test_samples.txt`（路、标签索引； 保存 `outputs/data_stats.json`（每类数量统计）
- 保存 `outputs/sample_train.png`（样本网格图。- 校验：每类至少1 张训练测试图，否则报错

### `dataset.py` — PyTorch Dataset
- `FoodSubsetDataset`：自定义 Dataset，读?(图片路径, 标签索引) 列表
- 返回 `(image_tensor, label_index)`
- 支持 `transform` 参数（训练推理用不同变换）
- 支持 `max_per_class` 参数（每类采样上限）

### `model.py` — 模型构建
- `build_model(num_classes, model_name, freeze_until)`?  - 默认 EfficientNet-B0（ImageNet 预训练）
  - 替换分类头为 20/64 ?  - 支持 `mobilenet_v3_large` 备； `freeze_backbone()`：冻结所有参数，只训练分类头
- `unfreeze_last_blocks(n)`：解冻最?n 个特征块用于微调

### `train.py` — 训练入口
- 读取 `train_config.yaml`
- **两阶段训：**：  1. 冻结主干 ?训练分类头（`epochs_head` ?epoch?  2. 解冻最后 2 个 block ?微调（`epochs_finetune` ?epoch； ?epoch 打印 loss / val_acc / lr / 耗时
- 早停：val_acc 连续 3 epoch 不升则停； 保存 `models/best_model.pth`（最佳模型）
- 保存 `outputs/training_curve.png`（loss + acc 曲线； 保存 `outputs/train_log.json`（训练日志）
- 支持 `--quick` / `--epochs` / `--seed`

### `evaluate.py` — 模型评估
- 加载 `best_model.pth`
- 在测试集上计算：
  - Top-1 准确率、Top-3 准确率  - 每类准确率  - 混淆矩阵
- 输出：  - `outputs/eval_report.json`（汇总报告）
  - `outputs/confusion_matrix.png`（混淆矩阵图。  - `outputs/classification_report.json`（sklearn 分类报告。
### `predict.py` — 推理 API
- `preload_model()`：预加载模型（避免首次请求慢； `predict_topk(image, k)`：返?Top-k (中文件 置信度 列表
- `predict_and_estimate(image, serving_g)`：分?+ 营养估算，返回完整字； 低置信度阈值：Top-1 < 0.5 时标?`low_confidence=True`
- 预处理与训练时的 eval transform 完全一致
### `nutrition.py` — 营养估算
- `load_nutrition_db()`：加载并校验 `nutrition_db.json`，缺字段/数值为负时报错
- `get_food_info(en_name)`：按英文名查营养条目
- `estimate_calories(en_name, serving_g)`：按份量克数计算总热量和三大营养素  - `serving_g=None` 时用典型份量
  - `serving_g <= 0` ?`ValueError`
  - 未知类别?`KeyError`

### `gradcam.py` — 可视?+ 份量估算
- `generate_gradcam(image)`：生?Grad-CAM 热力。  - 优先?`pytorch-grad-cam` ?  - 不可用时用纯 PyTorch 实现（full backward hook?  - 输出 `outputs/gradcam.png`
- `estimate_portion_from_image(image)`?  - HSV 色彩空间分割"食物区域"
  - 计算面积占比，映射为克数估算
  - 返回 (估算克数, 面积占比)

---

## 目录：`tests/` — 单元测试

| 文件 | 测试内容 |
|------|---------|
| `test_labels.py` | 类别数量正确、中英映射完整且可。|
| `test_nutrition.py` | 64 类字段齐全、数值为正、份量估算计算正确、异常输入报。|
| `test_dataset.py` | Dataset 返回形状 (3,224,224)、dtype float32、标签在合法范围 |
| `test_predict.py` | 随机图跑 predict 返回 3 项、predict_and_estimate 结构完整 |

运行：`pytest -q`

---

## 目录：`scripts/` — 辅助脚本

| 脚本 | 作用 |
|------|------|
| `setup_cuda_env.py` | 自动检?GPU、安?CUDA ?PyTorch、保存环境信。|
| `validate_nutrition_db.py` | 校验营养库与 classes.txt 一致性、字段完整性、数值合法性。失败时退出码非零。|
| `benchmark_inference.py` | 测试推理延迟（mean/P50/P95），输出 `outputs/inference_benchmark.json` |

---

## `app.py` — Gradio 界面

- **瑞士国际主义设计风格**：几何网格背景、黑色粗边框、无渐变无圆角、高对比例- 左栏：图片上?+ 操作说明
- 右栏：识别结?+ 营养分析 + Grad-CAM
- 功能。  - 上传图片 ?点击识别
  - 自动估算份量
  - Top-3 进度。+ 置信度  - 宏量营养素表。+ 供能比例  - 日摄入环 + 运动等价
  - 健康建议
  - 低置信度警告
- 启动时预加载模型，首次请求不卡顿

---

## 目录：`data/` — 数据（不入库。
| 子目。| 内容 |
|--------|------|
| `raw/food-101/` | Food-101 原始数据（images/ + meta/?|
| `processed/` | 采样后的样本列表 + 类别文件 |

---

## 目录：`models/` — 模型权重

| 文件 | 内容 |
|------|------|
| `best_model.pth` | 训练最佳模型（state_dict + 元信息） |

---

## 目录：`outputs/` — 输出产物

| 文件 | 来源 |
|------|------|
| `data_stats.json` | preprocess：每类样本数统计 |
| `sample_train.png` | preprocess：训练样本网格图 |
| `training_curve.png` | train：loss + accuracy 曲线 |
| `train_log.json` | train：每 epoch 详细日志 |
| `eval_report.json` | evaluate：测试准确率 / Top-3 / 每类准确率|
| `confusion_matrix.png` | evaluate：混淆矩阵热。|
| `classification_report.json` | evaluate：precision/recall/f1 |
| `inference_benchmark.json` | benchmark：推理延迟统。|
| `gradcam.png` | predict：最新一张图。Grad-CAM |
| `env_info.json` | setup_cuda_env：环境信。|

---

## 数据：
```
Food-101 原始数据 (data/raw/)
        ? preprocess.py
采样后的样本列表 (data/processed/*.txt)
        ? dataset.py + train.py
训练好的模型 (models/best_model.pth)
        ? predict.py
预测结果 + 营养估算
        ? app.py
Gradio 界面展示
```

---

## 关键设计决策

1. **迁移学习**：不从头训练，用 ImageNet 预训练的 EfficientNet-B0 做特征提取器
2. **两阶段训：**：先训分类头（稳定），再微调最后几层（提升准确率）
3. **预处理一致：**：训练和推理用相同的归一化参数（ImageNet mean/std?4. **份量估算**：用 HSV 色彩空间的启发式方法（非深度学习），轻量快?5. **本地推理**：不依赖任何云服务，保护隐私

