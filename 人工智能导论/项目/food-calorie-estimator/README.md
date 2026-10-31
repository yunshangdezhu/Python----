# 食物识别与卡路里预估（food-calorie-estimator）
基于 **EfficientNet-B0 迁移学习** 的本地食物图像识别与热量估算应用。上传一张食物图片，系统识别 Top-3 中文类别与置信度，自动估算份量，并结合营养数据库给出卡路里与三大营养素。
---

## 功能特性
- 图片上传与预览；
- Top-3 中文类别 + 置信度；
- 自动估算食物份量（基于图像面积）
- 每 100g 卡路里、蛋白质、脂肪、碳水；
- 按份量估算总热量与三大营养素；
- 宏量营养供能比例；
- 每日摄入百分比与运动等价
- 低置信度提示
- 健康建议
- Grad-CAM 热力图（可视化模型关注区域）
- 全部推理本地完成，保护隐私。
---

## 目录结构

```text
food-calorie-estimator/
  data/
    raw/                  # Food-101 原始数据
    processed/            # 64 类子集索。  models/
    best_model.pth        # 训练好的模型。4 类）
  outputs/                # 评估报告、曲线、热力图、benchmark
  configs/
    classes.txt           # 64 类英文名
    nutrition_db.json     # 营养数据库（64 类）
    train_config.yaml     # 训练超参数  scripts/
    setup_cuda_env.py     # CUDA 环境自动配置
    validate_nutrition_db.py  # 营养库校。    benchmark_inference.py    # 推理延迟测试
  src/
    labels.py             # 中英类别映射
    utils.py              # 种子、设备、图像变换、IO
    download_data.py      # Food-101 下载
    preprocess.py         # 64 类子集构建与统计
    dataset.py            # 自定义 Dataset
    model.py              # EfficientNet-B0 / MobileNetV3
    train.py              # 两阶段迁移学习训练    evaluate.py           # 测试集评。    predict.py            # 推理 API
    nutrition.py          # 营养库加载与热量估算
    gradcam.py            # Grad-CAM + 份量估算
  tests/
    test_labels.py        # 类别映射测试
    test_nutrition.py     # 营养库测试    test_dataset.py       # 数据集测试    test_predict.py       # 推理测试
  app.py                  # Gradio 界面
  requirements.txt
  README.md
  MODEL_CARD.md
  PROJECT_GUIDE.md        # 项目结构详解
  .gitignore
```

---

## 安装依赖

```bash
pip install -r requirements.txt

# CUDA 12.8（RTX 50xx 系列） install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# CUDA 12.1（RTX 30/40 系列） install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

或运行自动配置：

```bash
python scripts/setup_cuda_env.py
```

验证 GPU：
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 下载数据

```bash
python src/download_data.py
```

数据下载至 `data/raw/food-101/`。手动下载备用链接：
- http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz

---

## 预处。
```bash
# quick（每类300 训练 / 100 测测试python src/preprocess.py --quick

# 完整（每类最多 750 训练 / 250 测试）python src/preprocess.py
```

---

## 训练

```bash
# quick 快速训练python src/train.py --quick --epochs 3

# 完整训练
python src/train.py --epochs 10
```

输出：`models/best_model.pth`、`outputs/training_curve.png`、`outputs/train_log.json`

---

## 评估

```bash
python src/evaluate.py --mode full
```

输出：`outputs/eval_report.json`、`outputs/confusion_matrix.png`、`outputs/classification_report.json`

**当前指标（64 类）**：测试准确率 **76.3%**，Top-3 准确率**90.1%**

---

## 测试

```bash
pytest -q
```

---

## 运行应用

```bash
python app.py
```

浏览器打开 http://127.0.0.1:7860

---

## 性能

| 操作 | 耗时（GPU）|
|------|-----------|
| 推理 | ~30ms |
| 份量估算 | ~3ms |
| 完整流程（含 Grad-CAM?| ~290ms |

---

## 营养数据来源与免责声。
营养数据参：***USDA FoodData Central** 公开数据整理，为近似值。
**不构成医疗或营养建议：** 不用于诊断、治疗或专业饮食指导。
---

## 隐私说明

- 所有推理在本地完成
- 不上传用户图片到任何服务； 营养数据库随项目打包

---

## 常见问题

**Q: 提示模型不存在？**  
A: 先运?`python src/train.py --epochs 10` 训练模型。
**Q: 训练很慢：**  
A: 使用 `--quick` 减少数据量；确认 GPU 已启用。
**Q: 显存不足：**  
A: 减小 `configs/train_config.yaml` 中的 `batch_size`?
---

## MATLAB 说明

本项目未使用 MATLAB。Python + PyTorch 为完整实现，入口?`app.py`（推理）?`src/train.py`（训练）。
