

### 航拍-超大规模无人机视角极微小人员检测数据集信息表
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/62b264b462a1407ea6979e151cb1440c.png)

| 属性 | 详细信息 |
| :--- | :--- |
| **数据集名称** | 超大规模无人机视角极微小人员检测数据集 |
| **图像总数** | 33,598 张（视频帧截取） |
| **文件大小** | 10 GB |
| **标注格式** | YOLO, VOC, COCO |
| **图像尺寸** | 1080 * 1920 |
| **类别数量** | 1 类 |
| **数据集划分** | **训练集**: 24,600 张**验证集**: 8,784 张**测试集**: 214 张 |
| **类别详情** | **类别名称**: person**图像数**: 33,598**标注数**: 4,863,986**备注**: 单个目标只有 10*10 像素 |

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/36875906780940feaa328569cc797f68.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/64f8e2681f8b4c3096480e1a2fcd3ad7.png)
训练这个无人机视角下的微小人员检测数据集，推荐使用 **YOLOv8** 框架。

YOLOv8 在检测小目标方面表现优异，且代码库（Ultralytics）非常易于上手和修改。

以下是完整的训练代码和配置步骤。

### 1. 环境准备

首先，你需要安装 PyTorch 和 Ultralytics 库。请在你的 Python 环境中运行以下命令：

```bash
# 安装 PyTorch (请根据你的 CUDA 版本选择，以下是 CUDA 11.8 的示例)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装 Ultralytics (YOLOv8)
pip install ultralytics
```

### 2. 数据集目录结构

假设你已经解压了数据集，请确保你的文件夹结构如下所示。你需要创建一个 `.yaml` 配置文件来告诉模型数据在哪里。

**目录结构示例：**

```text
drone_dataset/
├── images/
│   ├── train/  (存放24600张训练图)
│   ├── val/    (存放8784张验证图)
│   └── test/   (存放214张测试图)
├── labels/
│   ├── train/  (存放对应的txt标注文件)
│   ├── val/
│   └── test/
└── dataset.yaml  <-- 我们需要创建这个文件
```

**创建 `dataset.yaml` 文件：**

在你的 `drone_dataset` 根目录下创建一个名为 `dataset.yaml` 的文件，内容如下：

```yaml
# dataset.yaml

# 数据集根路径（根据你的实际路径修改，建议使用绝对路径）
path: ./drone_dataset

# 训练、验证、测试集的图片文件夹路径
train: images/train
val: images/val
test: images/test

# 类别数量
nc: 1

# 类别名称
names: ['person']
```

### 3. 训练代码

针对“10x10像素”的微小目标，标准的 YOLO 设置可能不够用。我在下面的代码中加入了一些**针对小目标的优化参数**：
- **`imgsz`**: 保持原始的高分辨率（如果显存允许），或者至少 640。
- **`close_mosaic`**: 最后几个 epoch 关闭马赛克增强，这有助于提高小目标的收敛精度。
- **`scale`**: 增加缩放增强，模拟不同距离的无人机视角。

**Python 训练脚本 (`train.py`):**

```python
from ultralytics import YOLO

def train_drone_model():
    # 1. 加载预训练模型
    # 建议使用 YOLOv8n (nano) 或 YOLOv8s (small)，因为目标很小，模型太深可能难以收敛
    # 如果显存充足，建议用 'yolov8m.pt' 或 'yolov8l.pt' 以获得更好的特征提取能力
    model = YOLO('yolov8n.pt')  # 也可以下载 yolov8s.pt, yolov8m.pt

    # 2. 开始训练
    results = model.train(
        data='drone_dataset/dataset.yaml',  # 指向刚才创建的yaml文件
        epochs=100,                         # 训练轮数
        imgsz=640,                          # 输入图像尺寸 (1080p太大，640或1280比较合适)
        batch=16,                           # 批大小，根据显存调整 (-1为自动)
        name='drone_person_v8',             # 实验名称，结果保存在 runs/detect/ 下
        patience=20,                        # 多少个epoch没有提升就早停
        device=0,                           # 使用GPU 0，如果有多个GPU可用 device=[0, 1]
        
        # --- 针对微小目标的关键优化参数 ---
        close_mosaic=10,                    # 最后10个epoch关闭Mosaic增强，对小目标检测至关重要
        hsv_h=0.015,                        # 图像HSV通道色相增强
        hsv_s=0.7,                          # 图像HSV通道饱和度增强
        hsv_v=0.4,                          # 图像HSV通道明度增强
        degrees=0.0,                        # 旋转角度 (无人机通常是俯视，大角度旋转可能不适用，视情况而定)
        translate=0.1,                      # 平移变换
        scale=0.5,                          # 缩放增强 (非常重要，模拟远近变化)
        shear=0.0,                          # 错切变换
        flipud=0.5,                         # 上下翻转概率 (俯视图中上下翻转通常不影响语义)
        fliplr=0.5,                         # 左右翻转概率
        mosaic=1.0,                         # 马赛克增强比例 (增加小目标密度)
        mixup=0.1,                          # MixUp增强
    )

if __name__ == '__main__':
    train_drone_model()
```

### 4. 针对该数据集的特别建议

由于你提到的数据集具有**极高密度（平均每张图144个目标）**且**目标极小**，如果上述标准代码效果不佳，可以尝试以下进阶调整：

1. **增大输入尺寸 (`imgsz`)**：
   - 如果显存允许（例如你有 24GB+ 显存），尝试将 `imgsz` 设置为 **1280**。因为目标只有 10x10 像素，在 640x640 的输入下，特征可能会丢失太多。
   - 代码修改：`imgsz=1280, batch=4` (batch需相应减小)。

2. **调整 Anchor 或 检测头**：
   - YOLOv8 是 Anchor-free 的，这本身对小目标有利。
   - 如果漏检严重，可以尝试使用 **YOLOv8-P2** 结构（增加一个更高分辨率的检测层，专门检测微小目标）。这需要修改模型配置文件（`.yaml`），稍微复杂一些。

3. **验证与测试**：
   训练完成后，使用以下代码在测试集上评估模型：

```python
from ultralytics import YOLO

# 加载训练好的最佳模型
model = YOLO('runs/detect/drone_person_v8/weights/best.pt')

# 在验证集上评估
metrics = model.val()
print(metrics.box.map)  # 打印 mAP@0.5

# 对单张图片进行推理测试
results = model('drone_dataset/images/test/xxx.jpg')
results[0].show()  # 显示结果
```

将这段代码保存为 `.py` 文件并运行，即可开始训练你的无人机小目标检测模型。
