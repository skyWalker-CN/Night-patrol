# 夜间巡检目标检测系统

基于 Ultralytics YOLO 的夜间安全巡检系统，支持人员闯入检测和热成像高温物体检测。

## 项目简介

夜间巡检系统是一个专为夜间安全监控设计的 AI 检测系统。通过目标检测算法实时识别闯入人员，同时支持热成像相机检测可疑高温物体，为夜间安防提供自动化监测能力。

## 功能特性

- 人员闯入检测（基于自定义 YOLO 模型）
- 热成像高温物体检测（支持真实相机/模拟模式）
- WebSocket 实时视频流推送
- 检测告警数据自动保存
- 底部状态栏实时显示系统状态
- 支持摄像头和视频文件输入
- 支持无头模式（无窗口运行）

## 项目结构

```
night_detect/
├── night_patrol.py         # 夜间巡检系统主程序
├── test3.py                # 养鸡场检测系统（参考）
├── models/                 # YOLO 模型文件
│   ├── person_best.pt      # 人员检测模型（需自备）
│   └── ...
├── videos/                 # 测试视频文件
│   └── ...
└── night_patrol_data/      # 检测数据输出目录（自动生成）
    ├── alert_*.txt         # 告警记录
    └── alert_*/            # 告警截图（raw.jpg, inference.jpg）
```

## 环境要求

- Python 3.8+
- CUDA (可选，推荐使用 GPU 加速)

## 依赖安装

```powershell
pip install ultralytics opencv-python pillow websocket-client
```

## 使用方法

### 1. 人员闯入检测（基础测试）

使用视频文件测试：

```powershell
python night_patrol.py --person-model models/person_best.pt --video-path videos/test.mp4
```

使用摄像头：

```powershell
python night_patrol.py --person-model models/person_best.pt
```

### 2. 热成像高温检测

开启模拟热成像检测（无需真实热成像相机）：

```powershell
python night_patrol.py --person-model models/person_best.pt --enable-thermal --simulate-thermal
```

开启真实热成像检测（需接入热成像相机）：

```powershell
python night_patrol.py --person-model models/person_best.pt --enable-thermal
```

### 3. WebSocket 实时推流

```powershell
python night_patrol.py --person-model models/person_best.pt --server-url ws://your-server:8080/path
```

## 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--person-model` | 人员检测模型路径 | `models/person_best.pt` |
| `--person-conf` | 人员检测置信度阈值 | `0.5` |
| `--enable-thermal` | 开启热成像高温物体检测 | `False` |
| `--simulate-thermal` | 模拟热成像数据（测试用） | `False` |
| `--video-path` | 视频文件路径 | `None`（使用摄像头） |
| `--video-loop` | 视频循环播放 | `False` |
| `--no-display` | 不显示窗口（无头模式） | `False` |
| `--server-url` | WebSocket 服务器地址 | `None` |

## 快捷键

| 按键 | 功能 |
|------|------|
| `q` | 退出程序 |
| `s` | 手动截图 |
| `t` | 切换热成像检测开关 |

## 告警数据

系统检测到异常时，会自动保存数据到 `night_patrol_data/` 目录：

- `alert_YYYYMMDD_HHMMSS.txt` — 告警时间、类型记录
- `alert_YYYYMMDD_HHMMSS/raw.jpg` — 原始画面截图
- `alert_YYYYMMDD_HHMMSS/inference.jpg` — 检测标注截图

## WebSocket 协议

系统支持两种类型的 WebSocket 数据推送：

### 实时视频流

```json
{
    "type": "realvideo",
    "timestamp": "2024-01-01 12:00:00",
    "image_base64": "base64编码的图片数据"
}
```

### 夜间告警

```json
{
    "type": "nightAlert",
    "alert_type": "person,thermal",
    "timestamp": "2024-01-01 12:00:00",
    "person_count": "1",
    "thermal_count": "0",
    "image_raw_base64": "base64原始图片",
    "image_inf_base64": "base64推理图片"
}
```

## 技术细节

### 人员检测

使用自定义训练的 YOLO 模型检测人员，支持自定义模型路径和置信度阈值。

### 热成像检测

当前热成像检测分为两种模式：

- **模拟模式** (`--simulate-thermal`)：使用自适应阈值和轮廓检测算法模拟高温区域检测，用于测试热成像 UI 和告警逻辑
- **真实模式** (`--enable-thermal`)：预留热成像相机接口，`detect_thermal_anomalies()` 方法中可通过注释标记的 TODO 位置接入真实热成像相机 SDK

### 告警防抖

系统内置 3 秒告警冷却时间，避免同一目标连续触发告警。

## 后续开发计划

- 接入真实热成像相机 SDK
- 添加多模型并行推理优化
- 支持自定义告警规则（区域过滤、时间段过滤）
- 添加 Web 管理界面

## 许可证

本项目仅供学习和内部使用。
