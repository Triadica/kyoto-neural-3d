# 京都神经渲染 3D Demo (`kyoto-neural-3d`)

基于 **Rust + Apple Metal GPU** 与 **本地实时单步扩散神经网络（SD-Turbo / Apple Silicon MPS）** 的混合式实时神经渲染演示项目：

* **前端（Rust + Metal，60–120 FPS）**：加载京都 3D 街区模型（内置**祇园花见小路 + 鸭川 + 八坂五重塔** LOD2 街区，同时支持通过 `--obj` 加载日本国土交通省 **Project PLATEAU 京都市开源 3D 城市模型**），实时生成传统 3D 画面、深度图（Depth）与法线/语义图（Normal/Semantic），并通过 Apple Silicon 统一内存零拷贝传给后端。
* **后端（Python 实时神经渲染服务）**：接收前端的 512×512 几何条件画面，利用单步/两步扩散模型 + **上一帧时间反馈（Temporal Feedback）**，将粗糙低模实时“重绘”为照片级雨夜霓虹、雪景町屋、黄昏樱花或浮世绘京都，并在 Metal 窗口中**左右分屏实时对比**。

## 快速开始

### 第一步：启动 Rust + Metal 京都 3D 视口
```bash
cd /Users/chenyong/ai-lectures/kyoto-neural-3d
cargo run --release
```
默认开启**左右分屏对比模式**（左：传统 Metal 3D 渲染；右：神经渲染视图）。

### 第二步：在另一个终端启动实时神经渲染服务

**选项 A：先用零下载模式（1 秒验证分屏与通道）**
```bash
cd /Users/chenyong/ai-lectures/kyoto-neural-3d
python3 neural_renderer/server.py --fast-demo
```

**选项 B：运行真实的 SD-Turbo 神经网络实时渲染（推荐在 M5 Max 上运行）**
```bash
cd /Users/chenyong/ai-lectures/kyoto-neural-3d
python3 -m venv neural_renderer/.venv
source neural_renderer/.venv/bin/activate
pip install -r neural_renderer/requirements.txt
python3 neural_renderer/server.py
```
> 首次运行会自动从 Hugging Face 下载 `stabilityai/sd-turbo` 权重，加载完成后 Rust 窗口右上角标题会自动显示实时 `AI xx.x FPS` 并立即切换到真实神经网络渲染画面。可通过 `--strength 0.48 --steps 2 --feedback 0.22` 微调细节脑补程度与帧间稳定性。

**选项 C（推荐，最快）：纯 CoreML 后端（SDXL-Turbo + ControlNet-Depth，M5 Max 上比 MPS 快约 1.5×）**

需先完成选项 B 的虚拟环境与 `pip install -r neural_renderer/requirements.txt`（含 `coremltools`），并在该环境中运行：
```bash
source neural_renderer/.venv/bin/activate
python3 neural_renderer/export_coreml.py      # 仅首次：编译 coreml_bundle
python3 neural_renderer/coreml_server.py      # 启动后需 ~3 分钟 GPU 预热，完成后才开始监听
```
* 默认**运动自适应步数**：Rust 视口在请求头中附带相机速度提示，快速移动时 1 步（响应优先），巡航 2 步，静止 3 步（细节优先）；`--no-adaptive --steps N --strength S` 可改回固定步数。
* 修改 `export_coreml.py` 中的 `STYLE_PROMPTS` 后，可用 `python3 neural_renderer/export_coreml.py --prompts-only` 在几秒内仅刷新现有 bundle 的提示词嵌入，无需重新导出模型。
* Metal 视口内部 G-Buffer 默认 1080p（`--render-height 1440` 可提高左侧传统渲染清晰度，但会占用更多 GPU、降低 AI 帧率）。

## 调试截图

无需屏幕录制权限，直接从 GPU 读回画面：运行中按 **`P`**，或定时自动截图后退出：
```bash
cargo run --release -- --capture-start 12 --capture-every 6 --capture-count 3 --capture-dir /tmp/kyoto_captures
```
每次输出 `fNNN_screen.bmp`（最终合成画面）、`fNNN_cond.bmp` / `fNNN_cond.rgbd`（送入神经网络的 RGB+Depth 条件帧）、`fNNN_ai.bmp`（最新一帧原始 AI 输出），并打印该帧的 Metal GPU 耗时。可配合 `--style 0-3`、`--view 1-4` 固定风格与视图，`--freeze-cruise T` 把巡航相机固定在第 T 秒的位置，便于前后版本逐像素对比。

## 测试

无需模型、GPU 或下载，几秒内完成（GitHub Actions 中自动运行）：
```bash
cargo test                                            # GPU 结构体布局、BVH 正确性、BMP、场景加载；有 Metal 设备时额外编译检查 shader
python3 -m unittest discover -s neural_renderer/tests # 用桩替换 coremltools，验证 CoreML 渲染流程（潜变量缩放、自适应步数、输出格式）
```

## 加载真实 Project PLATEAU 京都市开源 3D 模型

1. 前往日本国土交通省 [京都市 3D 都市模型官网](https://kyotocity-3dtoshimodel-machisaisei.hub.arcgis.com/) 或 [G空间情報センター PLATEAU 门户](https://front.geospatial.jp/plateau_portal_site/) 下载京都市的 OBJ / FBX 街区网格（可商用开源数据）。
2. 解压出任意一个街区的 `.obj` 文件，启动时传入 `--obj` 参数即可自动居中缩放并加载：
```bash
cargo run --release -- --obj /path/to/kyoto_plateau_tile.obj
```

## 快捷键与手柄控制

| 按键 / 手柄 | 功能 |
| :--- | :--- |
| **`V`** / 手柄 **○** | 切换 **左右分屏对比**（左：传统 3D 渲染 \| 右：实时神经渲染） |
| **`T`** / 手柄 **□** | 实时切换 4 种神经渲染风格：**雨夜霓虹京都 / 雪后初霁町屋 / 黄昏樱花鸭川 / 水墨浮世绘京都** |
| **`1` / `2` / `3` / `4`** / 手柄 **△** | 单独查看：`1` 传统 3D、`2` 深度图条件（Depth）、`3` 法线+语义图、`4` 纯神经渲染 |
| **`G`** / 手柄 **✕** | 切换自动巡航 / 自由飞行 |
| **`WASD` + 鼠标拖拽 + `Space/C`** | 自由飞行穿梭（`Shift` 加速，`Alt` 慢速精细移动） |
| **手柄摇杆** | 左摇杆左右 = 视角转向，左摇杆前后 = 前进后退；右摇杆左右 = 左右平移，右摇杆上下 = 俯仰 |
| **`R`** / 手柄 **Start** | 重置到鸭川与八坂塔巡航视角 |
| **`F` / `F11`** | 切换全屏（默认窗口最大化，不触发 macOS 全屏 Space） |
| **`P`** | 截图（合成画面 + 条件帧 + AI 原始输出，保存到 `--capture-dir`，默认 `/tmp/kyoto_captures`） |
