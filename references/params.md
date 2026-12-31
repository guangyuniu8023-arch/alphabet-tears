# 参数与配置说明 · alphabet-tears

## 1. JSON 输入字段（`--config-json`）

| 字段 | 类型 | 必填 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `photos` | `string[]` | 是 | 无 | 工作区相对路径数组，支持 1 张或 2 张人像照片（2 张按 `A / B / A` 三段切镜；仅 1 张时自动生成微倾特写构图作为 B 段）。 |
| `text` | `string[]` | 否 | `["forget", "bye", "coffee"]` | 3 组可改文字槽位，分别驱动 3 段镜头的落字字符池；默认纯英文（仅用户明确要求时支持中文兜底）。 |
| `eyes` | `number[] \| number[][]` | 否 | `null` | 可选眼位覆盖坐标 `[lx, ly, rx, ry]` 或 `[[lx1,ly1,rx1,ry1], [lx2,ly2,rx2,ry2]]`（支持 `0~1` 归一化或原图像素坐标）。省略时自动估计双眼位置。 |
| `focus` | `[number, number] \| number[][]` | 否 | `[[0.5,0.42],[0.5,0.42]]` | 逐图 3:4 裁切焦点归一化坐标。 |
| `audio_mode` | `"synth" \| "mute"` | 否 | `"synth"` | 音频模式：`"synth"` 使用离线纯 NumPy 合成氛围音乐盒配乐（44.1kHz 立体声转 AAC 128k）；`"mute"` 输出静音视频。 |
| `bgm_path` | `string` | 否 | `null` | 可选工作区内用户自有本地音频相对路径，传入时优先替换合成配乐。 |
| `gain` | `number` | 否 | `1.0` | 合成音频电平倍率（范围 `0.1~2.0`）。 |
| `emission` | `number` | 否 | `1.0` | 眼部字粒发射密度倍率（范围 `0.4~1.8`）。 |
| `seed` | `number` | 否 | `1901` | 确定性物理与音频随机种子。 |

## 2. 三段剪辑、眼位检测与物理机制

1. **三段 A / B / A 结构（351 帧 @ 30 fps = 11.70 秒）**：
   - **第 1 段（f0–f136，0.00–4.56s）**：照片 A 暗暖胶片调色与轻微呼吸运镜，底部预铺 32 列白色字母堆，0.79 秒后双眼起发并碰撞堆叠。
   - **第 2 段（f137–f228，4.56–7.63s）**：照片 B（或单图微倾特写）预热 0.90 秒直接流泻，眼下点缀晶蓝折射泪滴，落字穿出底边回收，局部 2.29 秒停发。
   - **第 3 段（f229–f350，7.63–11.70s）**：回到照片 A 特写缓拉，空底重新堆叠，2.30 秒后字号由 36px 缩小至 27px，眼角暖金微闪点缀。
2. **60Hz 确定性刚体物理**：每帧 2 次子步进，重力分别 `816 / 816 / 600 px/s²`，底边 `y=958` 弹性系数 `0.29`，堆叠区（`y>=575`）采用空间网格邻域碰撞。
3. **自动眼位估计**：若未传 `eyes`，先尝试可选 OpenCV Haar 人脸/人眼检测，失败时自动降级为纯 NumPy 肤色区域与对称暗眼窝定位，仍不理想时回退标准肖像眼位。

## 3. 输出规范与 stdout 状态机

- **成品视频**：`<out>/outputs/final.mp4`（720×960，30 fps，351 帧，11.700 秒，H.264 `yuv420p` + AAC 128k 立体声，`+faststart`）。
- **内部质检图**：`<out>/work/qa_keyframes.png`（2×3 六帧联系表，覆盖三段镜头的起承转合，仅限私下核验，严禁发布）。
- **stdout JSON**：返回 `status`、`artifact`、`qa.keyframes_relative_path`、`metadata.eyes_canvas`、`checks`、`visual_review: "not_performed"`。

## 4. 常见错误码与单次修正建议

| 错误码 | 原因 | 修正方向 |
| :--- | :--- | :--- |
| `FILE_NOT_FOUND` | 人像或自定义音频路径不存在 | 核对沙箱工作区内的相对路径。 |
| `INVALID_PHOTO` | 图片文件损坏或格式不受支持 | 确认原图为常规 JPG/PNG/WebP。 |
| `FFMPEG_NOT_FOUND` | 环境缺少 `ffmpeg` | 停止并如实说明，不联网安装。 |

## 5. 随包字体与离线许可

- `assets/fonts/Inter-SemiBold.ttf`（SIL Open Font License 1.1）
- `assets/fonts/ZCOOLKuaiLe-Regular.ttf`（SIL Open Font License 1.1，仅在用户明确指定中文文案时的字形兜底）
- `assets/fonts/OFL.txt`（完整许可正文）
