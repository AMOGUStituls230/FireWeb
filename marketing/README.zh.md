# FireWeb — 本地 AI · 纯粹速度 · 零云端

[![FireWeb Demo](promo.gif)](https://raw.githubusercontent.com/AMOGUStituls230/FireWeb/main/marketing/promo_zh.mp4)

> **含配音视频：** 🇨🇳 [中文](https://raw.githubusercontent.com/AMOGUStituls230/FireWeb/main/marketing/promo_zh.mp4) · 🇺🇸 [English](https://raw.githubusercontent.com/AMOGUStituls230/FireWeb/main/marketing/promo_en.mp4) · 🇷🇺 [Русский](https://raw.githubusercontent.com/AMOGUStituls230/FireWeb/main/marketing/promo_ru.mp4)

FireWeb 是为本地大模型打造的**手工调优 CUDA 推理引擎**。无云端、无订阅。你的 GPU，你的模型，你的速度。

## 数据（RTX 3050 8GB，Q4_K_M，ctx=4096，FP16 KV，真实对话）

![解码速度](assets/speed.png)

| 模型 | FireWeb | Ollama | llama.cpp | 对比 Ollama |
|---|---|---|---|---|
| **Qwen3-4B** | **80.0 tok/s** | 63.0 | 65.5 | **+27%** |
| **Ling-3.0-tiny (MoE)** | **220.0 tok/s** | 123.4 | 139.0 | **+78%** |

![显存占用](assets/vram.png)

同一模型下 FireWeb 比 Ollama **更省显存**（Qwen3-4B：3.3GB vs 3.6GB）——单文件 `.fwb` 格式内嵌 GPU 就绪权重、FP16 KV 缓存、UVA 嵌入流式加载。

## 为什么快（内核级优化，非配置技巧）

- **手写 PTX 内核**覆盖所有热点：Q4 GEMV、分组注意力、MLA、KDA、MoE 路由
- **Warp 私有注意力**——无块屏障、无共享内存停顿
- **融合内核**：QK-norm + RoPE + Q8 KV 写入一次启动完成
- **单一 `.fwb` 文件**——权重、slab、元数据合一，加载约 1 秒
- **`.gguf` 自动转换**——GUI 中导入任意 GGUF 即可生成 `.fwb`

## 应用

极简桌面 GUI（类似 Ollama，但底层更快）：

- **聊天模式** — 流式回复、模型选择、对话历史
- **智能体模式** — 工具调用、工作目录选择、**strict**（危险操作需确认）与 **full access** 模式
- **MCP 支持** — 接入任意 MCP 服务器，工具自动可用
- **网页搜索** — 内置 DuckDuckGo
- **高度可定制** — 主题、强调色、背景图、生成参数
- **依赖自动安装** — 首次启动自动补齐缺失的 Python 包

## 快速开始

```bash
pip install -e python
fireweb run models/Qwen3-4B-Q4_K_M.compact.fwb -p "你的问题" --engine rust --max-tokens 200
```

或从 **Releases** 下载一键 `.exe`——引擎与 GUI 已打包。

---

*口号：本地 AI · 纯粹速度 · 零云端*
