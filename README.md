<div align="center">

<img src="wavetype-banner.svg" alt="WaveType — Speak. Type. Flow." width="100%" /><img src="wavetype-logo.svg" width="112" height="112" alt="WaveType 正式翡翠青 Logo" />



# WaveType · 本地 AI 语音输入法

**让声音直接成为文字。让 iPhone 成为 Windows 的无线麦克风。**

![Windows](https://img.shields.io/badge/Windows-10%20%2F%2011-33454F?style=flat-square) ![Rust](https://img.shields.io/badge/Native%20UI-Rust-33454F?style=flat-square) ![Local AI](https://img.shields.io/badge/AI-Local%20First-16866E?style=flat-square) ![Development](https://img.shields.io/badge/Development-v0.7.1-16866E?style=flat-square)

[功能设计](#产品设计) · [快速开始](#快速开始当前公开版) · [手机连接](#连接-iphone) · [配置说明](./使用说明.md) · [版本发布](https://github.com/walker1911/wave-type/releases)

</div>

> [!IMPORTANT]
> **Voice Inbox 已更名为 WaveType。** 项目已经从局域网语音接收器演进为原生 Windows AI 语音输入法。v0.7.1 是当前本地开发版本；GitHub 现有公开源码仍为早期 Python 网页版，完整 Rust 桌面端与新版安装包尚未同步发布。下文明确区分两者，请勿将当前源码视为 v0.7.1 的完整安装包。

## 产品设计

WaveType 不替换 Windows 的默认键盘输入法。它使用独立的桌面浮窗接收手机语音、实时听写、同步校译，结束后将定稿送到原本的光标位置。你可以继续用熟悉的键盘输入法无缝修改。

### 一个完整的语音输入闭环

| | 能力 | 体验 |
|:---:|---|---|
| ↓ | **无线收音** | iPhone 通过 MicYou 经可信局域网传输音频，电脑保存原始录音。 |
| ≋ | **流式听写** | 边说边显示中文与英文，无须等整段录音结束。 |
| ✦ | **同步 AI 校译** | 识别与校译分开工作，优先处理已经稳定的前文，减少结束时的等待。 |
| ▌ | **光标输入** | 定稿自动进入当前输入位置，不抢占默认键盘输入法。 |
| ◷ | **可编辑历史** | 回听语音、编辑转写、保存修改、选择性删除记录。 |
| ◇ | **原生浮窗** | 暗色设计、自适应文本区域、区分听写与完成校译状态。 |

这些能力描述的是本地桌面版本与产品设计；当前公开的网页版本主要负责音频接收、回放、转写和逐词校对。

## 音频与文字如何流动

```mermaid
flowchart TD
    A["iPhone · MicYou"] -->|"局域网 PCM"| B["电脑接收与 WAV 保存"]
    B --> C["流式 ASR · 语音识别"]
    C --> D["AI 校译 · 稳定前文"]
    C --> E["实时文本与校译状态"]
    D --> E
    D --> F["定稿 · 光标输入"]
    B --> G["录音与转写历史"]
    F --> G
```

WaveType 的原则是将 **音频传输、语音识别、文字校译、桌面输入** 分层。这样可以独立优化每一环，不把全部延迟留到录音结束才处理。

| 阶段 | 负责的工作 | 不负责的工作 |
|---|---|---|
| 音频接收 | 传输、采样率与声道、原始 WAV | 修改文字 |
| ASR | 将语音识别成文字 | 改写表达意图 |
| AI 校译 | 上下文纠错、专名、语气词与标点 | 替用户重写观点 |
| 桌面输入 | 将稳定文本写入原焦点、保留编辑能力 | 替代系统键盘输入法 |

## 快速开始（当前公开版）

<details open>
<summary><b>01 · 电脑安装与启动</b></summary>

1. 安装 Python 3.10 或更新版本，下载或克隆本仓库。
2. Windows 双击 `Start-Voice-Inbox.cmd`（macOS 可在项目目录运行 `python3 -B inbox.py`）。
3. 打开 [本地收件箱](http://127.0.0.1:8765/)，点击「连接设置」查看电脑的局域网 IP。

当前公开版录音接收、保存、网页回放仅依赖 Python 标准库；AI 模型及推理环境需单独配置。详见 [配置与故障排查](./使用说明.md)。

</details>

### 连接 iPhone

1. 在 iPhone 安装 [MicYou iOS](https://github.com/MicYou-Dev/MicYou-iOS)，也可通过 [TestFlight 邀请](https://testflight.apple.com/join/8a2SKxkR) 查看当前测试名额。
2. 允许 MicYou 访问麦克风与本地网络，并确保手机与电脑处于同一可信局域网。
3. 在 MicYou 中选择 Wi-Fi 手动连接；目标填写电脑的局域网 IP，TCP 端口为 **8554**，音频选 **16 位 PCM**。根据客户端版本，连接或按住说话开始传输。
4. 说完后结束/断开录音；在当前公开版电脑网页中回放 WAV，确认连接成功。桌面开发版则在完成校译后自动尝试写入原光标。

> [!TIP]
> 手机不能填写电脑网页地址中的 127.0.0.1；该地址只指向手机自身。请使用电脑「连接设置」显示的实际局域网 IP。

### 中文听写与文字校对

当前公开版支持在「识别设置」配置本地模型；在「关键词与专名」中加入人名、产品名或专业术语，必要时填写口述背景。点开录音的「校对」后，可以按词回听、手动修改，或采用 AI 的上下文修正建议；仍能查看原始识别稿。

模型来源、环境变量、保存目录与部署步骤均见 [完整使用说明](./使用说明.md)。

## 版本与下载

| 版本 | 状态 |
|---|---|
| **v0.7.1** | 本地开发版；Rust 桌面 UI、流式管线与光标输入。完整发布包待同步。 |
| **main · 早期源码** | 当前可从 GitHub 下载，按上面的 Python 网页版方式启动。 |

[查看 Releases](https://github.com/walker1911/wave-type/releases) · [提交问题或建议](https://github.com/walker1911/wave-type/issues)

## 给开发者与 AI Agent

- 当前远端入口：`inbox.py`；启动脚本：`Start-Voice-Inbox.cmd`。
- 音频协议与持久化：`voice_wire.py`、`voice_store.py`。
- ASR 管线：`voice_asr.py`、`asr_stream.py`、`asr_final.py`、`asr_fallback.py`。
- 分词、时间对齐与校对：`word_align.py`、`word_correct.py`、`word_tools.py`。
- UI：`inbox.html`、`word_ui.js`、`asr_settings.js`。
- 面向桌面版的后续演进：保持原生 Rust UI、ASR 与校译独立并行、可测试接口、版本一致性、真实焦点写入，以及从最后一帧音频到最终文本的完整性。

录音按手机真实采样率与声道保存 WAV；公开版支持 16、44.1、48 kHz 单/双声道。网页默认本机访问，手机接收协议没有配对密码，请仅在可信局域网使用。不要直接向互联网暴露接收端口；敏感录音使用前请检查模型配置。

---

<div align="center">

**WaveType** · Speak. Type. Flow.

让语音成为自然的输入方式，而不是额外的工作流程。

</div>
