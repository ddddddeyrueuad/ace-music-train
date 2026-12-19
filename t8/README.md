# ACE Music V1 Flash for ComfyUI

**简体中文** · [English](README.en.md)　|　[模型下载](https://huggingface.co/t8star/ACE-Music-V1-Flash-Comfy) · [工作流](examples) · [使用手册](GUIDE.zh-CN.md)

通过 31 个原生 ComfyUI 节点使用 [ACE Music](https://acemusic.ai) v1 Flash。用文字和歌词生成歌曲，编辑 ABC 乐谱，或从已有录音转谱改编。26 组示例工作流覆盖生成、试听、暂停续作、局部重做、导出和 LoRA 微调。

![ComfyUI 中文演唱工作流](samples/ComfyUI.png)

[试听钢琴三重奏 · 6 秒](samples/piano-trio.flac) · [Bossa Nova 改编 · 8 秒](samples/bossa-cover.flac) · [流式生成 · 65 秒](samples/stream.mp3)

## 安装

1. 在 ComfyUI Manager 中搜索 `ace-music-v1-flash-t8`，核对发布者 `t8star`。也可在 `ComfyUI/custom_nodes` 中手动安装。

```bash
git clone https://github.com/T8mars/Comfyui-ACE-Music-V1-Flash-T8.git ace-music-v1-flash-t8
```

2. 在节点目录使用 **ComfyUI 自己的 Python**。手动安装时运行第一行，缺少权重时运行第二行。已有模型可放在 `ComfyUI/models/ace_music_v1_flash/`，或将 `AMF_MODELS` 指向含 `config.json`、`dit/`、`decoder/` 和语言模型的目录。

```bash
python -m pip install -r requirements.txt
python setup.py --download --precision bf16 --verify
```

3. 重启 ComfyUI，运行 [11 环境检查](examples/11-diagnostics.json)。核对 `installed`、`model.ready` 和 `in_process`。打开 [01 快速生成](examples/01-quick-start.json) 输入风格与歌词，纯器乐留空歌词。

### 主进程推理与显存

「加载模型」的运行配置选 **`comfy`**，或直接打开 [12 低显存工作流](examples/12-staged-low-memory.json)。生成使用 ComfyUI 当前进程、PyTorch 和模型管理器。宿主启用动态显存时跟随宿主，旧版使用常规 ModelPatcher。加载后可在环境检查的 `model_management` 中核对实际设备和 `dynamic`。

- `auto` 优先使用兼容的宿主。需要支持 Qwen3.5 的 Transformers。插件不会自动替换 Torch、CUDA、NumPy 或 Transformers。宿主依赖不兼容时，已有独立环境可继续使用。明确选 `comfy` 时音乐生成始终在主进程执行。
- 主进程支持 [BF16、INT8、INT4 权重](https://huggingface.co/t8star/ACE-Music-V1-Flash-Comfy)。语言模型的 INT4、INT8 投影保留压缩权重，兼容设备使用 PyTorch 低位内核，其他设备按小块计算。加载后查看 `model_management.lm_compute` 和 `packed_kernels`。
- **可选转谱**　在 ComfyUI 的 Python 中准备与 Torch 兼容的 torchaudio，运行 `python -m pip install mir_eval pretty_midi mido` 和 `python setup.py --transcription-host`。SheetSage2 在主进程用 CPU 转谱，复用现有模型。[配置与授权说明](GUIDE.zh-CN.md#host-transcription)

## 常用工作流

| 目标 | 示例 |
| --- | --- |
| 中文演唱与批量生成 | [17 中文演唱](examples/17-chinese-vocal.json) · [06 中文批量](examples/06-batch-chinese.json) |
| 编辑和预览乐谱 | [04 编辑 ABC](examples/04-edit-abc.json) · [15 乐谱试听](examples/15-sheet-and-audio.json) |
| 从参考音频改编 | [05 转谱与改编](examples/05-transcribe-cover.json)，需安装上方可选转谱组件 |
| 分段创作 | [07 恢复](examples/07-resume.json) · [08 从时间或小节重做](examples/08-retake.json) · [14 等待与导出](examples/14-wait-and-export.json) |

[API 工作流](examples/api) · [验证记录](VALIDATION.md) · [问题反馈](https://github.com/T8mars/Comfyui-ACE-Music-V1-Flash-T8/issues)

## 加载 ACE LoRA

1. 把 ACE Flash 的 `.safetensors` 权重放进 `ComfyUI/models/loras/ACE-Music/`，可改名或按专辑建子目录。也能从其他已注册的 `loras` 目录读取。刷新 ComfyUI 的模型列表。
2. 用 [19 单 LoRA](examples/19-apply-lora.json) 选择文件，或打开 [26 双 LoRA](examples/26-lora-files.json) 分别选择 Music / ABC 和 DiT。只用一路时，另一路选 `(none)`。设强度为 0 可对比基座。
3. 将「运行配置」接到「音乐生成」或「按谱改编」。使用 `comfy` 和 `bf16`。断开连线后，新歌不再沿用上次的 LoRA。旧工作流仍可选 `(use adapter ID)` 输入原有 ID。支持本项目格式的 ACE Flash 权重。

## 实验性 LoRA 训练

已安装 T8 音乐工作室的用户可单独下载 [工作室 v2.2.1 更新包](https://github.com/T8mars/Comfyui-ACE-Music-V1-Flash-T8/releases/tag/v1.6.0)。打开「训练工作台 → 训练指南」可查看选材、标注、参数和盲听示例。ComfyUI 用户只需安装本节点。

打开 [18 训练](examples/18-train-lora.json)，填写已完成的会话 ID 和授权说明，选音乐码、ABC 写谱或 DiT 声学训练。保存适配器 ID，在 [19 加载](examples/19-apply-lora.json) 调节强度，或用 [20 盲听](examples/20-blind-listening.json) 和 [21 记录听感](examples/21-listening-notes.json) 对照。需要独立模型时再用 [22 另存合并副本](examples/22-merge-lora.json)。

使用 BF16 基座，默认在 ComfyUI 主进程训练。单用户模式会把推荐检查点另存到 `models/loras/ACE-Music/`，文件名可填 `专辑/主歌`，重名自动编号。多人模式默认只存入个人曲库。可以单独提供授权的 ABC 配对数据。

**有完整人声录音时**，打开 [23 整曲训练](examples/23-full-song-training.json)，上传有训练授权的 WAV 或 FLAC，填写曲风、完整歌词与来源。选 `music` 学演唱与编曲序列，或选 `dit` 学人声和伴奏质感。试听秒数设为 0 即可对照整首。录音编码为社区估算，需单独安装研究组件，仅限个人非商业研究，不提供歌手克隆。[训练指南与显存实测](GUIDE.zh-CN.md#training)

**带谱录音与分步试听**。打开 [24 带谱训练](examples/24-score-conditioned-training.json)，选择两首不同录音，分别粘贴对齐的 ABC，填写实际演唱的歌词和授权。训练层数可选末尾 1、4、8 层，秩可选 8、16、32、64。[25 串联加载](examples/25-dual-lora.json) 可混合使用文件和旧 ID，分别调整强度。已有单层权重仍可用。

## 许可

节点代码按 [Apache-2.0](LICENSE) 发布。权重适用 [ACE Music v1 Flash 社区许可](licenses/ACE-Music-Community.txt)。可选转谱模型使用 CC BY-NC 4.0，详见 [第三方说明](NOTICE)。

## T8star

[B 站](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [Hugging Face](https://huggingface.co/t8star) · [免费画廊](https://www.openzhenzhen.com) · [ComfyUI 整合包](https://pan.quark.cn/s/264edb7e36bd) · [在线 AI 应用](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [API 注册](https://api.seedance.nz/sign-up?aff=5f4w)

在线 AI 应用和 API 注册链接含邀请或推广参数。本地运行无需注册这些服务。
