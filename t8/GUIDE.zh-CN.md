# ACE Music V1 Flash · 节点使用手册

[简体中文](README.md) · [English](README.en.md) · [ACE Music](https://acemusic.ai) · [模型下载](https://huggingface.co/t8star/ACE-Music-V1-Flash-Comfy)

## 先跑通一首

1. 拖入 [01 快速生成](examples/01-quick-start.json) 或 [17 中文演唱](examples/17-chinese-vocal.json)。也可以双击画布搜索 `AMF_Generate`，添加「ACE Music · 音乐生成」。
2. 第一栏写风格和乐器，第二栏写歌词。纯器乐可留空歌词。末尾的 ABC 框可留空。快速模板默认生成 6 秒，种子 42。
3. 将音频端口接到 ComfyUI 的「预览音频」和「保存音频（高级）」。模板已连好线，点击右上角「运行」即可。首次加载和编译可能需要几分钟。完成后在节点内播放，文件保存在 ComfyUI 输出目录的 `audio` 子目录。
4. 点击「会话 ID」文本预览的复制图标，或直接连接「查找歌曲」。只想回听时打开 09，避免再次生成。12 展示如何用导出节点的路径触发释放。

<a id="training"></a>

## 训练自己的 ACE LoRA

### 从标准目录加载

把本项目或兼容工作室导出的 ACE Flash 权重复制到 `ComfyUI/models/loras/ACE-Music/`。可单独复制 `.safetensors`，例如 `专辑/主歌.safetensors`。文件名可改，后缀请保留。刷新模型列表或重新加载页面，重新选择改名后的文件。节点按文件内的 ACE 元数据区分 Music、ABC 和 DiT。普通绘图 LoRA、损坏文件和其他架构不适用。

| 示例 | 适用场景 |
| --- | --- |
| [19 单路](examples/19-apply-lora.json) | 从下拉列表选文件。选择 `(use adapter ID)` 时读取旧 ID 或上游连线。选择文件时以文件为准。 |
| [26 双路](examples/26-lora-files.json) | 第一栏选 Music 或 ABC，第二栏选 DiT。两路强度范围均为 −2 到 2。可只选一路，或把已选的两路调到 0 听基座。 |
| [25 串联](examples/25-dual-lora.json) | 保留已有节点连线。可一路填 ID，另一路选文件。同类权重以后接入的为准。 |
| [20 盲听](examples/20-blind-listening.json) 和 [22 合并](examples/22-merge-lora.json) | 支持同样的文件下拉框。盲听仍需当前曲库中的原始训练数据集。 |

使用 ComfyUI 主进程和匹配的 BF16 基座。加载时会把选中文件按内容校验后存入当前曲库，以便已排队的任务和历史会话继续读取原权重。重复选取相同内容会复用副本。外部模型目录可通过 ComfyUI 的 `extra_model_paths.yaml` 注册为 `loras`。

**切换回基座**　断开「运行配置」后，新生成的歌曲不再沿用上次的 LoRA。比较同一首歌时，建议保留连线，把两路强度都设为 0，保持其余参数不变。暂停续作和局部重做会读取原会话保存的配置。

**避免重复训练**　选择文件后，加载节点会跳过仅用于提供 ID 的上游训练分支。若训练输出还连接了单独的预览或保存节点，ComfyUI 仍会执行该分支。复听已有结果建议单独运行 19、20 或 26。通过 API 提交 19、20、22 时，若已填 `lora_file`，可省略 `adapter`。盲听需原曲库中的训练数据集，只有权重文件时可用工作流 19 或 26 生成新歌。

### 训练后保存

「训练 LoRA」始终保留原有的适配器 ID 和报告。单用户模式默认开启「保存到共享 LoRA 目录」，只把推荐检查点导出到 `models/loras/ACE-Music/`，不会一并复制训练集和报告。多人模式下默认关闭，开启后同一实例的其他用户也能看到该权重。

文件名留空时会包含模块、入选步数和 ID 前缀。可填 `专辑/主歌`，重名会追加 `-001` 等编号。报告中的 `lora_file` 是下拉列表使用的相对路径。如果报告出现 `lora_export_error`，可用原 ID 加载，再检查目录权限。推荐步数为 0 表示基座在验证集上表现更好，导出的推荐权重不会改变基座。其他步数可用「选择训练检查点」按 ID 读取。

准备完整 BF16 模型，至少保留 `lm`、`dit`、`decoder`、根配置和词表。使用支持 Qwen3.5 的 Transformers、PyTorch 和 safetensors。推荐支持 BF16 的 CUDA 显卡，CPU 可以验证小样本。ComfyUI 以 `--cpu` 启动时，`auto` 也会用 CPU。ABC 盲听另需在宿主安装 music21。

### 直接用整曲录音训练

1. 阅读 [HoppouAI 研究说明](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-Audio-Tokenizer)、[分词器实现](https://huggingface.co/ManyOtherFunctions/Yue2-WannabeTokenizer)和[声学编码器](https://huggingface.co/romananderson/ACE-Music-V1-Flash-utils)的使用条件，检查第三方源码。仅限个人非商业研究。使用有权用于训练的歌声、录音、歌词及编曲。
2. 在节点目录使用 ComfyUI 的 Python 运行下方命令。将路径换成包含 `lm`、`dit` 和 `decoder` 的模型目录。脚本单独下载并校验约 1.87 GB 的权重和源码，保存在 `recording_encoder`。节点运行时不下载。宿主需支持 Qwen3.5，重采样需要匹配 PyTorch 的 torchaudio。

```powershell
python engine/acemusic/finetune/recording_assets.py --models "D:\ComfyUI\models\ace_music_v1_flash" --personal-research
```

3. 打开 [23 整曲训练](examples/23-full-song-training.json)，上传一首 1 至 600 秒的单声道或立体声歌曲。填入演唱方式、乐器和曲风，按实际演唱顺序填写歌词，重复的副歌也要写全。填写来源与授权说明。纯音乐可留空歌词。
4. 选 `dit` 固定录音估算的音乐码，对比人声、乐器质感和混音。选 `music` 使用歌词、曲风和时长创作新的演唱与编曲，模型可能提前结束。每次训练一个模块，可选末尾 1、4 或 8 层。使用社区估算特征可能引入重建误差，不提供指定歌手克隆。
5. 默认在 ComfyUI 进程中训练。单首选 `train`、序号 0，试听秒数 0 代表整曲。保存适配器 ID，用 20 重听、21 揭晓，避免重复运行 23 重新训练。同一首歌既用于训练又用于试听，只能检验拟合。评估新歌表现需另备从未参与训练的曲目。

### 用 ACE 计算存档试跑

1. 用「音乐生成」完成一首获授权的歌曲，复制 32 位会话 ID。历史歌曲可从「查找歌曲」获取。训练使用当前曲库的完整计算存档，单独导出的音频缺少音乐码和潜变量。
2. 打开 [18 训练](examples/18-train-lora.json)，在「准备训练数据」中每行填一个 ID，填写作品来源与授权依据。先选 `music`，秩 8，步数 5，学习率 0.0003。右侧预览显示适配器 ID 和报告。每次运行 18 都会重新训练，记下 ID 再切换工作流。
3. 打开 [19 加载](examples/19-apply-lora.json)，选择权重文件或填适配器 ID。用相同的提示、歌词、种子和后端，分别试强度 0 和 1。加载节点返回运行配置，可接「音乐生成」「按谱改编」或「生成 ABC 乐谱」。写谱适配器请启用生成乐谱，指定现成乐谱会跳过写谱步骤。
4. 打开 [20 盲听](examples/20-blind-listening.json)。单曲选 `train`，有独立留出歌曲时选 `validation`。曲目序号从 0 开始。先听 A 和 B，再把盲听 ID 复制到 [21 记录听感](examples/21-listening-notes.json)，记录音色、歌词、节拍和失真，运行后揭晓。重新运行 20 会重新随机排序。两路音频共用衰减量，避免播放削波。
5. 需要完整权重时，在 [22 合并](examples/22-merge-lora.json) 中填适配器 ID，并开启「写入独立模型副本」。每次创建约 10.6 GB 的新目录。将输出目录注册到 `ace_music_v1_flash`，或把 `AMF_MODELS` 指向该目录。重启后选择 BF16 和训练时的循环深度，避免重复叠加同一适配器。合并权重的摘要见 `amf-merge.json`，官方原版权重的完整哈希校验会报告差异。

**A、B 听起来一样时**　先看工作流 20 的报告。Music 和 DiT 的 `output_seconds` 按 A、B 播放顺序列出时长。`identical_audio: true` 表示两段音频的采样值完全相同。请核对强度是否为 0、选中的检查点是否为基座（`selected_step: 0`）。如果只试听了开头，可把 `seconds` 设为 0，比较整段，再用多个固定种子复核。DiT 比较默认共用音乐码，`same_tokens: true` 不能单独用来判断音频相同。

### 训练目标和数据

| 目标 | 数据 | 如何评估 |
| --- | --- | --- |
| `music` | 完整歌曲的条件前缀、音乐码和存档实际保存的结束符 | 同前缀重采样音乐码，再用相同种子合成试听 |
| `abc` | 模型自主生成的完整乐谱，或独立的描述、歌词、计划、目标 ABC 配对 | 对照可解析性、四分音符拍数、时长、音符数和旋律导听。解析失败的声部不输出伪造音频，报告保留原谱和错误 |
| `dit` | 同步的音乐码、文本条件和每帧 128 维潜变量 | 固定音乐码和噪声做流匹配对照，比较音色、歌词与节奏 |

写谱实验可留空会话列表，直接在「写谱配对数据」中填 JSON 数组。下面是一个两小节的练习。每首歌用不同的 `song`，同曲变体保持相同。计划与提示词里不能放入目标谱。

```json
[
  {
    "song": "piano-exercise-01",
    "caption": "A piano exercise in C major",
    "lyrics": "",
    "plan": "bpm: 98\nkeyscale: C major",
    "abc": "X:1\nM:4/4\nL:1/4\nQ:1/4=98\nK:C\nC D F E | G A E2 |]"
  }
]
```

已有乐谱作为输入的翻唱、续写分支不能作为写谱答案。音乐码与声学任务要求 `lm_complete`，并校验音乐 ID 偏移和潜变量。暂停存档、未对齐的数据会报错。重复内容只保留一次，同来源链、相同歌词、谱面或相同描述与歌词组合会合并分组。只有一组时自动全部用于训练。不同录音如果缺少共同标识，请手动排除跨组重复。外部 WAV、FLAC 可用工作流 23 估算特征。已有原生计算存档时优先使用存档。

### 训练设置、报告和文件

- 每次训练一个模块的末尾 1、4 或 8 个物理块。普通注意力层更新 Q、V 和输出投影，线性注意力层更新输出投影。两类层都更新 MLP 下投影。BF16 基座冻结，LoRA 参数使用 FP32。每次一首，可用梯度累积，默认开梯度检查点。秩可选 8、16、32、64。优化器 `auto` 在支持的 CUDA 环境尝试 bitsandbytes AdamW8bit，其他环境使用 AdamW。
- 默认 `in process` 在 ComfyUI 中训练。可选 `worker` 使用同一 Python 启动临时进程，任务完成后退出。运行前等待本曲库生成任务结束。只释放本扩展空闲的推理模型。训练权重由 PyTorch 直接管理，显存不足时缩短样本、启用检查点或改用 CPU。长歌和较高秩会增加资源需求。
- `before/after.probe` 是首个训练样本的固定条件损失，`validation` 为留出歌曲平均损失。DiT 每步抽取不同时间点和噪声，应比较固定探针。实验测得 30 秒样本的音乐码训练峰值约 4.0 GiB、DiT 约 2.9 GiB，均为 PyTorch 分配峰值，实际显存占用还受驱动及其他进程影响。[验证条件](VALIDATION.md)
- 文件位于当前曲库下的 `training`，默认路径为 `ComfyUI/user/__amf/default/library/training`。自定义位置看 `AMF_DATA`、用户目录及当前曲库。数据快照在 `datasets`，权重与逐步报告在 `adapters`，盲听和评价记录在 `comparisons`，合并副本在 `merged`。保留数据快照才能重放比较。适配器只读取本曲库中的 32 位 ID。
- 只处理有权用于训练的录音、歌词、乐谱和歌声。ACE 输出仅用于本项目的 ACE 系列实验。公开分享衍生权重前请自行核对适用许可与数据授权。报告中包含本地样本信息，分享前请检查隐私。

### 带谱训练与检查点

1. 打开 [工作流 24](examples/24-score-conditioned-training.json)。每段录音各填一份实际演唱的歌词、风格与相应的 ABC。可继续串接“追加带谱录音”。同一首歌的多个片段用同一曲名，避免训练与验证串曲。不要把完整歌曲的谱配给一个短片段。无谱时留空。
2. 支持从 Q:1/4=90、M:4/4、K:C 等表头读取速度、拍号分子、调性。速度和拍号为 0 表示自动。谱用 K:C 加临时升降号书写小调时，手动输入实际调性，如 C minor。带谱 Music 的输入包含谱面，训练目标仍是音频编码。ABC 写谱任务使用另一种训练对。
3. 示例从末尾 4 层、秩 32、学习率 0.00004 开始，每 24 步保存一次。保存间隔为 0 时，有验证集约每四分之一程保存一次，无验证集仅保存最后一步。额外保存会占用磁盘。耐心次数为 0 时关闭早停。最小改善量只控制耐心计数，推荐权重仍按实际最低验证误差选择。早停需要独立验证组。
4. 首次运行保存推荐 ID 和报告。未超过基础版时返回第 0 步零增量权重，其他检查点仍可试听。再次选择时断开“选择训练检查点”的报告连线，粘贴推荐 ID 或报告，填写实际保存的步数。-1 选推荐版。不要重新运行整条训练图。旧版单层 ID 直接用 19 或 20。
5. [工作流 25](examples/25-dual-lora.json) 串接两个加载节点。第一个填音乐 ID，第二个填声学 ID。强度设为 0 可单独关闭对应模块。先用固定种子分别试听两项，再叠加。合并导出每次只处理一个模块。

### 离线命令

在插件根目录使用相同 Python。将 `LIBRARY` 替换为含 `amf.sqlite` 和 `versions` 的曲库目录，`MODELS` 替换成 BF16 模型目录。命令只读原曲库会话，将新文件写入对应的 `training`。先准备数据，再把输出的 32 位 ID 填到下一步。

```text
python tools/train.py --library LIBRARY --models MODELS prepare music --sessions SESSION_ID --rights "填写具体来源和授权依据"
python tools/train.py --library LIBRARY --models MODELS prepare music --recordings recordings.json --device cuda:0 --rights "Original recordings for local tests"
python tools/train.py --library LIBRARY --models MODELS train DATASET_ID --device cuda:0 --steps 96 --rank 32 --layers 4 --save-every 24 --patience 2 --min-delta 0.0001
python tools/train.py --library LIBRARY --models MODELS merge ADAPTER_ID --strength 1
```

## 安装到已有 ComfyUI

**从 1.0 升级**　关闭 ComfyUI，先备份原插件中的 `.runtime`。建议把旧插件文件夹移出 `custom_nodes`，再放入新版。将原有 `.runtime` 放回同一绝对路径，或通过 `AMF_HOME` 使用现有环境。不要同时加载两份插件。刷新浏览器后打开新版模板。旧版仅放置单个生成节点的工作流需接入预览或保存才能执行。

1. 按照[安装说明](README.md)通过管理器或 Git 安装，节点目录位于 `ComfyUI/custom_nodes/`。确认该目录的下一层能直接看到 `__init__.py`。使用支持 V3 扩展的 ComfyUI。本机测试版本为 0.48.0。
2. 先查看[权重许可](licenses/ACE-Music-Community.txt)。在插件目录打开终端，将下列 `python` 换为 ComfyUI 使用的解释器。手动安装执行第一行，已有模型时跳过第二行。Windows 便携版通常使用整合包中的 `python_embeded\python.exe`。

```powershell
python -m pip install -r requirements.txt
python setup.py --download --precision bf16 --verify
```

3. 重启 ComfyUI 并刷新页面。节点在 `audio/ACE Music Flash` 下。导入 [11 环境检查](examples/11-diagnostics.json) 并运行，在右侧「预览任意」文本框查看 `installed` 和 `model.ready`。
4. 在「加载模型」把运行配置设为 `comfy`，或打开 [12 低显存示例](examples/12-staged-low-memory.json)。诊断中的 `in_process: true` 表示 ACE 将使用当前 ComfyUI 进程。想看实际显存模式时，可将加载方式改为 `load now` 后连到「环境检查」，查看 `model_management.device`、`patcher` 和 `dynamic`。

**主进程模式**　`auto` 优先复用支持 Qwen3.5 的 ComfyUI 环境。明确选择 `comfy` 可以禁止回退到其他推理进程。缺少依赖时查看 `dependency_issues`。不强制升级已有的 Torch、NumPy 或 Transformers。仅当计划缺少歌词语言且未安装可选的 py3langid 时，按文字特征估计语言，拉丁字母默认按英文处理。

模型先在 CPU 建立。语言模型、提示词编码器、歌词编码器、DiT 和解码器分别交给 ComfyUI 管理，推理时按阶段调用。动态显存由宿主决定，普通 ModelPatcher 和 CPU 也能运行。选择 `low_vram=on` 可在阶段切换及任务结束时主动卸载。主进程每次处理一首，批量任务依次执行。基础权重磁盘占用约为 INT8 8.63 GiB、BF16 9.83 GiB。

**量化推理**　选择 `int4` 或 `int8` 后，语言模型的 186 个量化投影保留压缩权重，激活值使用 BF16。环境检查的 `model_management` 会列出 `packed_projections`、`packed_bytes` 和 `packed_kernels`。

- `w4a16` 使用 PyTorch 的 `int4pack` 内核。
- `w8a16` 把每个 INT8 值无损拆成高低两组 4 位编码，用 `int4pack_x2` 计算，保留 8 位权重的取值范围。
- 缺少兼容内核时，`tiled_bf16` 每次解码至多 128 行。词嵌入、非量化层、DiT 和音频解码器另计。显存和速度还取决于设备、分页和音频长度。部分 CPU 上低位计算会较慢。

**兼容旧配置**　`vllm`、`transformers`、`nanovllm`、`mlx`、`cpp` 仍是隔离后端。需要 FP8、独立性能测试、DSpark 或不便调整旧版 Transformers 时，可沿用原安装。Windows NVIDIA 可运行 `python setup.py --install --backend vllm`，安装器通过 uv 和 `engine/uv.lock` 准备独立环境。显式选择隔离后端的旧工作流保留原行为。

| 任务 | 在插件目录执行 |
|---|---|
| 只装引擎，稍后用 `--download` 下载权重 | `python setup.py --install` |
| 已有本地权重，只验证 | `python setup.py --verify --precision int8` |
| 额外安装低显存权重 | `python setup.py --download --precision int4 --verify` |
| 为指定精度准备 vLLM 草稿模型 | `python setup.py --download --prepare-drafter --precision int8` |
| 谱面预览、导出 MIDI 和 MusicXML | 优先复用宿主的 music21，五线谱另需 verovio 和 resvg-py。可在宿主执行 `python -m pip install music21 verovio resvg-py`，或用 `python setup.py --notation` 独立安装 |
| 主进程转谱 | 确认安装下方依赖，再运行 `python setup.py --transcription-host` |
| 旧版独立转谱 | `python setup.py --transcription`，保留原 Python 3.11 CPU 环境安装方式 |

<a id="host-transcription"></a>

**主进程转谱**　在 ComfyUI 使用的 Python 中确认 `import torchaudio` 成功。若缺少该组件，请安装与现有 PyTorch 和设备匹配的 torchaudio。然后在节点目录运行以下命令。

```bash
python -m pip install mir_eval pretty_midi mido
python setup.py --transcription-host
```

安装器会复用或下载固定版本的 SheetSage2 和 MERT-v2-FullSong。这两套模型标注 CC BY-NC 4.0，须单独遵守许可。默认放在 `.runtime/sheetsage2/`，也可以用 `AMF_SHEETSAGE2` 指向同时包含 `SheetSage2/` 和 `MERT-v2-FullSong/` 的根目录。无需复制原有权重。

重启后在示例 11 查看 `transcription.in_process` 和 `transcription.ready`。运行时会校验本地模型代码，在 CPU 读取录音并生成乐谱。默认 `AMF_TRANSCRIPTION=auto` 优先选主进程，缺少可选依赖且已有独立环境时可复用旧环境。要禁止转谱启动子进程，启动前设置 `AMF_TRANSCRIPTION=host`，音乐生成选 `comfy`。旧版独立环境可使用 `AMF_TRANSCRIPTION=isolated`。已有 ABC 可直接输入改编节点。

**检查指定模型**　打开 [11 环境检查](examples/11-diagnostics.json)，把「加载模型」的运行配置输出连到「环境检查」新增的可选输入。加载方式选 `on demand`，就能在加载模型前核对目录、设备和精度。报告中的 `config_source` 为 `node` 时检查连线配置，未接线时按当前运行配置（`active`）或已保存设置（`settings`）检查。`readiness` 表示当前执行器状态，`model.ready` 表示所选文件通过了本次检查。

**复用已加载的模型**　同一组配置可以重复运行。CPU 模式下调整 GPU 编号，或在 Transformers 下修改 vLLM 专用的 KV 缓存、显存比例和草稿长度，都可以沿用当前进程。更换模型、有效推理参数或完整预热方式时，请先等生成队列空闲。要按最新空闲显存重新选择自动配置，先运行「释放模型」。

**vLLM 草稿缓存**　「环境检查」会核对选定精度对应的准备记录、配置文件和权重结构。开启校验后还会读取整个草稿权重计算 SHA-256。若报告提示缓存缺失或损坏，请按照 `model.hint` 的命令重新准备。也可以关闭「草稿模型」后生成。仅处理已有音频时无需先准备草稿缓存。

快速检查会读配置文件、权重文件头并核对文件大小。打开「完整校验」会额外读取整个文件计算哈希，耗时取决于磁盘速度。模型目录选择 `auto` 时会跳过缺失、结构损坏的候选。指定了具体目录或 `AMF_MODELS` 时会在该目录报告问题，保留原文件。

**已有模型**　将完整的 HF 目录放在 `ComfyUI/models/ace_music_v1_flash/` 下，或用 `AMF_MODELS` 指向含 `config.json`、`dit/`、`decoder/`、`lm/` 或 `lm-int8/` 等的根目录。命令行安装器默认使用 `.runtime/models`。指定外部路径时，安装与启动 ComfyUI 应设置相同的环境变量。设置在各自进程启动时读取。`--models` 和 `AMF_MODELS` 指向的目录会被严格使用，目录为空时将报告缺失文件。未指定目录时，自动选择会在注册的目录中查找文件齐全且大小匹配的权重组合。完整哈希检查仍需 `--verify`。

```powershell
$env:AMF_MODELS="D:\Models\ACE-Music-V1-Flash"
python setup.py --verify --precision int8
```

仅在显式请求下载时获取权重。取消后保留 `.amf-part`，再次执行会尝试续传。遇到已有文件校验不符，命令会报告路径并停止，请保留旧版并另选目录。`AMF_Diagnostics` 可查看当前环境、模型检查结果和日志。

## 节点与工作流

| 节点 | 用途与操作 | 工作流号 |
|---|---|---|
| `AMF_Load` | 选择模型、设备、精度和显存策略。按需加载、立即加载、完整预热或校验后预热 | 02、12 |
| `AMF_RecordingData` | 录音与可选 ABC 条件转为训练数据 | 23、24 |
| `AMF_RecordingItem` | 串接多首录音和独立标注 | 24 |
| `AMF_SelectCheckpoint` | 用报告或推荐 ID 选择保存步数 | 24 |
| `AMF_Sampling` | BPM、调性、拍号、求解器、三阶段采样、流式和并发 | 02、06 |
| `AMF_Prompt` | 200 条多语示例、收藏、关键词和标签。示例编号留空随机，收藏编号留空取最近匹配项 | 06 |
| `AMF_Generate` | 描述与歌词直接生成、先写谱再生成、配合外部 ABC | 01、02、04、06、12、17 |
| `AMF_Queue` | 等待引擎就绪并提交，返回会话 ID 列表，生成在后台继续 | 13 |
| `AMF_Control` | 查询、暂停、恢复、停止或等待会话 | 14 |
| `AMF_Plan` | 仅生成编曲计划，可另存 JSON | 10 |
| `AMF_WriteScore` | 仅生成 ABC，不产生音频 | 03 |
| `AMF_ScoreEditor` | 第一栏填修改后的 ABC，清空后使用原始值。可接上游 ABC | 04、15 |
| `AMF_Transcribe` | 输入 AUDIO 或会话 ID。优先取已有谱，音频转谱有缓存 | 05 |
| `AMF_Cover` | 按谱换编曲，可继承或覆盖歌词与时长 | 05 |
| `AMF_Resume` | 恢复暂停的会话，等待结果 | 07 |
| `AMF_Retake` | 按秒数或原谱小节前缀另开版本，可改种子 | 08 |
| `AMF_ReadSession` | 从曲库读取已有结果，不重新采样 | 09、14 |
| `AMF_Export` | WAV、FLAC、MP3、ABC、MIDI、MusicXML 或 JSON | 02、03、06、10、12、14 |
| `AMF_Artwork` | 生成曲目封面或接入 IMAGE 替换，输出 IMAGE | 09 |
| `AMF_Diagnostics` | 查看运行时、模型、校验结果和日志 | 11 |
| `AMF_Release` | 释放当前用户的 ACE 模型或其独立执行器，保留 ComfyUI。忙时拒绝，可把导出路径连到 after | 12 |
| `AMF_History` | 按关键字、状态、序号查找并直接输出会话 ID、描述、歌词和谱面 | 07、08、09 |
| `AMF_Library` | 列出、重命名、评分、管理歌单和工作区、查看收藏、导入兼容存档 | 16 |
| `AMF_ScorePreview` | 按页输出五线谱或钢琴卷帘 IMAGE、合成导听 AUDIO 和总页数 | 15 |

**参考音频**　打开 [05 转谱与改编](examples/05-transcribe-cover.json)，在「加载音频」上传 [AMF-Riff.wav](examples/input/AMF-Riff.wav)，也可以用 ComfyUI 自带的 `RecordAudio` 录音节点接入。音频转谱需另装可选依赖。已有 ABC 时可直接接入 04 或 Cover。改编依据乐谱重新生成，不提供原唱声线克隆。重复执行相同的 AUDIO 输入时，默认工作区中音频完整、未添加歌词的同一参考录音可复用。手动导入和每次改编生成的作品各自独立。

从 1.1.6 起，原生 `AUDIO` 输入按浮点格式传递，单声道复制到左右两路，双声道保持顺序，统一转换到 48 kHz。升级后同一段旧参考音频首次重新接入时，可能生成一条新记录，因为缓存依据文件内容识别。原始会话 ID 仍可使用。

**乐谱**　[15 乐谱预览](examples/15-sheet-and-audio.json) 可在不加载音乐权重的情况下运行。用 ABC 文本调整音符，点击运行后，原生图像预览显示五线谱或钢琴卷帘，原生音频预览可听简易合成导音。卷帘每页 30 秒，页码从 1 开始。选择页码只改变图像，导听保留整首乐谱和末尾休止，最长 600 秒。图片用于查看，音符修改在 ABC 文本框完成。生成正式音频请用 04。

在「编辑 ABC 乐谱」的修改栏填入新谱，清空即可恢复原谱。一次预览一首曲子。把「总页数」接到原生「预览任意」即可查看当前视图的页数。五线谱保留反复记号，钢琴卷帘和导听按演奏顺序展开。内置乐谱工具支持分行 `V:` 和行内 `[V:…]` 声部、变速、和弦延音与整小节休止。没有声明版本的谱面按 ABC 2.1 解析，旧谱的小节内升降记号可能和之前听起来不同。

![乐谱节点的实际运行结果](samples/ComfyUI-Score.png)

**历史与分支**　[07 恢复](examples/07-resume.json) 默认选择最新暂停任务。[08 重做](examples/08-retake.json) 使用 `retake_2s`，从第 2 秒重做。它只选超过 2 秒、音频长度完整且有非空检查点的已完成或已停止生成曲目。若要从短曲重做，请改用 `complete`，输入原曲 ID 并调小切点。[09 重开](examples/09-reopen.json) 使用 `audio`，跳过纯乐谱、计划和音频文件缺失或长度不符的记录。

**重做切点**　选择 `time` 时，模型以 0.08 秒为一步，保留不超过输入时间的完整步数。例如输入 2.32 秒，保留原来的 111,360 个双声道采样帧。输入 2.31 秒则保留到 2.24 秒。选择 `bar` 时，请从原曲 ABC 第一行复制到需要保留的小节线。只复制到完整的 `K:` 调号行可以从第一小节重写。Windows 换行和末尾空行可以直接粘贴。若要改动原谱已有的音符，请使用 04 编辑乐谱或 05 改编。

**恢复检查**　恢复与离线重做前，插件会核对原始音频、生成状态、会话和检查点。若提示存档损坏，请从同一份备份中恢复该歌曲目录的原始录音与对应存档。检查失败会保留原记录和文件。

在「查找歌曲」输入 ID、标题、描述、歌词或种子。查找跨行歌词时，可以用空格代替换行。匹配序号从 1 开始，每页 20 首，填 21 就能查看第二页并选中第 21 首。`newest` 和 `oldest` 按更新时间排列，`liked` 优先显示高评分曲目。换了筛选条件后如提示序号超出范围，将序号改回 1。没有匹配时，节点只输出提示，不会触发下游读歌和试听。

**整理曲库**　运行 [16 管理曲库](examples/16-library.json) 的 `list` 操作查看工作区和歌单编号。将编号填入「查找歌曲」的对应输入框，同时填写时只选同时符合两个条件的歌。使用 `move` 移动歌曲，目标工作区填 `default` 时移回默认工作区。`rate` 的 1、0、-1 分别表示喜欢、清除评分和不喜欢。重复提交相同的标题、工作区或评分不会改变最近更新排序。已在歌单中的歌曲重复加入时保留原位置。删除工作区会将歌曲移回默认工作区，保留更新时间和歌单关系。

**旧版存档**　先备份曲库。把兼容的旧版本目录保留在当前用户曲库的 `versions/<32 位会话 ID>/` 下。打开 [16 管理曲库](examples/16-library.json)，选择 `import_legacy` 并运行。导入会读取 `state.npz`、`audio.f32` 和可选的 `events.jsonl`，无需启动模型。每条记录按旧检查点的修改时间排列。曲库中已经存在的 ID 不会覆盖。

结果中的 `imported` 是新导入的 ID，`existing` 是已有记录数，`recovered` 列出日志恢复说明，`skipped` 列出损坏或不兼容存档的原因。缺失的音频数据无法从日志恢复。恢复了索引后，可以打开 09 回听或用 07 继续兼容的暂停任务。

**批量控制**　用 13 号工作流提交多首歌后，每首都有独立的会话 ID。将其中一个 ID 填入「控制任务」。`pause` 会保留进度，`wait` 只等这首歌完成、暂停、停止或失败。同批其他歌仍在生成时，`resume` 会把这首歌重新排队，等当前批次结束后再继续。状态显示 `queued` 表示已经排队，可以用 `status` 查询。需要接收恢复后的音频时，使用 07 号模板，或在重新排队后用 14 号模板等待并导出。`stop` 结束该任务，停止后无法直接恢复。

**长曲**　13 提交后台任务，从文本预览复制 ID。14 粘贴 ID 后默认等待并导出。若只要暂停、恢复、停止或查询，单独放置 `AMF_Control`，其状态输出接「预览任意」。普通前台任务占据 ComfyUI 队列，需即时中断时用宿主的停止按钮。生成中可以用 `AMF_ReadSession` 接 `PreviewAudio`，每次运行取最新已提交音频片段。它不会自动连续播放。恢复需要原模型和会话检查点。时间重做会对齐模型帧。重做成品的 JSON 中，`request.retake.seconds` 是输入切点，`fork.seconds` 是实际切点。`source` 为上一级会话 ID。`request.seed` 保留请求种子，随机模式下实际值见 `options.seed`。

**提示词筛选**　打开 06，按语言代码筛选，例如 `zh`、`en`、`ja` 或 `instrumental`。示例编号 `51` 和 `051` 等效。选 `saved` 时可填收藏编号，填 `*` 会随机选取符合条件的收藏。关键词可搜名称、描述、歌词、编号、语言、类别和风格。追加标签可用中英文逗号分隔，已有标签不会重复追加。相同描述和歌词可以按不同语言、类别或风格分开收藏。保存时统一换行，原收藏不会被批量改写。

**导出成品**　将会话 ID 接入 `AMF_Export`，选好格式并运行。使用 [14 等待并导出](examples/14-wait-and-export.json) 可以在生成完成后试听并保存。文件名由前缀、会话 ID 和随机后缀组成，输出端返回完整路径。前缀只用于文件名，留空使用 `ACE`。不支持的符号会替换为下划线，前导点会去掉，过长的前缀会截短。工作流重复执行会保留上一次导出的成品。

打开元数据选项时，主文件旁会保存同名 `JSON`，包含导出时的歌曲信息、请求参数、种子和当时已有的谱面。单独选择 `json` 格式只写一个文件。分享前请检查其中的歌词、描述和本机路径。命令行导出会创建缺失的父目录，目标文件已存在时会停止并保留原件。

**节点执行规则**　音乐生成、写谱、改编、读取、预览等处理节点需要接到下游输出节点。没有接线的生成节点不会随别的任务执行。需要保存自定义提示词时请把提示词输出接到原生文本预览或生成节点。`AMF_Queue`、`AMF_Control`、`AMF_Library`、`AMF_Export`、`AMF_Diagnostics`、`AMF_Release` 是可直接执行的操作节点。不要把不想运行的操作节点放在同一张已启用的画布上。

## 参数速查

| 字段 | 含义 |
|---|---|
| `duration`、`max_duration` | 秒，0 为自动或使用默认限制，界面最大 600。实际长度以样本数除以 48000 为准 |
| `seed`、`batch`、`concurrency` | -1 随机。固定种子逐首加 1，超过 4294967295 时回到 0。每批 1–8 首，并发请求 1–4。后端按容量分组，结果按输入顺序输出 |
| `caption`、`lyrics`、`score` | 描述和歌词合计最多 4096 字符，模板也占上下文。歌词可带分段标签。给定 ABC 后由谱引导 |
| `bpm`、`keyscale`、`timesignature` | 0 或留空为自动。例如 96、C major、4 |
| `plan_*`、`abc_*`、`music_*` | 分别设置温度、top-k、top-p、重复惩罚和窗口。采样节点给出默认值 |
| `sampler`、`steps`、`cfg_scale` | ab3、euler、euler16、euler50。步数 0 采用默认值。当前非 MLX 音频后端需 CFG=1 |
| `loop_depth`、`redo`、`score_batch` | 模型循环深度 1–3，默认 2。接缝重算 12/16/32，写谱批次 4/8 |
| `staged`、`low_vram`、`decoder_half`、`split_vocab` | 分阶段、低显存、半精度解码、拆分词表。最后一项可能限制并发 |
| `kv_mib`、`gpu_share`、`audio_gib` | KV 缓存、vLLM 显存比例与音频预算，0 交给运行时。显存紧张先将批次、并发降至 1，再尝试分阶段 |
| `runtime`、`precision`、`drafter` | comfy 支持 BF16、INT8、INT4，量化层保留压缩权重。独立 Transformers 用 BF16。vLLM 可按硬件选择量化格式。启用草稿前为所选精度准备缓存 |

## 脚本和 HTTP

`tools/amf_cli.py` 仅需 Python 标准库。下列命令使用本机启动脚本端口，普通 ComfyUI 默认 8188。多用户模式在子命令前加 `--user` 和 Comfy-User ID。

```powershell
$base="http://127.0.0.1:8297"
python tools/amf_cli.py --url $base info
python tools/amf_cli.py --url $base submit examples/input/request.json --wait
python tools/amf_cli.py --url $base list --query jazz
python tools/amf_cli.py --url $base export <会话ID> flac result.flac
python tools/amf_cli.py --url $base release
```

将尖括号及内容替换为实际完整 ID。还可使用 `upload`、`score`、`get`、`events`、`pause`、`resume`、`stop`、`wait`、`retake`、`diagnostics` 和 `history`。导出目标应为新文件。

- 调用原生队列时，读取 `examples/api/*.json`，将对象包在 `{"prompt": ...}` 中 POST 到 `/api/prompt`，随后 GET `/api/history/{prompt_id}`。画布 JSON 位于上一级目录。
- 脚本如需接收实时进度，请使用自己的 WebSocket 连接，并在提交时填入对应的 `client_id`。带工作流 ID 且未指定客户端的 ACE 任务会单独处理进度，避免占用已打开画布的预览。
- 插件专用前缀为 `/api/amf/api/`。GET `info`、`diagnostics`、`settings`，POST `model/wake`、`shutdown`。POST `sessions` 接受 [单曲请求](examples/input/request.json)，返回 `id` 与 `batch`。
- GET `sessions/{id}` 与 `sessions/{id}/events?since=0` 查询状态和事件，每页最多 256 条。若 `more` 为真，下次请求用 `next_since` 作为 `since`，即使任务已经结束也可继续取完余下事件。GET `sessions/{id}/pcm?start=0&end=48000&mix=preview` 获取一秒小端 float32 交错双声道，区间左闭右开。单次最多 32 秒。
- POST `sessions/{id}/pause`、`resume`、`stop` 传空 JSON 对象。POST `sessions/{id}/retake` 传 `{"seconds":30,"seed":456}` 或 `abc_prefix`。GET `sessions/{id}/flac` 等下载相应资产。

**性能测试与报告**　跨后端性能测试需要独立执行器。通过本机 API 操作，沿用当前 ComfyUI 用户的曲库。性能测试可能加载模型并占用显存，先等生成队列空闲。

- GET `profile/options` 查看可用设备与曲目。POST `profile` 传 `{}` 运行默认四曲，传 `{"full":true}` 请求全量测试。自定义 `selection` 使用返回的设备 ID、曲目 ID、精度、模式和并发数。请传 JSON 布尔值，字符串 `"false"` 或空选择对象会被拒绝。
- GET `profile?id=<报告ID>` 查看进度。POST `profile/stop` 传 `{"id":"<报告ID>"}` 请求停止。等状态离开 `running` 再启动模型或提交生成。重启后遗留的未完成报告将显示 `interrupted`，已保存的样本仍可查看。
- GET `profile/history` 按开始时间列出历史记录，GET `profile/report.md?id=<报告ID>` 下载 Markdown。GET `profile?id=reference` 读取随包提供的参考数据。给当前报告的查询追加 `&compare=<基准ID>&compact=1` 可查看精简比较。曲目集或配方不兼容时不会给出差值。

## 数据与排错

- **任务已完成，画布预览仍为空白**　如果右侧任务列表已有缩略图，先点该任务的「… → 查看资产」取回结果。若标题一直停在 100%，保存未完成的编辑后刷新页面。也可选择「在新标签页中读取工作流」，按需重新运行副本。重新运行会再次执行生成和导出步骤。
- `AMF_HOME` 指定隔离环境根目录，默认在插件的 `.runtime`。`AMF_PYTHON` 可指向自管执行器 Python。`AMF_UV` 指向现有 uv。`AMF_SHEETSAGE2` 指向转谱环境根目录。
- `AMF_DATA` 指定曲库根目录，普通安装默认在 ComfyUI 用户目录的 `__amf` 下。每个用户有自己的 SQLite 索引、会话、PCM、检查点和 `engine.log`。旧版导入读取当前曲库中兼容的 `versions/<id>/` 存档。请先备份再迁移。
- `AMF_Export` 写到 ComfyUI 输出目录下的 `ACE-Music`，默认附带 JSON。原生 SaveAudio 遵循宿主路径和编码。导出母带与流式试听的增益可能不同。单独保存导出文件无法代替完整会话备份。
- 升级后首次读取母带或导出音频时会重新生成旧缓存。若原始 PCM 缺失或长度不符，请从备份恢复该会话。`report_errors` 列出读取性能报告时遇到的问题，损坏的报告保留在曲库的 `profiles` 目录。
- 封面损坏时会尝试使用自动封面，并保留用户上传的原文件。连接新的 IMAGE 到封面节点即可更换。重复提交相同的封面会复用当前文件，曲库中的更新时间保持不变。
- 主进程的运行日志见 ComfyUI 控制台。显存不足时优先用工作流 12，开启分阶段和低显存。主进程不使用独立执行器的预算、词表拆分和编译开关。跨后端和批次不保证逐样本复现。
- 本地 API 沿用 ComfyUI 用户上下文。请只在可信环境使用。宿主输出目录和历史记录可能携带作品信息，请勿公开。一个曲库目录只能由一个插件实例持有。
- 卸载时先停止任务、释放引擎、关闭 ComfyUI。备份曲库、作品及需要保留的 `.runtime`，再移除自定义节点目录。设在插件目录外的模型和数据独立保留。

## 许可

ACE Music v1 Flash is licensed under the ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc. All Rights Reserved.

插件和随附引擎的代码许可、修改范围与第三方声明见 [LICENSE](LICENSE)、[NOTICE](NOTICE) 和 [致谢](licenses/ACKNOWLEDGEMENTS.md)。使用模型须另行阅读 [ACE Music 社区许可](licenses/ACE-Music-Community.txt)。可选 [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) 和 [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong) 权重标注 CC BY-NC 4.0，请仅在其许可范围内使用。

### 离线同词对照

recordings.json 使用 UTF-8 数组，每项包含 path、caption，可选 song、lyrics、abc、bpm、timesignature（整数分子）和 keyscale。相对音频路径从清单所在目录计算。

运行 python tools/audition.py --home LIBRARY/training --models MODELS --spec comparison.json --out OUTPUT --device cuda:0 。输出文件 m0/m1 表示音乐权重关/开，d0/d1 表示声学权重关/开。相同配置可继续未完成的输出。每组使用相同谱、歌词、音乐种子和声学噪声。原始结果按峰值防削波，正式盲听可另作响度匹配。示例清单中的 ID 需替换为各自的 32 位 ID。

```json
{"tracks":[{"caption":"Mandarin melodic rap, male vocal","lyrics":"[Verse]\n纸船顺着晚风漂","abc":"X:1\nM:4/4\nL:1/4\nQ:1/4=90\nK:C\nC D E G|A G E2|","seconds":5.33}],"music":{"id":"MUSIC_ID","strength":0.1},"dit":{"id":"DIT_ID","strength":1},"seeds":[702,703,704],"acoustic_seed":1587,"steps":15}
```
