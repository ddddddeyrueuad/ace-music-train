# FLASH 引擎 LoRA 训练工程（京剧唱腔风格）

> 目标：基于 **ACE Music V1 Flash**（FLASH 引擎 = LM + DiT）训练 LoRA，使生成结果贴近
> **京剧唱腔 + 京剧伴奏风格**。本工程在研究 T8 v1.7.3 源码后自研训练器 `opt_trainer.py`，
> 并已完成冒烟测试与双任务并行（双卡）正式训练验证。

- 位置：`F:\ace lora\FLASH TRAIN\`
- 环境：复用 ACE Music 运行时 venv（Python 3.13 + torch 2.x + cu130 + transformers 5.x，soundfile / safetensors 等齐备）
- GPU：2× RTX 3080 20GB（无 NVLink，PCIe 不对称：GPU0 Gen2 x16 / GPU1 Gen1 x4）

## 仓库内容范围

本仓库只包含**代码、文档和第三方参考源码**，不包含大模型权重、训练数据与训练产物
（体积过大，超出 GitHub 常规上传范围）：

| 已上传 | 未上传（见 `.gitignore`），需本地生成/另行获取 |
|---|---|
| `opt_trainer.py` 自研训练器 | `models\lm` / `dit` / `decoder`（junction 指向本机 ACE Music 模型目录）|
| `tools\*.py` 数据准备脚本 | `models\recording_encoder\*.safetensors`（用 `fetch_encoder_assets.py` 下载）|
| `t8\` T8 v1.7.3 参考源码（Apache-2.0）| `jingju_data\` / `jingju_lib\`（用 `tools\` 脚本从原始数据集生成）|
| `README.md` + 4 份中文分析文档 | `smoke_data\` / `smoke_lib\` / `runs\` / `runs_dual\` / `runs_full\`（训练产物）|
| `.gitignore` | 音频 `*.wav` / `*.flac` / `*.mp3` / `*.safetensors` |

---

## 一、核心概念

| 概念 | 说明 |
|---|---|
| **FLASH 引擎** | ACE Music V1 Flash 的推理/训练引擎，由语言模型 **LM**（旋律 token）与 **DiT**（声学/伴奏 flow）两部分组成 |
| **双 LoRA** | `music` 任务训 LM（唱腔旋律），`dit` 任务训 DiT（声学音色/伴奏）；两者独立训练，推理时可同时挂载 |
| **T8** | 参考实现 `Comfyui-ACE-Music-V1-Flash-T8` v1.7.3，本工程只读复用其模型/数据代码，训练循环为自研重写 |
| **京剧数据** | 源自 CompMusic 京剧清唱数据集，81 个样本，其中 64 个从 TextGrid 提取到真实中文唱词 |
| **歌词陷阱** | 空歌词会被条件化为 `[Instrumental]`（器乐），京剧唱腔训练必须先补全歌词，让 `has_vocal=True` 成立 |

---

## 二、目录结构

```
FLASH TRAIN\
├── opt_trainer.py              ★ 自研优化版训练器（入口脚本，575 行）
│
├── t8\                         T8 v1.7.3 源码（只读取用 finetune / 后端 / 数据代码）
│   ├── engine\acemusic\        引擎实现：backend / finetune / cover / lm / host / profile
│   ├── amf\                    AMF 应用层：controller / training / train_worker / loras / media 等
│   ├── examples\api\           26 组 API 工作流示例（含 18~26 LoRA 训练/加载相关）
│   ├── tools\                  T8 自带工具：amf_cli / train / audition / stage / package
│   ├── tests\                  T8 自带测试（smoke + pytest）
│   ├── samples\                试听音频与 ComfyUI 截图
│   ├── locales\zh\             中文节点定义
│   ├── licenses\               许可证与致谢
│   ├── README.md / README.en.md / GUIDE.zh-CN.md    T8 文档
│   └── pyproject.toml / requirements.txt / setup.py / uv.lock
│
├── models\                     模型权重（训练时加载）
│   ├── lm                      → junction → F:\ACE Music\models\lm（BF16 ~3.7GB）
│   ├── dit                     → junction → F:\ACE Music\models\dit（BF16 ~5.5GB）
│   ├── decoder                 → junction → F:\ACE Music\models\decoder
│   └── recording_encoder\      编码器资产（下载并 SHA256 校验，非 junction）
│       ├── flash-audiotok-v1.safetensors   (1.7GB)
│       ├── ace_spec_encoder_v2.py / .safetensors (169MB，DiT 潜变量)
│       └── wannabe_tokenizer\*.py
│
├── tools\                      ★ 数据准备与辅助脚本（本工程自研）
│   ├── fetch_encoder_assets.py       从 hf-mirror 下载编码器资产并校验 SHA256
│   ├── extract_lyrics.py             从 CompMusic TextGrid(UTF-16) 的 line tier 提取中文唱词
│   ├── check_lyrics_coverage.py      统计有/无歌词样本数
│   ├── list_candidates.py            列出时长符合条件的候选样本
│   ├── make_smoke_recordings.py      生成冒烟测试 recordings.json（挑 2 个有唱词样本）
│   ├── make_jingju_recordings.py     生成全量京剧 recordings.json（64 个有唱词样本）
│   ├── prepare_jingju_datasets.py    对全量数据集跑 recordings.prepare（music + dit）
│   ├── split_long_sample.py          切分超长样本《玉堂春》(655.6s)，按唱句边界
│   ├── split_long_v3.py              按 TextGrid 唱句边界切分所有 >4800 帧的长样本
│   └── plan_long_splits.py           规划长样本切分点（≤4800 帧/段）
│
├── smoke_data\                 冒烟测试数据：3 个京剧 wav + recordings.json（含真实唱词）
├── smoke_lib\                  冒烟测试产物：T8 prepare 数据集(2) + adapters + reports + client_export
│
├── jingju_data\                全量京剧数据与切分产物
│   ├── recordings.json              全量清单（v1）
│   ├── recordings_v2.json           64 条有唱词 + 长样本切分（双卡训练用）
│   ├── recordings_v3.json           按唱句边界重新切分的长样本清单
│   ├── long_split_plan.json         长样本切分方案
│   ├── split\                       《玉堂春》早期切分片段
│   └── split_v3\                    11 个长样本切分后的 wav（p1/p2/p3...）
│
├── jingju_lib\                 全量京剧 prepare 产出的数据集
│   ├── dataset_ids.json             music/dit 数据集 ID（v2）
│   ├── dataset_ids_v3.json          music 数据集 ID（v3）
│   └── datasets\                    4 个数据集目录（token / latent 缓存）
│
├── runs\                       优化训练（单任务对比实验）产物
│   ├── adapters\                    原始 LoRA factors（.safetensors）
│   ├── reports\                     每步 trace 报告（json）
│   └── client_export\              客户端可加载格式
│       ├── music_r16_4L / music_r16_8L / dit_r16_8L
│
├── runs_dual\                  ★ 双任务并行（正式测试训练）产物
│   ├── adapters\                    music / dit 原始 LoRA factors
│   ├── reports\                     完整训练报告（baseline/after/trace/peak）
│   ├── client_export\
│   │   ├── music_jingju\           唱腔 LoRA（adapter_model.safetensors + adapter_config.json）
│   │   └── dit_jingju\             声学 LoRA（同上）
│   ├── probe\                      checkpoint 探针（adapters / reports）
│   ├── live_music.jsonl / live_dit.jsonl          逐 step 训练 trace
│   └── attempt1_live_*.jsonl        第一次（5300 帧）尝试的日志（已终止）
│
├── __pycache__\                 Python 缓存（opt_trainer.cpython-313.pyc）
│
├── 优化设计.md                 优化点分析（O1~O8）与冒烟计划
├── 冒烟测试报告.md              冒烟测试结果与关键发现
├── 双卡利用可行性研究.md         6 种双卡路径评估（推荐路径 C：双任务并行）
├── 双任务并行训练报告.md         300 步双卡并行训练完整报告
└── README.md                    本文件
```

---

## 三、相对 T8 原版的优化（`opt_trainer.py`）

| 编号 | 优化点 | T8 原版 | 本工程实现 |
|---|---|---|---|
| O1 | 歌词 | 空歌词 → `[Instrumental]` | 从 TextGrid 提取真实中文唱词（64/81 覆盖），排除 17 个无唱词样本 |
| O2 | LoRA 挂载 | 只挂最后 1/4/8 层、2 类投影 | 支持任意层（lastN / all / 列表）+ 投影集 `t8` / `full` / `qvo+mlp` |
| O3 | LR 调度 | 常数 lr 3e-4 | warmup（前 10%）+ cosine 衰减 |
| O4 | DiT timestep | U(0,1) 均匀采样 | logit-normal（μ=-0.5, σ=1），聚焦高信息量时刻 |
| O5 | 训练 trace | 每步事件 | 每步写 loss / grad_norm / lr / seconds 到 json，便于对比 |
| O6 | 客户端导出 | 仅 amf 格式（客户端读不了） | 直接导出 `layers.N.mod.lora_A/B.weight` + `adapter_config.json` |

关键参数：
- `--task music|dit`　`--layers last8|last4|all|0,1,23|12-23`　`--proj t8|full|qvo+mlp`
- `--rank 16 --alpha 32 --lr 3e-4 --accumulation 2 --steps 300 --seed 42`
- `--optim adamw --schedule cosine --warmup-frac 0.1 --ts-mode logit_normal`
- `--max-frames 5000`（20GB 单卡 `last8 + rank16 + t8 投影` 的安全帧数上限）

---

## 四、快速开始

### 1. 环境准备

```powershell
# 清除 CUDA_VISIBLE_DEVICES（用户环境变量=1，否则进程只能看到 1 张卡）
Remove-Item Env:CUDA_VISIBLE_DEVICES

# PY = ACE Music 运行时 venv 的 python.exe
# 例如：C:\Users\Administrator\AppData\Local\acemusic\runtime\<hash>\venv\Scripts\python.exe
```

### 2. 数据准备（如需重建）

```powershell
# 提取唱词 → 生成清单 → 切分长样本 → prepare
& $PY tools\extract_lyrics.py
& $PY tools\split_long_v3.py
& $PY tools\make_jingju_recordings.py
& $PY tools\prepare_jingju_datasets.py
```

### 3. 训练（推荐：路径 C 双任务并行）

```powershell
# 终端 1：music（唱腔旋律 LoRA）在 GPU0
& $PY opt_trainer.py --home "F:\ace lora\FLASH TRAIN\jingju_lib" `
  --models "F:\ace lora\FLASH TRAIN\models" `
  --dataset d73c9fbb58ae4e12a3f61afd385d731e `
  --task music --device cuda:0 --steps 300 --rank 16 --alpha 32 `
  --layers last8 --proj t8 --lr 3e-4 --accumulation 2 --seed 42 `
  --optim adamw --schedule cosine --warmup-frac 0.1 --max-frames 5000 `
  --out-root "F:\ace lora\FLASH TRAIN\runs_dual"

# 终端 2：dit（声学/伴奏 LoRA）在 GPU1，同时启动
& $PY opt_trainer.py --home "F:\ace lora\FLASH TRAIN\jingju_lib" `
  --models "F:\ace lora\FLASH TRAIN\models" `
  --dataset 5c6c88bd83a4403f9e2fa81338032806 `
  --task dit --device cuda:1 --steps 300 --rank 16 --alpha 32 `
  --layers last8 --proj t8 --lr 1e-4 --accumulation 2 --seed 42 `
  --optim adamw --schedule cosine --warmup-frac 0.1 --ts-mode logit_normal --max-frames 5000 `
  --out-root "F:\ace lora\FLASH TRAIN\runs_dual"
```

### 4. 客户端挂载

在 **ACE Music V1 Flash 客户端选择「Flash 引擎」**，创作页 Load LoRA 分别加载
`runs_dual\client_export\music_jingju` 与 `runs_dual\client_export\dit_jingju`（可同时挂载）。
建议起始强度：music 0.6–0.8 / dit 0.4–0.6。

---

## 五、已验证结果

| 阶段 | 结果 |
|---|---|
| 冒烟测试（3 样本） | 全部通过：music / dit 训练 loss 下降，客户端 `read('flash')` 解析成功 |
| 优化对比 | last8+t8 loss 4.7386→4.4858；last4+full 4.5196（优于 last4+t8 4.5849） |
| 双卡并行（52 样本 × 300 步） | music 4.7386→**4.2235**（↓10.9%）；dit 0.05388→**0.03843**（↓28.7%）；约 1.7× 吞吐 |
| 显存边界 | 20GB 单卡 `last8 + rank16` 安全上限约 5000 帧（~200s）；全 24 层/16 层会 OOM |

> 说明：上述为「测试训练」，用于验证可行性与学习信号，不代表最终风格质量。风格学习需数百~千步并设 validation 集，配合主观盲听 + 客观指标（F0 / 颤音 / 频谱）评估。

---

## 六、详细文档

- [优化设计.md](优化设计.md) —— 优化点 O1~O8 的数据依据与冒烟计划
- [冒烟测试报告.md](冒烟测试报告.md) —— 端到端验证、客户端兼容性、关键发现
- [双卡利用可行性研究.md](双卡利用可行性研究.md) —— 6 条双卡路径（A~F）评估，推荐路径 C
- [双任务并行训练报告.md](双任务并行训练报告.md) —— 300 步双卡训练的数据准备、曲线、显存探测、产出清单

---

## 七、注意事项

1. **启动前清除 `CUDA_VISIBLE_DEVICES`**，否则两个进程都只能用 GPU1。
2. **歌词必须非空**：空歌词会被当作器乐，训不出京剧唱腔（见 O1）。
3. **帧数上限**：`--max-frames 5000` 是 20GB 卡的安全线；超过会 OOM 或卡死（详见双任务并行报告）。
4. **编码器资产许可**：`flash-audiotok-v1` / `ace_spec_encoder_v2` 为非商业研究许可；CompMusic 京剧数据为 CC-BY-NC 4.0。
5. `__pycache__` 为 Python 缓存，可安全删除；`t8` 目录为第三方源码，不建议改动。
