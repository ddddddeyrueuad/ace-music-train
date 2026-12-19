# ACE Music V1 Flash 独立 ComfyUI 节点路线图

**2026-12-14 · v1.3.0**　[验证记录](VALIDATION.md) 包含 RTX 5090 Laptop 实机显存换出、回载和输出比对结果。主进程使用压缩 INT4、INT8 语言模型投影，SheetSage2 可直接在 ComfyUI 中转谱。

**2026-12-13 · 训练预研**　[第 9 节](#ace-training) 记录了现有生成存档能支持的微调实验、外部录音的编码缺口和原生 ComfyUI 接入计划。已完成数据检查，尚未启动训练。

**2026-12-12 · v1.1.14**　[重做与存档恢复](CHECKPOINT_CHECKS.md) 记录 20 轮原生操作与故障测试。修正精确切点提前一档、换行差异误拒绝乐谱、错误前缀产生失败记录、暂停写谱后丢失已发布内容的问题。恢复前检查文件完整性、声道、生成批次与数值。补充 Windows 子进程提前退出时的错误提示测试。

**2026-12-12 · v1.1.13**　[模型切换与进程复用](ENGINE_CHECKS.md) 记录 20 轮原生节点与接口检查。修复无效参数变化触发重载、草稿缓存不全导致误卸载、冷启动导入音频受阻、重复保存设置打断任务，以及启动失败时进程未回收的问题。增加缓存来源校验、并发加载保护与故障恢复测试。

**2026-12-12 · v1.1.12**　[导出与重复保存检查](EXPORT_CHECKS.md) 记录 20 轮原生导出、下载与命令行验证。统一成品和配套 JSON 的读取时点，处理 Windows 保留名、前导点、超长 Unicode 前缀，补测并发写入、中途取消、暂停续作、文件冲突与空下载。保持原生节点端口和示例连线不变。

**2026-12-12 · v1.1.11**　[性能报告与任务恢复](PROFILE_CHECKS.md) 记录 20 轮本地 API 与原生节点联动检查。按开始时间恢复历史报告，清理遗留的运行状态，修复误启动全量测试、报告写入失败影响执行器、异常退出丢失已完成样本，以及性能测试期间并发加载模型的问题。补充历史比较、Markdown 导出和取消后生成验证。

**2026-12-12 · v1.1.10**　[查找歌曲与管理曲库](HISTORY_CHECKS.md) 记录 20 轮原生操作。统一跨行歌词和多语言关键词的匹配方式，修复重复操作导致历史与歌单顺序改变、删除工作区影响时间排序，以及旧存档指向已失效工作区的问题。匹配列表和输出取自同一次查询，补充翻页与序号提示。

**2026-12-12 · v1.1.9**　[后台队列与批量控制检查](BATCH_CONTROL_CHECKS.md) 记录 20 轮原生操作。修复已暂停成员仍显示为运行中、等待单曲被同批任务阻塞、无法提前排队恢复，以及状态保存失败时丢失排队任务的问题。补测恢复和重做期间的中断与启动失败提示。

**2026-12-12 · v1.1.8**　[模型检查、加载与释放](RUNTIME_CHECKS.md) 记录 20 轮原生节点检查。补上配置和权重文件头检查，排除损坏的自动候选。统一显存参数的数值处理，修复无效显卡编号误选和释放后预热状态残留。环境检查可连接加载节点的运行配置。

**2026-12-12 · v1.1.7**　[乐谱编辑、预览与导出检查](SCORE_CHECKS.md) 记录 20 轮原生队列复测。修复行内声部错位、休止时值丢失、反复段漏播、和弦重复起音、变速与调号变化被忽略。检查编辑稿回退、翻页、导听音高、MIDI 和 MusicXML。

**2026-12-12 · v1.1.6**　[音频与封面检查](MEDIA_CHECKS.md) 记录四组采样率下的 20 轮原生操作。修复微弱采样丢失、非标准采样率时长偏移、异常浮点录音入库、封面方向与重复保存，以及 Windows 文件占用导致的缓存重建失败。

**2026-12-12 · v1.1.5**　[提示词、采样和改编检查](PROMPT_CHECKS.md) 记录 20 轮原生队列操作。修复语言与关键词误匹配、重复标签、收藏分类丢失和 Windows 文件占用时的导出失败。补测采样与乐谱校验、歌词继承和替换。

**2026-12-12 · v1.1.4**　[本轮曲库检查](LIBRARY_CHECKS.md) 覆盖旧存档导入、历史分页、工作区、歌单和音频与谱面导出。校验录音长度与检查点，按存档报告故障。补测批量控制和中断恢复。

**2026-12-12 · v1.1.3**　[分支、导出和启动恢复检查](BRANCH_CHECKS.md) 记录 20 轮原生队列操作。修复了指定模型目录失效、部分异常消息导致调用挂起、重复入队事件和重做分支请求参数错误。

**2026-12-12 · v1.1.2**　[20 轮队列复测与修复记录](RECHECK.md) 涵盖重复转谱、历史重开、暂停后停止、排队任务恢复以及第二页乐谱试听。补测工作区写入失败、损坏封面及单曲检查点异常。

**2026-12-12 · v1.1.1 修复版**　[本轮问题与复测记录](BUGFIX.md) 覆盖任务入队、停止和恢复、曲库历史、批量导出及异常存档。沿用原有 21 个节点和 17 组示例，08 和 09 增加适合各自用途的筛选条件。

**2026-12-12 · v1.1.0 原生节点版**　完成 [20 轮检查](AUDIT.md)，实测 21 个 ComfyUI V3 节点及 17 组工作流。交互统一为宿主输入、连线、预览、保存和队列。已撤除旧的网页、弹窗、菜单和独立前端资源。安装与操作见 [README](README.md)，设备和验证条件见 [验证记录](VALIDATION.md)。

前七节记录最初 1 个子 Agent 的 20 轮只读调研、来源和原定验收目标，第八节记录实施过程。早期关于自建编辑器和页面的描述仅用于保留设计历史。新版用 ABC 文本编辑和原生图像、音频预览替代页面交互。原生录音由 RecordAudio 节点提供，性能测试保留本机 API。

## 1. 目标与结论

让用户在 ComfyUI 内从描述、歌词、乐谱或参考音频开始创作，能边生成边听、修改乐谱、从指定位置重做、管理版本并导出。本方案将“独立”定义为一个可单独安装的自定义节点包。目标是备齐权重和本地运行环境后可断网使用，无需另开 ACE 桌面端、Rust 服务或安装其他自定义节点包。插件可管理隔离的本地推理进程。

- **首选方案**　固定官方 Python 推理核心版本，节点包自管后台进程、会话和工作目录。先验证原始 HF 目录能在本机离线生成，再做流式、分支和界面。官方服务只作行为对照。
- **复现范围**　以官方本地应用、CLI 和 API 的可观察行为为主，补齐官方 Space 的录音、实时试听与示例工作流。维护功能也列入验收。桌面托盘、安装器、Web 页面、CLI、HTTP 和 Agent Skill 分别映射到插件设置、工作流、ComfyUI 队列及调用文档。是否另做同名外壳或兼容原 HTTP 路径留作独立范围项。
- **关键限制**　只有音频的参考曲要先转成 ABC 谱，依赖另行授权的转谱模型。原始 PCM 与导出母带不同。暂停和重做需要生成状态，单独一段音频无法恢复原来那次采样。
- **完成判定**　下文 F01–F16 全部有对应工作流、输入样本、可复查结果和失败用例。平台及可选组件分别标注实测状态。各项验证范围见第八节和验证报告。

### 固定对照版本

| 资料 | 本次核查版本 | 用途 |
|---|---|---|
| [Hugging Face 权重与模型卡][hf] · [组件清单][cfg] | `5d871e92f030e22ff9f2f8b1c61c78ffc7de6549` | 文件、精度、许可和模型目标 |
| [官方源码][git] · [与 v0.1.0 的差异][diff] | `54cc0996633b726a1d01c7cec9e05816ef9b758e` | 行为基线。发布标签 v0.1.0 指向 `43ceef1d`，安装包与本次源码不能混记 |
| [官方 Space][space] · [演示入口][spaceapp] | `751e3bbaee1c0e7bfa7aed04d47dd8c08b2a3309` | 演示交互、参考录音与流式输出 |
| [ComfyUI 源码][comfy] · [内置 Flash 节点][native] | `35415aed11de69d5aee991790e29648e3dabfacd` | 宿主接口与已有功能对照。未核实用户实际安装版本 |

后续对比要同时保存以上版本、实际文件散列、后端、精度、设备、驱动、循环深度、批次、并发和最终生效参数。若不同来源有冲突，面板行为查前端，计算行为查执行路径，实际效果以同配置跑测为准。

## 2. 子 Agent 的 20 轮调研记录

每一行记录一次独立问题及所查证据。末列是未来的验证工作，未执行上游测试。链接固定到本次查阅的源码，主 Agent 的额外交叉检查见第 4–7 节。

| 轮次 | 问题与查证动作 | 查证结果 | 后续验证 |
|---|---|---|---|
| 01 | 对照[模型卡][hf]与[程序库][git]，确认复现对象 | Flash 是供本地运行的版本，模型卡标称支持 30 种语言、器乐、最长 10 分钟、48 kHz 立体声、流式及乐谱控制。 | 用本地权重测成曲，云端产品表现另计。 |
| 02 | 枚举[文件树][tree]，核对[配置][cfg] | 一种完整 LM 加 DiT、解码器构成基础集合。LM 循环权重、两套分词资源和可选草稿模型需分别检查。 | 缺文件、错版本、离线冷启动。 |
| 03 | 分读[模型许可][lic]、[代码许可][apache]与[第三方清单][ack] | 源码、模型材料、转谱权重有不同条款，界面署名、再分发和对外服务分别受约束。 | 发布前按第 7 节逐项复核。 |
| 04 | 比对[提示指南][prompt]、[应用][app]及[示例数据][examples] | 描述必填，歌词可空且支持段落标签。200 条示例中有 40 条器乐，支持按条件筛选、随机和个人收藏。 | 对照中英、多语、合唱、纯标签和空歌词。 |
| 05 | 追踪[提示模板与码表][contract]及[生成预算][stages] | 合计 4096 字符校验后模板还有一次截断。音乐码取自连续 32,768 个 ID，25 Hz，长度预算向下取整，可能提前结束。 | 测边界字符、分数秒、自动时长和提前结束。 |
| 06 | 比对[计划解析][stages]、[条件构建][conditions]与[接口][api] | 计划含描述、速度、调性、拍号、时长和语言。缺语言时有歌词走 py3langid，器乐用 zxx。内部支持只出计划。 | 覆盖计划解析失败、重试和坏谱回退。 |
| 07 | 对照[网页控件][html]、[CLI][songs]、[参数校验][opt]与[求解器][solver] | 网页及 CLI 默认纯音频，Python 默认带谱。三阶段采样各有独立默认值。 | 显式传入模式及完整有效参数，对比不同入口。 |
| 08 | 查[翻唱路径][cover]、[转谱代码][trans]和两份模型卡 | 有谱可直接跟谱，无谱须先经 [SheetSage2][sheet] 和 [MERT][mert]。显式音乐参数优先于谱头。 | 对照两条路径，核查转谱缓存、时长、歌词及依赖缺失。 |
| 09 | 核对[循环配置][loop]与[基准后端][tf] | 24 层权重按 8 + 8 × 深度 + 8 运行，默认两次循环。草稿读取层和缓存随深度变化。 | 深度 1、2、3 分别加载，测试草稿不匹配时回退。 |
| 10 | 检查[窗口说明][how]、[时间线][timeline]与[管线][pipe] | 固定窗 768 帧、重叠 256、推进 512。重叠范围与重算尾帧是两个量。另有自适应与整曲路径。 | 测短尾、奇数帧、窗边界及接缝连续性。 |
| 11 | 追踪[会话分支][session]、[网页调用][webapp]和[恢复测试][tsession] | 时间重做需原音乐码游标并向下对齐 80 ms。小节重做需原谱前缀。编辑或外来谱重新立项。 | 保留原曲，逐样本比较切点前数据，重启后续作。 |
| 12 | 对比[无服务入口][generate]、[执行器][engine]和[协议][proto] | Python 可独立运行。简化入口固定音频等选项，完整执行器另需接管队列、状态、文件和进程监督。 | 在无外部服务与无网环境中完成任务并释放子进程。 |
| 13 | 交叉检查[依赖][py]、[安装说明][install]、[后端选择][backend]与[硬件策略][plan] | 平台依赖分化，8 GB 档文档和选型代码有差异，4/6 GB 数据含估计或模拟。 | 以实际可用显存和设备实测记录支持等级。 |
| 14 | 逐个查 [PyTorch][torchdit]、[MLX][mlxdit] 和 [C++][cpp] 的 DiT 调用 | 通用 CFG 范围 1–20，PyTorch 只接受 1，C++ 调用未下传 scale，MLX 有引导计算。 | 对不支持的值执行明确拦截，核实不同采样器的前向次数。 |
| 15 | 查[听感处理][audio]、[封面][art]、[上传][upload]及[乐谱导出][export] | 试听和母带分开，封面由种子及音频计算。MIDI 和 MusicXML 转换工具需额外提供。 | 查文件头、位深、响度、元数据与转换失败。 |
| 16 | 对照[桌面端][desktop]、[页面][app]、[曲库][library]与[接口][api] | 乐谱视图、播放器、项目、提示库、评分、设置、诊断属于完整体验。 | 分别指定工作流、前端面板或宿主等价入口。 |
| 17 | 跟踪[队列][daemon]、[分组][engine]与[并发测试][tgroup] | 批量与并发独立，后端限制同时运行数。固定种子按序递增，随机种子逐首抽取。 | 检验变长列表、单曲中断、同组失败及事件归属。 |
| 18 | 查 [ComfyUI V3][v3]、[音频节点][caudio]与[列表语义][lists] | 自定义类型承载会话，标准 AUDIO 负责宿主互通。变长歌曲宜按列表传递，仅谱模式单独输出。 | 原生试听、保存、取消、缓存与前端预览。 |
| 19 | 查[内置节点][native]及[文本编码器][ctext] | 已有 Flash 写谱、条件编码、空 latent 和弃用采样节点。内置深度上限、语言回退和计划输入与 ACE 有差异。 | 检查同装无冲突、节点名独立、旧工作流仍可用。 |
| 20 | 对照[性能方案][profile]、[复现说明][repro]、[实模型用例][real]及[音频回放检查][replay] | 可将计划、乐谱、音乐码、固定噪声 DiT、解码、全链路和界面分层对照。 | 保存基线、产物与 JSON/Markdown 报告，再确定误差与性能阈值。 |

## 3. 功能覆盖与验收矩阵

已采用统一的 `AMF_` 注册前缀。一条快速生成路径和可单独连线的专业节点共享同一引擎。下表列出功能归属，组合名称表示一组入口，不限定最终节点个数。验收依据为[本地应用][app]、[命令行][cli]、[API][api]、[转谱指南][cover]及[官方演示][space]。

| 编号 | 功能入口 | 复现内容与验收方法 |
|---|---|---|
| F01 | 模型管理、加载与释放 | 检测硬件，自动推荐或手动选模型根目录、设备、精度、后端、深度和显存策略。显示缺件、下载大小、校验、取消续传、预热进度及失败原因。离线启动不联网，卸载只回收本插件进程。 |
| F02 | 提示词与示例库 | 200 条按编号、语言、风格、类别和关键词筛选，随机、预览、标签追加、复用。个人提示词保存、去重、编辑、改名和删除。验证中文换行、空歌词与标签保留，删除提示词不影响成曲。 |
| F03 | 快速生成、计划 | 描述加可选歌词出 48 kHz 双声道。纯器乐、多语演唱、分段歌词、合唱提示、自动或指定长度。输出原始请求、实际种子、计划和阶段耗时。另测只生成计划的内部路径。 |
| F04 | 高级条件、采样 | 测试 BPM、调性、拍号、三阶段采样、求解器、步数、引导、接缝重算、循环次数、草稿加速。对比请求与实际生效值，后端不支持时明确禁用或报错。 |
| F05 | 写谱与按谱生成 | 分开支持纯音频、先谱后音频、只出谱、外部 ABC 配乐。仅谱任务可独立结束并保存文本。原谱接着生成和改谱另起一曲都能追踪来源。 |
| F06 | 乐谱编辑器 | 支持 .abc 导入、ABC 文本应用、五线谱、钢琴卷帘、音符增删拖动、单独试听、播放定位与按小节重写。多声部按共同完整小节刷新，编辑后再打开谱面一致。 |
| F07 | 参考音频、转谱、翻唱 | 接受原生 AUDIO、本地文件、库内曲目、浏览器授权录音。已有谱直接复用，否则检查并运行转谱环境、缓存谱和警告。原曲长与歌词可沿用或覆盖。测同谱换风格与缺依赖路径。 |
| F08 | 批量、队列 | 区分一次出几首与真实并发。每首独立 ID、种子、状态和输出，按输入顺序返回。测长短不齐、部分失败、同组一首暂停和不兼容配置排队。 |
| F09 | 进度与实时播放器 | 计划预览、ABC 增量、LM/DiT/解码计时、首包、可播秒数、日志及告警。播放、暂停、回退 10 秒、从头、上下首、定位。长曲结束前须可听，断线重连不重播已消费区间。 |
| F10 | 会话控制与恢复 | 查询、暂停、恢复、停止保留片段、宿主中断、重新打开历史、旧状态导入与完整性验证。重启不自动重复生成，损坏的文件保留并报告。 |
| F11 | 时间点重做、小节重做 | 输入会话与秒数或原谱前缀，输出新版本、实际切点及来源。新种子可选。核对截点前原始 PCM、原曲数据和重做后的谱面，拒绝越界及伪造前缀。 |
| F12 | 音频、乐谱与元数据导出 | 音频可接原生 PreviewAudio、SaveAudio，另按官方母带流程保存 WAV、FLAC、MP3。ABC 直接保存，可选 MIDI 和 MusicXML，保存计划、参数和版本记录。无音频的任务仅导出已有资产。 |
| F13 | 歌曲库与项目 | 搜索标题、描述、歌词、种子，分页、排序、列表和封面视图、评分、改名、复用参数。工作区与播放列表增删改、成员移动。导入时读取标签，允许编辑上传曲目的描述及歌词。 |
| F14 | 曲目封面 | 由种子与音频生成封面，支持 PNG、JPEG、WebP 替换及 IMAGE 输出。分支保留标题和工作区，评分与自定义封面不串到新版本。 |
| F15 | 设置、诊断、性能测试 | 模型和音频目录、启动配置、就绪状态、日志、空闲重载、停止、重连、多语言。性能测试支持默认四曲、可选十曲、全矩阵、停止、历史比较与 JSON/Markdown 报告。 |
| F16 | 自动化与等价入口 | 提供简单、专业、只写谱、改谱、翻唱、批量、恢复与重做等可导入工作流及 ComfyUI API 调用说明。复现 Space 的图式创作、CLI 的提交/查询/导出、Agent 的可脚本调用。桌面托盘与关闭行为映射到驻留、释放及重新连接策略。 |

**范围辨析**　翻唱按谱换编曲，不能据此承诺克隆原唱音色、分轨、任意音频无缝续写、局部区间修补、自动写词、训练或 LoRA。ACE-Step 1.5 的参考音色节点有独立的模型条件。上述能力若另有来源，需补证据后再列为 Flash 功能。

## 4. 影响复现结果的参数与分支

### 模式、输入与采样

| 用户选择 | abc | music | 后续行为 |
|---|---|---|---|
| 音频，拟作默认 | false | true | 写计划后直出音乐码，对齐网页和 CLI |
| 乐谱加音频 | true | true | 写计划与 ABC，再按谱生成 |
| 仅乐谱 | true | false | 输出计划与 ABC，在写谱后结束 |
| 跟随指定谱 | true | true | 传入 `score`，新计划使用给定谱，不重新写谱 |
| 仅计划，实验入口 | false | false | 源码在计划完成后退出，须先跑通保存与返回路径 |

[参数层][opt]缺省 `abc=true`，故各入口必须显式传两个布尔值。音乐计划的可覆盖字段为 `bpm`、`keyscale`、`timesignature` 和 `duration`。BPM 网页为 1–300，Python 接受 0.08–300。拍号需保留原输入，另测数字、4/4 和 6/8。语言由计划或歌词决定。将输入 YAML 计划作为 ComfyUI 兼容扩展单独评估。

- **文字**　去首尾后描述加歌词不超过 4096 字符，纯标签歌词归入器乐。按[模板][contract]同时统计包上标题后的长度，发生二次裁剪时指出丢失位置。按[阶段实现][stages]保留计划重试记录，单次计划上限 1024 token，最多尝试 5 次，ABC 上限 8192 token。
- **时长**　`duration` 与 `max_duration` 留空代表自动，显式值至少 0.08 秒、超过 600 取 600，目标再受上限约束。自动计划的条件时长先应用 30 秒下限再受用户上限约束，音乐码预算按目标或上限乘 25 向下取整，最高 15,000。返回实际样本数与秒数，避免用目标时长填充尾部。Space 的默认 60 秒、上限 240 秒来自[演示入口][spaceapp]。
- **谱面**　给定谱需 `K:` 头和含音符或休止符的完整小节，保留至最后有效小节线。能解析的 Q、K、M 提供速度、调性和拍号分子，显式设置优先。自动写谱未闭合时保留完整小节并告警。完全无可用小节时，仅谱任务报错，带音频任务可退回无谱生成。对照[谱面处理][stages]和[编辑器][editor]。
- **种子**　负数或省略时逐首随机抽取 32 位值并回传，固定种子按批次序号递增。面板按官网限制每批 1–8 首，服务层只检查归一化后的数量为正。并发 1–4，默认 1，有效值受 `max_batch` 限制。分阶段驻留模式并发为 1，兼容请求可合组解码。不同设备、后端、并发组合不承诺同种子同波形。

| [三阶段采样][opt] | temperature | top_k | top_p | penalty | window |
|---|---:|---:|---:|---:|---:|
| plan | 1.0 | 30 | 0.9 | 1.0 | 0 |
| abc | 0.7 | 30 | 0.9 | 1.005 | 100 |
| music | 1.0 | 100 | 0.95 | 1.2 | 50 |
| 可调范围 | 0.05–2 | 1–1000 整数 | 0.01–1 | 1–2 | 0–100 整数 |

`window=0` 关闭窗口重复惩罚。乐谱刷新 `score_batch` 为 4 或 8 小节，默认 4。默认 `ab3` 15 步对应 16 次前向，`euler` 与 `euler16` 缺省 16 步，`euler50` 缺省 50 步，可设 1–100 整数。CFG 默认 1，按第 14 轮的后端差异开放控件。每次保存实际求解器和步数。

### 音频、翻唱与分支

1. **流式生成**　默认对齐[服务启动参数][daemon]的固定窗。每帧为 128 维 latent 和每声道 1920 个采样点。首窗 30.72 秒，后续重叠 10.24 秒、新增 20.48 秒。尾部 `redo` 可取 12、16、32 帧，默认 16。按[计算管线][pipe]发布首包和稳定区，保留跨窗混合及解码尾裁 0/480 点。禁止直接拼接整窗。关闭 `streaming` 在音乐码结束后整曲渲染。开启 `staged` 则先让 LM 退出再加载音频模型，仍可分窗渲染，不能同时写码和试听。
2. **音频导入与转谱**　[上传路径][upload]将单声道复制为双声道，多声道取前两路，重采样至 48 kHz。WAV/FLAC/MP3/Ogg 首选 libsndfile，其他格式测试 FFmpeg 回退。文件保留标题、描述、歌词标签，AUDIO 输入另接元数据。可复用同一音源和模型版本的 ABC 缓存。需要转谱时单独检查 Python 3.10/3.11、FFmpeg、两个模型的访问资格及显存。先试听和校正转写结果，再按新描述生成。默认沿用原时长和可用歌词，允许改词、清空和改时长。
3. **从时间点重做**　[Session.fork][session]要求存在音乐生成游标，切点不超过已提交音频。取不大于请求时刻的偶数帧。实测 30 秒对应第 750 帧，切点为 30.00 秒。29.99 秒才会向下取到 29.92 秒。比对保留区域用未重新调整响度的 PCM。上传文件缺少原始采样状态，引导到转谱流程。
4. **从谱面重做**　仅原谱完整前缀走 `fork_score`。从未经修改的原谱生成音频时，按[网页实际调用][webapp]传原谱前缀并启用音乐。修改、导入或转谱得到的 ABC 作为 `score` 新开任务。记录来源和切点，不覆写旧版本。
5. **试听与保存**　预览用已提交的交错小端 float32 PCM。默认成品按[官方母带][audio]以 −16 LUFS 为目标做增益和 4 倍过采样软削波，另可取原始 PCM。WAV/FLAC 为 24-bit，MP3 为 320 kbps。原生保存节点仅测兼容，官方规格由独立导出入口负责。ABC 无需转换器，MIDI 与 MusicXML 分别检测 `abc2midi` 和 `abc2xml`，检查返回文件有效性。

## 5. 独立节点怎么接入

### 路线选择

| 方案 | 能复用的部分 | 取舍 |
|---|---|---|
| 插件管理隔离环境中的官方 Python 执行器，首选 | 计划、ABC、音乐码、窗口、解码、检查点、翻唱和媒体操作 | 需按[执行器协议][proto]补齐进程监督、队列、曲库与配置。协议是内部接口，固定版本并加兼容测试。 |
| 直接使用 Python Session 与 Pipeline，备用 | 省去执行器外层协议，便于首个离线样例和定位异常 | [独立示例][generate]固定了音乐模式、窗口和部分采样值。若改走此路，仍须补齐事件、分组、恢复及媒体管理，不能原样包装命令行。 |
| 宿主内置 Flash 路径，对照或互通 | [写谱、音乐条件和空 latent][native]、[DiT][cmodel]、[仅解码音频模型][csd] | 内置 `SampleAceMusicFlash` 已标记弃用。深度控件放宽至 20，缺失语言可能回退 en，并支持外部计划。先做差异测试，保留原节点，避免同名覆盖。 |
| 官方本地 HTTP 服务，验收对照 | 直接观察官方状态、曲库、事件和导出 | 独立包运行时不依赖此服务或其端口。仅在对照环境读取[接口行为][api]。 |

### 节点与连线建议

| 拟定节点或面板 | 输入 → 输出 | 设计约束 |
|---|---|---|
| `AMF_Load` / `AMF_Release` | 模型目录、硬件配置 → 运行时句柄、诊断 | 延迟加载，按配置复用。工作流只保存选择项，不序列化进程或显存对象。 |
| `AMF_Prompt` / `AMF_Sampling` | 文本、示例或历史、参数 → 可复用生成配置 | 快速节点可直接填文本，专业配置可接线覆盖，保存归一化结果。 |
| `AMF_Generate` | 运行时、配置、可选 ABC → AUDIO、ABC、计划、实际种子、时长、会话 | 默认单节点可出歌。按需接模型加载器。每首结果均能定位到自己的会话。 |
| `AMF_WriteScore` / `AMF_ScoreEditor` | 运行时与配置，或谱面 → ABC、计划、来源与编辑状态 | 仅谱工作流接文本预览与导出，不返回伪造静音。编辑结果能在无浏览器的队列中重放。 |
| `AMF_Transcribe` / `AMF_Cover` | AUDIO、文件、库中会话或谱 → ABC、时长、来源及新曲 | 先检查是否已有谱，按需调用转谱器，保留无转谱依赖的直接用谱路径。 |
| `AMF_Retake` / `AMF_Resume` / `AMF_ReadSession` | 会话 ID、切点或谱前缀、新种子 → 版本、状态与结果 | 在恢复前核验模型版本、精度、循环深度和存档。区分暂停后续做与另开版本。 |
| `AMF_Export` / 曲库、播放器、性能面板 | 会话、格式、目标名称 → 文件、封面、报告 | 保存操作独立于生成，重复导出不触发重算。缺少前端时仍能完成核心工作流。 |

### 宿主与执行器的边界

- **ComfyUI**　按 [V3 扩展][v3] 注册独立 ID，通过 [folder_paths][paths] 支持 `ComfyUI/models/ace_music_v1_flash/` 和外部模型根目录。整套目录用相对路径识别，禁止混合不同版本的分词器与权重。插件导入时不下载、不改宿主依赖、不常驻 GPU。
- **进程**　控制端负责输出根目录锁与进程生命周期。Windows 参考[监督器][supervisor]，先将进程纳入 Job Object，再发 `supervised` 首条确认。Unix 分配独立进程组，避免进程退出影响宿主。UTF-8 JSONL v1 单条上限 4 MiB，标准错误流走日志，PCM 与张量走文件。先交换 `hello`，检查就绪与能力，按需唤醒和预热，再执行 `normalize`、`normalize_next`、`start`。结束时请求 `shutdown` 并等待回收。
- **状态**　按任务、尝试次数和递增序号隔离事件，丢弃旧事件、识别缺号，整组 `idle` 后才重用执行槽。暂停请求经 `cancel` 到达安全点，停止则把已完成的片段作为终止结果。中断按钮走即时控制通道，不能排在生成任务后面。按[官方状态机][daemon]单测排队中取消，明确报告是否真正撤销。
- **恢复**　持久化会话索引、版本关系、事件与用户资料，和引擎的 `compute-*.npz`、`audio.f32` 分开。采用独立目录，不与运行中的官方库共写。重启后先校验已提交样本数 × 8 字节、游标与 latent，检查旧版 `state.npz`，异常时不截断原文件，不擅自重跑。恢复前后的缓存键包含模型指纹、有效配置、种子、输入谱与音频内容、会话版本。随机任务和有副作用操作不得命中旧结果。
- **音频与界面**　交错 PCM 的 `[T,2]` 转 float32 `waveform [1,2,T]`，`sample_rate=48000`。以[宿主音频实际读写][caudio]的 `sample_rate` 为准，注意该版[类型声明][caudiotype]写为 `sampler_rate`。变长批量按 [V3 列表输出][cio]逐项对齐会话和元数据。600 秒双声道 float32 约 220 MiB/首，批量优先以会话句柄延迟读入。采用[前端扩展][js]和[定向消息][ws]发进度与样本范围，由播放器分段拉取已提交内容。隔离客户端和工作流的访问，禁止任意路径读取。最终 AUDIO 在节点完成后交给下游。
- **对照条件**　官方 HTTP 的普通 JSON 请求上限为 64,000 字节，上传音频 300,000,000 字节，单次 PCM 最多 32 秒，事件单页至多 256 条，曲库每页 20 首。见[路由][routes]与[接口说明][api]。这些是对照服务约束，单独测试长谱、分页和断线，不将其误算为模型上限。

## 6. 模型、运行环境与本机优先顺序

**调研时本机盘点**　Windows 11 x64，NVIDIA GeForce RTX 5090 Laptop GPU，显存总量 24,463 MiB，驱动 617.14，系统可见内存约 63.5 GiB。显存总量落入[官方 24 GB 档][plan]。开发时已按剩余显存验证共享场景，不能套用桌面版 RTX 5090 的首声数据。

| [HF 文件清单][tree] | 文件体积约值 | 预检重点 |
|---|---:|---|
| 根 `config.json` | 很小 | 标识、组件、精度、深度、固定版本及文件散列 |
| `lm/` 或一个量化目录 | BF16 3.66 GiB，INT8 2.46 GiB，INT4 1.84 GiB，FP8 2.38 GiB，MXFP8 2.42 GiB | 每种保留完整子目录，包括模型、配置、tokenizer、模板、`loop/config.json` 与 `loop/weights.safetensors` |
| `dit/` | 5.49 GiB | 配置、`weights.safetensors`、`tokenizer/`。核查第 18–23 层各三项 refiner 张量及类型、形状 |
| `decoder/` | 0.68 GiB | 解码器配置与权重，验证声道、频率、尾裁 |
| `drafter/` | 2.90 GiB | DSpark 草稿模型。按后端、主模型、精度和深度匹配，另计派生缓存 |

以上按 HF 固定版本文件元数据汇总，BF16 基础集合约 9.83 GiB，加草稿约 12.73 GiB，均为磁盘体积，不含 Python 环境、转换缓存、生成文件或转谱资源。[Space 说明][space]有忽略 18 个 refiner 张量的兼容注记，但本次[上游加载代码][tower]和[校验器][refiner]已实际处理这些权重。按源码严格校验，缺项、部分缺失和错误类型均须测试，禁止忽略加载错误。

| 测试顺序 | 设备与后端 | 需要检验的事项 |
|---|---|---|
| 1 | 本机 Windows NVIDIA | 先用 BF16、深度 2、单首、无草稿，以 Transformers LM 和 PyTorch 音频建立可诊断基线。再测官方优先的 vLLM + PyTorch、启用草稿、不同并发和显存竞争。 |
| 2 | NVIDIA Windows / Linux 低显存及量化 | 对照 10–20 GB 的 INT8、8 GB 的 INT4 及 Ada FP8、Blackwell MXFP8。运行时校验支持度与实际回退。测试 KV 缓存、显存占比、词表拆分、半精度解码、低显存交替驻留和 staged。8 GB 档代码默认不分阶段，安装页列出分阶段方案，两者均测。 |
| 3 | Apple silicon、AMD | MLX 验证加载时量化、草稿、空闲时 4/8/16 位切换与失败回滚。AMD Windows 验证 ROCm + nanoVLLM，Linux 验证 ROCm vLLM 与可选 nanoVLLM。检查草稿开关是否生效。 |
| 4 | 其他运行环境 | C++ 需匹配的本地程序和转换后的 GGUF，分别测 CPU、Vulkan、Metal。摩尔线程 MUSA 走[专用手动配置][musa]。无硬件时只登记待测，不标注已支持。 |

依据[依赖清单][py]和[后端说明][backends]，上游 Python 要求 ≥3.12，Windows vLLM 路线采用 Python 3.13、CUDA 13 社区构建、vLLM 0.33.0 与 Torch 2.14.0。主环境、转谱环境和 ComfyUI 分离。核对锁文件、安装来源和二进制兼容性，再做版本选择。读取可用显存后给出建议，允许降精度或分阶段，不静默替换模型或卸载其他工作流的模型。

## 7. 许可与发布前检查

以下为对照清单，发布及商用以实际采用版本的许可全文为准。

- [官方代码][apache]采用 Apache-2.0。保留版权、许可和适用的修改说明，分开核查 [abcjs、C++ 等第三方组件][ack]及示例素材。默认发布节点代码和模型获取说明，不内嵌权重。
- [模型社区许可第 3–5 节及附录][lic]单独适用。向外提供使用模型的插件时，在生成或播放界面持续显示清晰可点击的 [ACE Music](https://acemusic.ai)，项目主页、下载或市场页和已有的关于页同时显示。无界面的入口按许可在帮助或版本输出及文档中注明。分发许可材料前核查随附协议、NOTICE、改动标识、使用条款和可接受使用政策。
- 许可按过去 12 个月合并营收等口径计算 50 万美元门槛。首次超过时有 30 天内书面通知及既有用途 90 天过渡规定。以音乐或音频生成为主要目的向他人提供服务，另有与营收无关的书面许可要求及特定例外。发布方式确定后需逐条复核，另查对用输出训练其他模型的限制及输入、输出权利。
- [SheetSage2][sheet] 与 [MERT-v2-FullSong][mert] 模型卡均标注 CC BY-NC 4.0。作为独立可选组件说明用途及限制，不默认捆绑。用户自备有权使用的 ABC 可直接走按谱生成，无需加载转谱模型。

## 8. 实施进度与验证范围

实现已落地。原定各阶段的验收范围比本机能覆盖的范围更广，尤其是硬件矩阵、全量性能测试和长时间运行。这里分别记录交付物和实测范围。

| 阶段 | 已交付 | 已做的验证 |
|---|---|---|
| M0 | 独立 Python 执行器、锁文件、硬件检测、权重清单与进程监督 | Windows 启动、BF16 生成、INT8 预热、离线加载配置及释放 |
| M1 | 模型、提示词、采样、计划、生成、写谱和导出节点 | 原生预览、保存及 6 秒样曲，200 条示例参数归一化 |
| M2 | 队列、实时 PCM、暂停恢复、停止、事件及重做 | 三首并发、长曲首包、30 秒前缀逐字节比对、重启后回读 |
| M3 | ABC 编辑、渲染、导入、转谱、翻唱与格式转换 | 16 秒参考音频转谱、三首新编曲、浏览器编辑和下载 |
| M4 | 原生曲库、封面、工作区、性能接口、CLI 和本地 API | 两用户隔离、报告读写、17 组原生工作流加载、参数和连线复核 |
| M5 | 可分发压缩包、许可证、安装说明和验证清单 | 本机 Windows NVIDIA 主路径已测。其他平台与可选后端逐项留待实机验证 |

### 原定验收范围

下列内容保留初版设计的目标，不能据此推断每一项均已在真机上跑过。

- **M0　建立参照与独立性验证（F01、F03）**　固定依赖与权重摘要，在隔离环境保存一次官方基线。用同一输入跑无服务 Python 入口和受管执行器，验证 Windows 监督握手、中文路径、冷启动与退出回收。官方服务关闭、网络断开时仍能生成一首可播放的曲子。若执行器监督适配不可行，改用 Session/Pipeline，记录缺口。
- **M1　最短可用工作流（F01–F05、F12）**　载入 → 输入描述和歌词 → 生成 → 原生预览与保存。三种公开模式、指定谱、空歌词、双语、参数边界、随机与固定种子全部有样例。重复加载无多余副本。
- **M2　长曲、流式和会话（F08–F11）**　验证音频连续、分组容量、中断、停止、重启恢复、时间与小节分支。浏览器刷新、ComfyUI 取消以及执行器崩溃时均无重复歌曲或遗留显存占用。
- **M3　谱面与翻唱（F05–F07、F11–F12）**　完成三种乐谱视图、音符编辑、试听、导入与转换。用同一首曲目分别测试原谱、编辑谱及音频转谱。在无转谱依赖的环境中已有谱和基础生成仍可运行。
- **M4　曲库和完整操作（F02、F09、F12–F16）**　完成提示库、曲库、封面、回放、工作区、设置、诊断、性能与调用文档。验证工作流重载、API 无界面运行、多人使用时曲库与事件隔离。
- **M5　兼容性与交付（F01–F16）**　按设备逐项登记通过、失败、未测和不适用。提供安装与卸载说明、依赖锁定、工作流、参数表、故障定位、许可证与测试报告。任一目标功能未验证时明确列出差距，不能宣布全部复现。

### 最小回归集

| 组别 | 样例或操作 | 可检验结果 |
|---|---|---|
| 文本与语言 | 官方示例 001 英文、051 中文、065 日文、161 器乐，加空描述、纯标签、混合语言、4096/4097 字符 | 拒绝空描述与超限，临界裁剪有提示，检查生效歌词、语言、速度、拍号、计划和种子。扩展到 30 种语言各一例，并遍历 200 条示例载入。 |
| 时间与音质 | 显式 0.08、30.68、30.72、30.76、51.20、600 秒及超限，另测自动长度、提前结束与短上限 | 记录实际长度与尾裁，输出双声道且无 NaN/Inf。分窗样本区间无缺口、无重复。以[时间线用例][ttime]单测奇数帧和完整尾部。 |
| 同源数值 | 固定条件、音乐码与噪声比较 DiT，固定 latent 比较解码前后。先记录相同后端重复运行的自然波动 | 保存形状、生成 token 数、原始 PCM、最大绝对误差、信噪比、首包位置和听感。用[上游回放工具][replay]定义指标，跨后端比较统计和听感。 |
| 编辑与恢复 | 将种子设为 42，一次提交三首并申请并发 3。分别在计划、首包、窗间暂停。切于 0、30 秒及越界位置。原谱、改谱、无谱，各做一次分支 | 固定批次种子为 42/43/44，实际并发按能力记录。只有合法前缀能重做，母版保留，已提交区逐样本相等。损坏存档按[边界测试][tengine]拒绝恢复。 |
| 兼容与失败 | 缺 tokenizer、循环权重、refiner、转谱环境或转换器。模拟依赖冲突、占满显存、磁盘空间不足、断连和宿主退出 | 诊断指出组件和补救方式，失效范围可控，旧版本数据不变，能释放本插件资源并重试。 |
| 性能与交付 | [官方性能套件][profile]四曲 01 英、03 中、07 法、10 器乐，编号独立于 200 条提示示例。测试冷/热启动、流式/整曲、并发 1/2/4、可用精度 | 分记加载、预热、各阶段、首个可播样本、总耗时、实际音长、RTF、峰值显存增量和导出耗时。停止后保留部分报告。与同机同配置基线比较，不预填性能承诺。 |

如需复核论文或模型卡排行榜，另按[官方评测复现说明][repro]固定提示、双种子、选样规则及评分器。功能验收与研究基准分别出报告。

<a id="ace-training"></a>

## 9. ACE Music V1 Flash 微调预研与实现

**目标**　先用一条完整存档验证 LoRA 能否学习、保存和回读，再评估曲风、旋律及音色控制。按本次核对的[上游答复](https://github.com/ACE-Music/ACE-Music-V1-Flash/issues/30#issuecomment-7676320803)，公开代码主要用于推理，未提供完整训练流程。[LoRA 支持请求](https://github.com/ACE-Music/ACE-Music-V1-Flash/issues/47)尚不能作为可用训练器。本仓库实现了独立的实验性训练流程。小样本结果见第 9.4 节。

### 9.1 可用数据与限制

按[模型结构说明](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/HOW_IT_WORKS.md)，语言模型（LM）生成编曲计划、可选 ABC 和每秒 25 个音乐码。DiT 结合音乐码、提示词和歌词生成每帧 128 维的音频潜变量，解码器再合成 48 kHz 音频。可从现有 `compute-*.npz` 存档分别取出两个阶段的样本。

- **本机只读抽查**　17 份存档中，12 份含音乐码，11 份完成生成并通过对齐检查，合计 196 秒、4,900 个音乐码，其中 2 份含歌词。另有一份仅 100 个码的暂停记录，已排除。07B《末班电车》长 30 秒，对应 750 个码和形状为 `(750, 128)` 的潜变量。这些数据可验证训练流程，样本量不足以判断泛化或指定歌手的音色还原效果。
- **构建样本**　以 `allow_pickle=False` 读取存档。要求 `lm_complete` 为真、条件前缀存在，且前 N 个音乐 ID 等于 `music_tokens + music_id_range[0]`。检查 `latent` 形状为 `(N, 128)` 且数值有限。保留提示词、歌词、计划、可选乐谱、模型版本和授权来源。去除重复片段，同一首歌及其重做分支归入同一数据集划分，避免验证集泄漏。
- **外部录音**　SheetSage2 能提供 ABC。直接使用 WAV 或 FLAC 监督音乐码预测和声学训练，还需要验证与本模型匹配的音频分词器和潜变量编码器。先核对编码分布、帧对齐与重建质量，再纳入录音。
- **训练授权**　只使用有相应授权的录音、歌声、歌词和乐谱。按[社区许可][lic]第 1、2、5.3 节，本实验只将 ACE 的模型和输出用于 ACE 本身及其衍生模型的微调。其他模型的对照训练另备获授权数据。对外提供模型时另查第 7 节的发布清单。

### 9.2 分阶段实验

首个实验用 07B 存档验证 LM LoRA。若目标仅为写谱，可先用授权的描述与 ABC 配对数据做写谱实验。声学微调单独验证，避免同时改动两个模块而难以定位效果来源。

| 实验 | 输入与训练目标 | 通过条件 |
|---|---|---|
| ABC 写谱 | 用风格描述、歌词和计划预测有权使用的目标乐谱。只对目标 ABC 计算损失，将作为输入条件给定的谱面排除在目标之外。 | 在留出曲目上检查解析成功率、拍数、时长和旋律可听性。 |
| LM LoRA | 用已保存的前缀逐步预测下一音乐 ID 和有效结束符。沿用循环深度、词表偏移和原始序列顺序，屏蔽前缀与填充的损失。冻结基座，建立支持梯度的训练前向，仅更新适配器。 | 单样本损失下降，基座参数不变。回读适配器后，强度设为 0 能在固定种子和相同后端下复现基线。 |
| DiT LoRA | 固定 LM 和解码器，缓存音乐码、文本条件和对齐的潜变量。先核实潜变量归一化、时间方向、噪声插值和速度目标，再单独试验流匹配训练。 | 用同一组音乐码和噪声做盲听对比，记录音色变化、歌词清晰度、节拍稳定性及失真。 |

**实现参考**　从[存档写入](engine/acemusic/engine.py)和[分阶段生成](engine/acemusic/lm/stages.py)核对序列边界。[当前 LM 后端](engine/acemusic/backend/pytorch/lm_transformers.py)冻结参数并在推理模式中生成。训练需单独构建可求梯度的前向过程，不能直接对生成结果反向传播。[DiT 前向接口](engine/acemusic/backend/pytorch/dit_model.py)可用于核对输入形状，训练时的噪声分布与损失函数仍需实验验证。

### 9.3 显存预算与节点接入

1. **24 GB 显存起测**　每次只训练一个模块。先试 BF16、LoRA 秩 8、批量 1，结合梯度累积和梯度检查点，环境支持时使用 8 位 AdamW。记录峰值显存和每步用时，容量允许再比较秩 16、32。
2. **验证与接入**　先离线准备数据、验证单样本拟合和权重回读，再用留出歌曲做同种子对照。通过后用可选独立进程执行训练，退出时释放显存。沿用原生 ComfyUI 节点加载适配器、调节强度、对比试听和另存合并权重，保留原始模型。
3. **可选对照**　如需先验证自有歌曲的训练流程，可独立评估 [ACE-Step 1.5 的 LoRA / LoKr 训练方案](https://github.com/ACE-Music/ACE-Step-1.5/blob/main/docs/sidestep/Training%20Guide.md)。两套模型分别管理数据缓存和适配器，不能假定训练脚本或权重通用。

### 9.4 v1.4.0 本地实现与验收

- [数据准备](engine/acemusic/finetune/data.py)按已完成会话快照取样，保留来源说明，检查前缀、偏移、结束符和潜变量。同一内容、谱面、歌词和重做来源链先归组再划分。ABC 支持独立配对，排除输入谱和续写分支。
- [训练器](engine/acemusic/finetune/trainer.py)沿用原始 Flash 循环。只在最后一个物理块的 Q、V、输出和 MLP 下投影添加适配器。LM 采用下一标记交叉熵，按目标位置分块计算。DiT 在每次训练前缓存文本条件，使用存档中的求解器输出，按均匀时间采样做速度回归。该时间分布为本地实验选择。
- [原生节点](amf/nodes.py)和 [18 至 22 示例](examples/18-train-lora.json)实现准备、训练、加载、盲听、记录评分与另存合并副本。默认在宿主进程训练，可选同一 Python 的临时进程。[命令行](tools/train.py)可独立准备数据和训练。
- 07B 的 750 个音乐码在秩 8、5 步时，损失从 3.5229 降到 3.4837。基座参数版本未变，适配器回读逐项一致。留出曲目在同一后端、同一种子下使用强度 0，音乐码和音频逐项一致。ABC 和 DiT 亦已训练、回读和对照。详见[实测记录](VALIDATION.md)和[操作手册](GUIDE.zh-CN.md#training)。

### 9.5 本机补充实验 · 2026-12-14

- **旋律记忆与泛化**　按 [Music X Lab 的 POP909 索引](https://github.com/music-x-lab/POP909-Dataset)选取《晴天》《夜曲》《简单爱》和《菊花台》《东风破》《蒲公英的约定》两组 MIDI 编曲。各取四小节主旋律，合计 150 个音符，按十六分音符网格量化后回读验证。未使用原唱录音或歌词。曲谱与适配器只留本机验收。
- **训练与试听**　ABC LoRA 秩 32，学习率 0.00075，固定 240 步。两组独立训练并交叉留出，以种子 2026 和 9061 分别用文字条件生成。按音高、起音、时值、声部和全段长度精确匹配，基础模型 0/12，学过本曲 12/12，只学另一组 0/12。留出条件下出现串曲，说明小样本容易过拟合。此项不能证明新歌创作、声音克隆或完整歌曲还原能力。
- **实验性录音编码**　另取 10 段去重的自制 ACE 录音，测试[社区音乐码估算器](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-Audio-Tokenizer)和[声学编码器](https://huggingface.co/romananderson/ACE-Music-V1-Flash-utils)。帧数对齐，音乐码逐帧命中 952/4500，声学往返的幅度谱余弦平均 0.98923。以估算信号训练并在两首独立器乐的原生目标上复核，两个任务均有一首改善、一首退步。暂不随包分发实验编码器。此阶段仅开放外部录音转 ABC 和 ACE 存档训练。整曲路径见下文。
- **后续验证**　扩大曲目和人声样本，按整曲留出，以不同提示和种子检查串曲率、重复率和主观听感。评测中始终将片段记忆、跨曲泛化与歌手音色分开。

[hf]: https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/5d871e92f030e22ff9f2f8b1c61c78ffc7de6549/README.md
[cfg]: https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/5d871e92f030e22ff9f2f8b1c61c78ffc7de6549/config.json
[tree]: https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/5d871e92f030e22ff9f2f8b1c61c78ffc7de6549
[lic]: https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/5d871e92f030e22ff9f2f8b1c61c78ffc7de6549/LICENSE
[git]: https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/54cc0996633b726a1d01c7cec9e05816ef9b758e
[diff]: https://github.com/ACE-Music/ACE-Music-V1-Flash/compare/43ceef1d021d885895751bf8706aaef0512ba74e...54cc0996633b726a1d01c7cec9e05816ef9b758e
[space]: https://huggingface.co/spaces/ACE-Music/ACE-Music-V1-Flash/blob/751e3bbaee1c0e7bfa7aed04d47dd8c08b2a3309/README.md
[spaceapp]: https://huggingface.co/spaces/ACE-Music/ACE-Music-V1-Flash/blob/751e3bbaee1c0e7bfa7aed04d47dd8c08b2a3309/app.py
[comfy]: https://github.com/Comfy-Org/ComfyUI/tree/35415aed11de69d5aee991790e29648e3dabfacd
[sheet]: https://huggingface.co/m-a-p/SheetSage2
[mert]: https://huggingface.co/m-a-p/MERT-v2-FullSong
[v3]: https://docs.comfy.org/custom-nodes/v3_migration
[lists]: https://docs.comfy.org/custom-nodes/backend/lists
[js]: https://docs.comfy.org/custom-nodes/js/javascript_hooks
[ws]: https://docs.comfy.org/development/comfyui-server/comms_messages
[apache]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/LICENSE
[ack]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/docs/ACKNOWLEDGEMENTS.md
[prompt]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/docs/PROMPTING.md
[app]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/docs/APP.md
[examples]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/data/examples.json
[contract]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/lm/contract.py
[stages]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/lm/stages.py#L316-L580
[conditions]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/lm/conditions.py
[api]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/docs/API.md
[html]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/src/web/index.html#L86-L125
[songs]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/src/crates/acemusic/src/client/songs.rs
[opt]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/options.py
[solver]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/solver.py
[cover]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/docs/COVER.md
[trans]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/cover/sheetsage2_runner.py
[loop]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/lm/loop_config.py
[tf]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/backend/pytorch/lm_transformers.py
[how]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/docs/HOW_IT_WORKS.md
[timeline]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/timeline.py
[pipe]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/pipeline.py
[session]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/session.py#L142-L206
[webapp]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/src/web/app.js#L890-L1024
[tsession]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/src/tests/test_session.py
[generate]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/generate.py
[engine]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/engine.py
[proto]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/docs/ENGINE_PROTOCOL.md
[py]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/pyproject.toml
[install]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/docs/INSTALL.md
[backend]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/backend/__init__.py
[plan]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/src/crates/acemusic/src/plan.rs#L145-L317
[torchdit]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/backend/pytorch/dit.py#L298-L315
[mlxdit]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/backend/mlx/dit.py#L381-L404
[cpp]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/backend/cpp/worker.py#L47-L66
[audio]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/audio_output.py
[art]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/artwork.py
[upload]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/cover/library.py
[export]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/src/crates/acemusic/src/score.rs
[desktop]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/docs/desktop.md
[library]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/src/crates/acemusic/src/daemon/library.rs
[daemon]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/src/crates/acemusic/src/daemon/mod.rs
[tgroup]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/src/tests/test_concurrency.py
[profile]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/docs/PROFILE.md
[repro]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/docs/REPRODUCE.md
[real]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/src/tests/cli/real_service.py
[replay]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/src/tools/dev/check_pytorch_audio.py
[cli]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/docs/CLI.md
[editor]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/src/web/score.js
[supervisor]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/src/crates/acemusic/src/daemon/engine.rs
[routes]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/src/crates/acemusic/src/daemon/api.rs
[tower]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/backend/pytorch/dit_tower.py#L114-L136
[refiner]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/dit_refiner.py
[musa]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/docs/MUSA.md
[backends]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/backend/README.md
[ttime]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/src/tests/test_timeline.py
[tengine]: https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/src/tests/test_engine_boundary.py
[native]: https://github.com/Comfy-Org/ComfyUI/blob/35415aed11de69d5aee991790e29648e3dabfacd/comfy_extras/nodes_ace.py#L116-L268
[caudio]: https://github.com/Comfy-Org/ComfyUI/blob/35415aed11de69d5aee991790e29648e3dabfacd/comfy_extras/nodes_audio.py#L336-L420
[ctext]: https://github.com/Comfy-Org/ComfyUI/blob/35415aed11de69d5aee991790e29648e3dabfacd/comfy/text_encoders/ace_music_flash.py
[cmodel]: https://github.com/Comfy-Org/ComfyUI/blob/35415aed11de69d5aee991790e29648e3dabfacd/comfy/supported_models.py#L2494-L2509
[csd]: https://github.com/Comfy-Org/ComfyUI/blob/35415aed11de69d5aee991790e29648e3dabfacd/comfy/sd.py#L565-L577
[paths]: https://github.com/Comfy-Org/ComfyUI/blob/35415aed11de69d5aee991790e29648e3dabfacd/folder_paths.py#L382-L410
[cio]: https://github.com/Comfy-Org/ComfyUI/blob/35415aed11de69d5aee991790e29648e3dabfacd/comfy_api/latest/_io.py#L218-L232
[caudiotype]: https://github.com/Comfy-Org/ComfyUI/blob/35415aed11de69d5aee991790e29648e3dabfacd/comfy_api/latest/_io.py#L660-L665

### 2026-12-15 · 完整人声录音与风格微调

- 工作流 23 直接接收原生 AUDIO。可选编码器按固定版本和摘要单独安装，限个人非商业研究。工作室可多选整曲，逐首写明歌词、曲风和歌曲分组。
- 保留整段 48 kHz 双声道，末尾只补齐不足的 40 毫秒。Music 从纯文本条件学习整段音乐码。DiT 在固定音乐码下学习声学生成。两个目标分开训练，比较时保存同一种子、同一份噪声与完整参考录音。
- 已完成两首合成中文演唱的全长试验。后续按作品留出更多独立录音，分开听歌词清晰度、伴奏层次和曲式，并补做不同随机种子、多听众的盲评。训练集损失不能代替新歌盲听结果。

### 2026-12-15 · 1.6.0 带谱微调与版本对照

- [24 带谱训练](examples/24-score-conditioned-training.json) 可串接多份录音，分别提供歌词、ABC 与节拍。按歌曲分组留出验证集，避免同曲切片互相泄漏。可继续使用无谱样本。
- Music、ABC 和 DiT 支持末尾 1、4、8 个物理块，秩可选 8、16、32、64。推理与另存合并副本共用相同的投影映射，保留旧单层权重读取。
- 训练时定期保存并回读权重。验证集未改善时推荐第 0 步，其他检查点仍可按编号读取。无验证集时只返回最后一步，关闭早停。训练报告分别记录实际步数和推荐步数。
- [25 双 LoRA](examples/25-dual-lora.json) 串接音乐与声学权重。通过 tools/audition.py 固定歌词、乐谱、随机种子与噪声，比较基础、仅音乐、仅声学和两者叠加四版。
- 后续质量评估使用未参与选权重的作品和新歌词，逐段记录错漏字、重复、落拍与音色。实机验证范围见 [验收记录](VALIDATION.md)。

### 2026-12-16 · 1.7.0 标准目录与双 LoRA 加载

- 从 ComfyUI 的 `loras` 模型目录及子目录读取 ACE Flash 适配器。按文件内的元数据筛选 Music、ABC 和 DiT，保留旧 ID 与节点连线。
- 新增 [26 双 LoRA](examples/26-lora-files.json)，独立调整音乐与声学强度。切换到零强度时保留语言模型循环深度，方便同条件比较。
- 训练可将推荐检查点单独保存到 `models/loras/ACE-Music/`，支持自定义文件名、分目录和同名编号。多人环境默认仅保存到个人曲库。
- 修复可选训练进程中插件模块与 Python 标准库 `profile` 的同名冲突。[加载与保存说明](GUIDE.zh-CN.md#training)

### 2026-12-16 · 1.7.1 LoRA 复查修复

- 断开运行配置后，新歌清除上一首的两路 LoRA。续作和重做保留会话的权重配置。
- 加载、盲听和合并可仅传文件名。选中文件后跳过仅提供适配器 ID 的训练分支。
- 检查目录可用性、权重头和矩阵规格，两路强度在导入前一起校验。盲听缺少原训练数据时提示切换曲库。[20 轮验收记录](VALIDATION.md)

### 2026-12-16 · 1.7.2 训练取消、盲听与共享保存

- 训练开始前、等待资源结束时和写入共享目录前检查取消状态。提前拦截无验证曲却开启早停、CPU 指定 8 位优化器等无效组合。
- 盲听先检查原数据集、分组、曲目、循环深度和基座。A/B 随机交换后，两段时长按实际播放顺序写入报告。
- 修复同名权重并发保存时的目录误判。共享目录未注册时保留私人曲库的适配器 ID，并提示导出失败。
- 拒绝重复步数、缺失校验值等不完整检查点报告。合并前先检查强度与取消状态。[检查结果](VALIDATION.md)

### 2026-12-16 · 1.7.3 模型替换与训练保存

- 模型重新安装时，即使文件大小和修改时间不变，也使用设备号和文件编号识别文件替换。旧会话仍能用原来的校验信息进行续作检查。
- 检查两个 LoRA 槽位的运行后端。额外模型目录失效或出现异常索引条目时，继续查找可读文件。
- 训练参数在卸载当前模型之前校验。梯度累积和导出期间响应取消，权重写完后再放入共享目录，成功后仅刷新 LoRA 索引。
- 记录盲听偏好前，核对比较 ID、答案和偏好选项。[20 轮检查记录](VALIDATION.md)
