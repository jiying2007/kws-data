# kws-data：中文唤醒词研究数据

## 2026-12-09 英文双候选纯合成研究

**Hey Mero /heɪ ˈmɛroʊ/ 与 Hey Vosen /heɪ ˈvoʊsən/ 保持独立候选身份。** R17、R40未建立来源准入；已暴露的R41及有序后验资料继续按开发证据处理。新的有界来源实验、四原生观察器、谱系隔离快照、独立FSMN训练和带置信工作点的C11路径，见[kws-pipeline实现审查 #909](https://github.com/jiying2007/kws-pipeline/pull/909)与[新探索实现说明](https://github.com/jiying2007/kws-pipeline/blob/f7c018ffd5e3c3ba6ea7f8a303467a72f78ebfd7/research/english_kws_v7/exploration/README.zh-CN.md)。

本阶段英文实验只使用已登记的合成参考与开源模型，生成、观察、机器音型证据、真实训练和资格分别记账。UNKNOWN保留在完整计划分母中，不进入负例。E1-A只做来源控制诊断；E1-B整批确认及新来源资格尚未完成，后续训练须使用独立冻结、可回算的来源与TRAIN/DEV快照。历史失败结论与旧禁用训练配置保持原身份。

原始波形、原生转写、logits和逐条诊断保留在私有执行证据中；本页更新当前研究导航。既有42条公开catalog及下方中文历史资料的身份与用途保持原样。新的独立CAL/LOCKED连续流与物理SSC305验收仍需各自实际数据和测量。

[中英文 KWS 音频数据源与模型许可研究入口](automation/README.md)：仅无模型的离线任务规划；不改变当前来源/标签审核与训练准入。

## 2026-11-07 自然窗口证据消费进展

**新增 64 个自然窗口、16 批三 ASR 已全部完成；合并旧 9 窗后，73 窗的完整观察与去重覆盖均已回读。全部窗口尚未达到事先冻结的全文 quorum，未新增可用弱标签或自然负例分母。** [本阶段完整记录](docs/NATURAL_ASR_EVIDENCE_20261107.md) 区分执行完成、原生质量可用、全文一致和逐关键词标签；下方 11 月 6 日进展块按原文保留为历史快照。

| 项目 | 已核验结果 | 解释与证据入口 |
| --- | --- | --- |
| 固定自然窗扩充 | **64 窗 / 16 批 / 192 次新 ASR 调用**，失败、超时、未知结果、重试均为 0 | 复用既有三 ASR runner；在新调用前按母录音长度和已声明区间固定选择，不根据转录结果调整窗口 |
| 最终自然证据视图 | **73 窗 / 219 份观察 = 新 64 窗 / 192 份 + 旧 9 窗 / 27 份**；其中 **216 份原生质量可用** | [自然 ASR 证据与机器弱全文消费者](automation/NATURAL_ASR_WEAK_VIEW.md) 保留原文、质量状态、recipe、已有 final seal、音频身份和逐关键词诊断；旧调用未重跑 |
| 全文与关键词机器弱标签 | **0 条全文 quorum、73 条 uncertain**；两个关键词各 73 条 mask false，已知正、负标签均为 0 | 70 窗全文不一致；另 3 窗各有一份 Whisper 不完整解码。原生任务完成不等于文本适于弱监督；未知未转换成负标签 |
| 已验证观察覆盖 | **2,187.897 秒窗口输入 / 2,022.897 秒母 PCM 区间并集 / 165 秒重叠**；prepared-only 为 0 窗 | 完整母 PCM 与新旧准备版本分别回读；按同一母 PCM 的样本区间去重，不能算作新增独立自然小时数或真人数量 |
| 角色与自然负例 | **8 个既有会话、73 窗全部 development；已接受自然负例仍为 0 秒** | 未新增训练准入、人工 gold、关键词时间戳或自然 FAR 结论；恢复包已独立重建并通过全部视图回读 |

固定规则为：三路均完整、质量可用且归一全文非空时，三全文相同取权重 1；恰两全文相同且三路对两个完整目标的字面存在性均一致时取权重 0.5；其余全文与逐关键词 mask 均为 false。仅未识别到目标词且没有全文 quorum 的观察不能产生负标签，近音和顺序线索只保留为诊断。

本节的自然 64 窗与下方新增 8 来源的合成 64 格是不同批次；合成 256 格计划中的剩余 192 格未在本阶段启动。完整原声、逐条文本、失败记录和运行回执继续按原私有范围保存，本页发布聚合事实与固定证据身份。

## 2026-11-06 数据准备与消费现状

**新增 8 个来源的首 64 格生成、三 ASR 和弱标签消费已完成；整体数据集与独立效果评估仍未闭环。** 本节汇总已经保存的研究执行记录，替代下方 11 月 3 日快照作为进展入口。来源数量、合成音频条数、ASR 调用数和有效训练行数分别统计；既有 42 条公开 catalog 的身份与内容保持不变。

| 环节 | 已核验进展 | 证据与解释 |
| --- | --- | --- |
| 参考声源 | registry 共 **40 个来源 = 原 32 + 新 8**；新增来源为 6 个 train-candidate、2 个 development-only，旧身份和分组不变 | [kws-data #78](https://github.com/jiying2007/kws-data/pull/78)、[有界输入实录](docs/NEWSOURCE8_INTAKE_20261106.md)。这是语料来源登记数量，不是独立测试受试者数量或全部已通过内容核验的参考音数量 |
| 新来源生成 | 冻结 256 格计划中，首 **64 格**有技术完成记录：复用先前 8 条、新生成 56 条；其余 **192 格未启动** | [kws-pipeline #762](https://github.com/jiying2007/kws-pipeline/pull/762)。技术完成不等于请求文本确实出现在音频中；不重发已完成任务或历史未知调用 |
| 生成音频三 ASR | 64 条音频对应 **192 份观察 = 复用 24 + 新调用 168**；新增调用无失败、未知结果或自动重试 | [kws-pipeline #762](https://github.com/jiying2007/kws-pipeline/pull/762)。这些计数仅对应生成音频，不包含参考音或自然窗口的 ASR |
| 弱标签消费 | 完整保留 64 行，其中 **60 条 machine candidate、4 条 uncertain**；权重为 35×1、25×0.5、4×0；4 条 uncertain 均来自 train-candidate 组 | [kws-pipeline #762](https://github.com/jiying2007/kws-pipeline/pull/762)。保留原完整转写、mask 和置信权重，不将请求文本充作观察标签，也不将 uncertain 转成负例 |
| C1 实际输入 | 固定 **96 条有效 train = 原 52 + 新 44**、**34 条 development = 原 18 + 新 16**；另保留上述 4 条 uncertain 的零损失观察；当前 2601 词表消费核验无 OOV | [kws-pipeline #762](https://github.com/jiying2007/kws-pipeline/pull/762)、[目标未知行修正 #763](https://github.com/jiying2007/kws-pipeline/pull/763)。这是合成弱标签研究输入及已观察开发集；行数、源码合并和 CI 不能证明模型泛化或独立测试准确率 |
| 自然连续音频 | 既有约 **4.205 小时**母录音已恢复；tail7 完成 **7 窗 / 210 秒 / 21 次 ASR**，已接受自然负例时长仍为 **0 秒** | [母录音恢复记录](https://github.com/jiying2007/kws-pipeline/blob/ea60d51cf5826dbc23813a3638888ce93fb6a47a/docs/KWS_DATASET_CONTINUATION_20261106.md)、[tail7 记录](https://github.com/jiying2007/kws-pipeline/blob/ea60d51cf5826dbc23813a3638888ce93fb6a47a/docs/KWS_CONTEXT52_TAIL7_20261106.md)。210 秒是既有母录音上的识别覆盖，不新增独立小时数；自然 FAR 尚无已确认负例分母 |

这些合成弱标签不是 human gold；来源分组隔离不把已观察开发素材变成封存测试。自然窗口中未识别到完整目标字面，也不能证明音频中没有目标词。独立真人效果、自然连续流 FAR、3–5 米和物理 SSC305 验证仍需各自真实证据。完整原声、逐条弱文本和运行回执继续按原保存范围留存，本页只发布聚合进展与公共出处。


## 2026-11-03 研发目标更新：纯技术研究

**KWS 当前只有技术研究目标：在独立音频上的唤醒效果、稳定性、实时性和 SSC305 资源表现达到优秀水平。** 按[研究声源与用途规范](automation/RESEARCH_ONLY_REFERENCE_SCOPE.md)，使用实际出版方允许的 AISHELL-3 等研究语料和开源模型；保留版本许可及声源溯源，不把研究流程绑定到非研究用途的审批。`automation/research_only_bulk_ingest.py` 已成为唯一参考声源导入器，直接执行原始 WAV、PCM、匿名身份及研究用途验证。平行商用导入器和兼容层已退役；独立数据审查、目标板性能测试等实验验收要求仍保留。许可快照、研究用途审核和原始声源仍需私有保存；源码验证和人工合成测试不能声称真实语音效果。

## 2026-11-03 数据准备历史快照与执行入口

> **11 月 3 日历史快照：PARTIAL / BLOCKED_EXTERNAL_SOURCE。** 下表保留当时各批次与入口的状态；11 月 6 日新增来源、生成、ASR 和训练消费的进展见上方现状表。软件源码、批次计划、保存的合成音频、原始标签、筛选收据和独立研究评估数据不能相互替代。不能以 CI 成功、声音数量、ASR 多数投票或“holdout”目录名宣称数据集/模型已经通过独立真实语音效果评估。

| 资产或环节 | 当前可核验范围 | 用途及剩余关口 |
| --- | --- | --- |
| [正式 catalog](catalog.json) + [唯一验证/导出器](tools/codex_assets/__main__.py) | 3 批、42 条历史 Qwen3 合成音频（20 条人工审核开发、18 条 ASR 训练开发、4 条已观察回读） | **仅 observed development**；不允许把原数据改名后充当未暴露封存测试。训练消费须固定 data commit + catalog SHA-256，原始标签和 speaker split 不得重写 |
| [Qwen16 原始证据](research/qwen16-archive-20261030-v1/README.md) + [盲标输入](research/qwen16-label-inputs-20261030-v1/README.md) | 16 条已经生成并归档的原始目标语音（43.2 秒）；12 条 train 候选、4 条 development_a；12 条已准备匿名音频的三 ASR **请求** | **尚无独立审定的实际标签或训练准入**。只有冻结原 WAV、真实三 ASR 完整收据、抽查/争议复核及每条权利检查通过后才可能入库；不能重跑已消耗的 Qwen16 生成 |
| [批量 TTS/克隆/ASR](research/auto-tts-voice-clone-20261102/BULK_AUTOPILOT.md) | 单机有界任务、缓存模型/参考声线、不可变开始/完成收据、独立 pipeline 消费与模拟后端回归测试 | **实现可测，不等于真实音频可用**。仍需合法参考音频、具体声音使用权、模型资产、真实生成/ASR 回执与声线分组的有效正负例率；失败/未知尝试不静默重放 |
| [中英文 Provider 与请求规划](automation/README.md) | 有界、离线、source-first 的模型/许可候选与三家族 ASR 规划；不调用模型 | **仅 planning**。中文目标词固定为“你好小窝”“小窝小窝”；英文研究目标词尚未确定，不根据示例擅自建立研究目标 |
| [真人采集计划](research/field-collection-pilot-20261102/README.md) | 私有采集请求、身份与证据检查的源码及无模型测试 | **并无经证明的真实物理采集和封存验收**。真实录音/同意/房间/设备元数据应保留在受控存储，不公开上传个人声音 |
| [数据效果研究闭环跟踪](https://github.com/jiying2007/kws-pipeline/issues/691) | 数据效果/训练准入/比较器/资格门禁在 `kws-pipeline` 跟踪 | 仍缺可证明的训练语音、独立长时负流、真实 FRR/FAR 和最终 AFE/SSC305 证据，禁止自动标记效果合格 |

### 唯一可信执行链

1. **合法来源**：精确的来源、模型与参考声音身份及使用权；无独立许可的真人/公开录音禁止声音克隆。原始证据在私有位置按 hash 绑定。
2. **不可变音频**：先保存原始 waveform、PCM hash、采样格式、真实声源 family / session；衍生 RIR、噪声、远场和变声保留父源谱系，不以新 seed/新名字制造独立说话人。
3. **自动筛查**：按中文/英文的准确目标词、近音、残缺前缀、跨句残留、普通谈话、媒体/音乐及真实环境负例分类；盲态三 ASR 的一致只产生 *machine-screened candidate*，分歧/不完整/疑似负例中有唤醒词均 HOLD。
4. **审核与分割**：对争议、同音/不完整词、许可、真实音频进行独立核验。按 speaker + 原始 source + clone/augmentation ancestry + session 防跨 train/development/calibration/test 泄漏；已观察历史音频不得伪造封存资格。
5. **训练准入**：`kws-pipeline` 的既有 `speech_like_corpus_plan` → `training_admission` 是唯一实际授权链。**仅当真实验证的行数大于 0** 才启动有界、一次只改一变量的训练/模型对照；source-only 计划不授予训练权。
6. **独立研究评估设计**：目标覆盖真人最终 AFE 至少 40 人×2 session、≥1200 正例、≥24 小时有效连续负例；分别测量两个完整词的 FRR/FAR（含 95% 单侧置信上界）和触发延迟，以及物理 SSC305 的 CPU/I/O/RSS/功耗/连续运行。以上是研究效果证据目标，**不是合成数据准备或受控算法迭代的前置商业门槛**；实际未采集时保持 NOT_RUN。参见 [研究数据效果 #691](https://github.com/jiying2007/kws-pipeline/issues/691) 与 [历史外部证据 #2](https://github.com/jiying2007/kws-pipeline/issues/2)。

### 去兼容、去冗余的可执行边界

- 正式数据目录与导出：**`catalog.json` / `tools.codex_assets` 唯一权威**。研究中的请求计划、来源/ASR 收据和模型排行榜**不是**第二个研究 catalog。
- 历史 research 分支收据、已发表音频/失败证据是不可变审计资产，不纳入默认训练，不对消费链提供历史格式兼容回退。先明确实际消费者并迁移，再删可证明未使用的重复运行器；不得通过改旧 hash、删除固定 evidence 或关闭门禁制造“清理完成”。
- 新的真实数据批次**创建新不可变 dataset ID、manifest / review / split / rights hash**，不得覆盖已消费的 Qwen42/Qwen16 身份。大文件按不可变对象的内容地址和实际字节验证，私有数据与公共索引严格隔离。
- 优先运行现有的原生 batch / 三 ASR / pipeline consumer；**不再新造平行的 TTS/ASR runner、未经审核的 English keyword、模拟真实 speaker count 或自动批准资格**。

开发数据的现有验证命令：`python3 -m tools.codex_assets verify`。所有未来训练必须使用经批准且 commit/hash 锁定的源，不能从最新版 `main` 隐式接受新数据。

### 有界常驻 Qwen 数据生成进程监督器（2026-11-03）

现有 `research/auto-tts-voice-clone-20261102/bulk_autopilot.py` 已在单次执行中复用模型和声音提示缓存；其 `--wall-seconds` 只限制**新任务启动**，无法中断已卡住的 TTS。新增 [外层强制超时入口](tools/supervise_bulk_autopilot.py) 复用原控制器、不复制 TTS/ASR 生成链：固定源代码 Git blob、Linux 独立进程组、整次执行硬超时与子进程树终止，保护原有 `started.json` 不自动重放语义。仅在合法来源、模型资产和许可已实际验证的私有离线机器上显式传入 `--execute`：

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -B tools/supervise_bulk_autopilot.py \
  --plan /restricted/plan.json --sources /restricted/sources.json \
  --audio-root /restricted/references --workspace /restricted/autopilot \
  --adapter-lock /restricted/three-asr.json --pipeline-root /restricted/pinned-pipeline \
  --model-folder /restricted/qwen-assets --model-lock /restricted/model-lock.json \
  --max-tts 16 --max-asr 48 --wall-seconds 300 --hard-seconds 600 --execute
```

`--hard-seconds` 达到后返回 124，终止同进程组模型/子进程；已经开始但未完成的任务保留为未知消耗，**不会自动重试**。这是进程级硬上限（包含模型加载），不是单样本性能上限，也不证明训练准入/发布资格。CI 只用假子进程做正常、异常退出和超时测试，不运行真实模型。

### 小批量语音实验执行前检查（2026-11-03）

新增 [源/模型资产/语音类别小批量预检](docs/BOUNDED_PILOT_READINESS.md)（仅只读、不开模型）：会按当前执行器实际的前 N 条任务检查两完整唤醒词、近音负例、普通负例、不同声源家庭的覆盖，重验来源 WAV/权利文件、Qwen 模型文件与三 ASR 模型权重及执行器 SHA。检查失败不得因有限预算误以为模型学习失败或生成够量；成功也只证明技术源一致，仍需真实声源授权、ASR 执行和独立审定。

### 开源语音数据集参考声源候选（2026-11-03）

已增加 [AISHELL-3、THCHS-30、LibriTTS、Hi-Fi TTS、VCTK 等公开来源候选与本地导入](automation/OPEN_SOURCE_REFERENCES.md)：只从官方许可渠道获得音频，私有机器导入原始/规范 WAV 与不可变转换收据，选择每说话人一条约 5 秒参考并生成唯一研究导入器使用的私有候选 catalog。WenetSpeech 等具有第三方来源或特殊许可限制的资源不能自动进入真人克隆候选；在具体版本与非商业研究用途获得审阅后才可继续 Qwen 实验和严格训练准入，不要求或虚构商业许可。此更新没有下载真实音频或生成新语音。

### 公开语料小批量 WAV 自动准备（2026-11-03）

[原始 WAV → 规范 16/24k PCM16 → 哈希及私有转换收据](automation/BOUNDED_CORPUS_PREP.md) 现可离线自动完成每个来源说话人最接近 5 秒参考片段的选择、固定本地 ffmpeg 文件 SHA、拒绝更改源文件和软链接，并直接产生现有开源声源候选导入器接受的私有 source index。不会下载未经许可的音频、执行 TTS/ASR 或自动伪造声音使用权限。AISHELL-3 等真实人声须核实具体版本许可、实际非商业研究用途及声音克隆/使用权限；不要求与本研究无关的商用授权。原创合成声线仍可并行研发，未知或不允许的实际用途不得自动放行。

## 当前研究资产规范

本数据仓和 kws-pipeline 均以技术研究为范围，不把产品放行通道作为数据准备、训练或算法比较的前置条件。独立研究结论仍须核验原始音频、来源/标签、切分和实际测量；缺失证据不能由 catalog 或 CI 成功补充。

当前资产入口仅为 `catalog.json` 与 `tools.codex_assets`；固定数据 commit、catalog SHA-256、原始音频/PCM、来源、审核与分割身份。实际研究用途和声音使用范围需获得相应来源许可，不因模型许可推定额外权利。未知或不允许的用途不自动放行。

[历史资产架构记录](docs/ASSET_ARCHITECTURE.md) 受 `docs/BRANCH_RETENTION_20261007.json` 按原始 Git blob 固定，保留原路径和字节用于历史重放。它不是当前执行规范，其中原产品资格通道已经退役；当前科研数据消费遵循本节，不依赖该通道。原始许可缺失声明和来源证据保持不变，不转换为许可批准。

## 历史研究入口（2026-10-07 整理）

- [完整研究索引与当前结论](docs/RESEARCH_INDEX.md)：覆盖 ASR 校准、A20、N0、Cosy49、Qwen6、Melo6、N1 与失败 first-prefix 候选；标明 PASS / FAIL / REJECTED / 待资格验证的实际范围
- [逐文件来源与保留清单](docs/BRANCH_RETENTION_20261007.json)：23 个远端分支的固定提交、1,180 个新增保留文件、原主线逐文件身份；归档保留不等于模型采用或训练准入
- 当前判断：原 A20 仍只是**不足的研究基线**；fixed300、Cosy49 和 first-prefix 候选均已停止。Melo 的上下文结果恢复了部分命中，但“小屋”误触发仍在。真人泛化、连续 FAR/FRR、声学词尾延迟和目标板资格均未建立
- 原 42 条 catalog、split、冻结导出逻辑保持原身份。已有公开合成数据与研究权重只保留原权利/用途边界；没有新增私人自然语音、特征或权重，没有启动新采集、训练或推理

以下保留原有数据使用说明；历史报告中的阶段性描述请结合上方当前索引阅读。

本仓整理“小窝小窝”和“你好小窝”的语料、TTS 生成方法、收集方法与筛选证据。首批为 **42 条 Qwen3 合成开发音频**，包含人工确认与机器筛选两种证据。所有录音均为 16 kHz、单声道、PCM16 WAV；每条记录文件/PCM SHA-256、文本、正负标签、声线、seed 与源 ID。

| 数据集 | 条数 | 准入证据 | 原有用途 |
| --- | ---: | --- | --- |
| `datasets/qwen3-reviewed-v1` | 20 | 对固定审听包的逐条人工确认；收据绑定 WAV 哈希 | 12 训练、4 开发 A、4 开发 B |
| `datasets/qwen3-train-asr-v1` | 18 | 精确 ASR 文本匹配；连续正例内部低能量间隔小于 120 ms | 扩展训练 |
| `datasets/qwen3-holdout-asr-v1` | 4 | 精确 ASR 文本匹配；连续性筛选 | 已观察的开发回读 |

这些样本属于研究开发数据。它们均已被观察过，不是封存盲测集；五个预置 TTS 声线不是五名真实受试者。人工接受和 ASR 自动接受分别记录；“优质”在本仓表示达到对应批次的准入规则，不表示已覆盖真人、真实房间或目标设备。

## 研究档案与当前结论

这些入口分别回答“当前模型能否识别”“从零训练的小模型是否泛化”“云端运行消耗多少资源”“紧凑输出头是否保真”；原始证据保留在各自目录，不另建数据 catalog。

| 研究档案 | 已观察结果 | 使用边界 |
| --- | --- | --- |
| [冻结 C 与外部模型回读](research/2026-09-30-qwen42-baselines/README.md) | 42 条原始音频：冻结 C 命中 0/20 正例，外部 sherpa 命中 19/20；均为 0/22 混淆片触发。固定首尾静音探针没有改变命中数 | 只说明这批开发素材的执行差异；不同前端、训练与解码预算，不能当作同资源产品排名或连续误唤醒率 |
| [轻量 CNN/FSMN 四运行负结果](research/2026-09-30-lightweight-clip-learnability/README.md) · [完整结果](research/2026-09-30-lightweight-clip-learnability/RESULTS.md) | 各运行仅命中人工审核开发正例的 1/4 或 2/4；跨声线双词目标未达到，已停止追加训练 | 保存失败证据与自产研究权重，没有提升为产品候选；整片预测与事件指标不能混用 |
| [云端 CPU / 内存 / I/O 测量](reports/host-resource-profiles-20260930/README.md) | 冻结 C、cFSMN、sherpa FP32/INT8 与轻量 A/B 的测量范围、时序和资源证据 | x86 host-only，未测 SSC305；各路径计时范围不同，不直接排名。CPU/I/O 优先，模型/RAM 可调整；单核 5%/10% 只是待确认预算建议 |
| [紧凑输出头蒸馏失败档案](research/2026-09-30-compact-head-distillation/README.md) | 保留开发集 teacher 的 3 条命中，但四个目标类误差均未通过固定保真门，已停止该候选 | 仅保存本次训练的 846 参数 head；冻结 donor 按来源、许可与 SHA 重建，不重复发布整块预训练权重。失败、数值报表异常及缺失统计均保留 |
| [完整 FSMN 数值诊断与固定原生成本](research/2026-09-30-full-fsmn-numeric-alignment/README.md) | 旧 B / 实际 PCM 严格数值门仍失败；非分数事件字段一致，34 条触发分数存在微小差异；后续 x86 固定原生测量 RTF 0.024435（235.68 s） | 全层传播界过宽，不证明保真；保留全部原始标量报告，未发布 donor 权重/大数组；不是 SSC305 物理平台实测 |

新增[源标注近邻与单线程配置回读](research/2026-09-30-himia-source-neighbors/README.md)：相同历史7006片三模型均零事件，Qwen正例仍为0/20、19/20、11/20；sherpa API1重复保持全部事件，实测worker采样均1线程。仅12种弱文本、已观察开发素材，非连续家庭FAR；主机CPU成本与部署边界见原报告。

新增[FFT定位与冻结编码器P/R头失败档案](research/2026-09-30-frontend-and-frozen-head/README.md)：两个窗口定位首个差异为FP32 FFT，原数值门未修复；唯一P/R实验虽然P两输出BCE较低，但开发双bit仅4/8 vs1/8、P人审TRAIN0/12，两严格门均FAIL。保留原异常与只读恢复顺序、限定FLEURS配方授权和有限derived-feature/小head资产。

### 数据角色与准入边界

- **训练/开发角色**：上表数据集的原有用途保持不变；具体实验还要固定实际取用范围。四运行小模型只训练 12 条人工审核片，开发 A/B 各 4 条，22 条 ASR 片全部只报告结果；不是把原生训练角色改成盲测
- **已观察开发集**：全部 42 条已经回读；历史目录名 `qwen3-holdout-asr-v1` 不代表新的 holdout 或封存资格集。人工审核描述合成音频的审核方式，不表示真人录音
- **未准入来源**：来源调查、下载或模型回读记录不等于可训练语料；未进入固定 catalog 并通过对应审核/权利规则的材料不自动成为训练输入。见[来源状态](docs/SOURCES.md)、[准入规则](docs/CURATION.md)和[权利记录](docs/RIGHTS.md)
- **研究证据边界**：现有结果没有证明真人/3–5 米泛化、连续流 FAR、真实词尾延迟或 SSC305 CPU/I/O/功耗。允许继续使用合成和获准开源资产推进研究实验；真实 AFE 和板端指标需要独立实测，不能阻断仅依赖已获许可来源的算法研究

## 使用

```bash
git clone git@github.com:jiying2007/kws-data.git
cd kws-data
python3 -m tools.codex_assets verify
```

`catalog.json` v2 是唯一目录，固定各批 manifest、收据和切分文件的 SHA-256，并引用结构化来源/权利、审核与切分规则。核验工具检查全部音频格式、文件/PCM 哈希、标签与审核覆盖、重复 PCM、跨批声线切分一致性及生成脚本身份。工具没有第三方依赖，Python 3.8+ 可运行；TTS 推理环境另见生成配方。

训练加载时读取 `manifest.json` 的 `recordings`，将 `path` 相对于该数据集目录解析。`splits.json` 固定开发切分：Vivian、Uncle_Fu、Dylan 为训练声线；Serena 为开发 A；Eric 为开发 B。同一声线的新增 seed 或增强派生必须沿用切分。音频只有整段文本标签，没有可靠逐词/音素结束时刻，不应把音频末尾直接当作唤醒词结束帧。

长期消费使用 `python3 -m tools.codex_assets export`，必须指定已固定的完整数据 commit、catalog SHA-256 和数据集 ID。只在干净 checkout 导出；保留原生 split/审核类型，不发明 token 或词尾时刻。当前规范见[当前研究资产规范](#当前研究资产规范)，旧格式说明仅见[历史资产架构记录](docs/ASSET_ARCHITECTURE.md)。

## 内容入口

- [收集和派生流程](docs/COLLECTION.md)：现成数据、真实录音和合成生成的记录要求。
- [筛选与版本规则](docs/CURATION.md)：人工/ASR 证据、近邻负例、连续性、切分与不可变版本。
- [来源登记与本任务结果](docs/SOURCES.md)：Qwen3、Spark、Melo、Kokoro、CosyVoice、VoxCPM2、AISHELL3、HI-MIA 的历史研究状态。
- [Qwen3 生成配方](recipes/qwen3/README.md)：精确权重身份、环境、seed、生成参数与原始执行脚本。
- [权利与用途记录](docs/RIGHTS.md)：公开归档范围与上游模型许可来源。

首批数据小于 3 MiB，每条 WAV 小于 1 MiB，直接使用 Git 保存，clone 后可立即核验。后续大批量版本应使用 Git LFS 或不可变对象存储，并在 catalog 固定下载地址、大小和 SHA-256，确保取回的是音频本体。

上游实验代码：[kws-pipeline](https://github.com/jiying2007/kws-pipeline)，首批归档依据的代码提交为 `c4025ee2e686c0c6cfd1ba078e6d1dabc3f70ee8`。数据仓版本应按自己的 Git commit 固定，不使用可变化的 `main` 作为训练身份。
