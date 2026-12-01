# KWS V7 / VoxCPM 四观察器实际执行与独立验收报告

**最终结论：NOT_ACCEPTED。** 原始 12 条音频的四观察器真实执行、逐条回读和独立公开投影复算均已完成，得到 **48 次完整音频原生推理调用、48 次 Native Return、48 次 Capture**。两个候选均未通过冻结的机器发音门槛；此外，本轮确有历史 Calibration/Locked 误读事件，Phase A 也未达到进程级完全标签隔离。这些失败不会被 CI 成功、模型成功执行或公开投影验证通过覆盖。

报告日期：2026-12-01（Asia/Shanghai）。实际观察器 Job 于 **12:43:51–12:48:39 +08:00** 执行；包含安装、加载及四路调用的步骤为 **12:44:08–12:48:29 +08:00**。

## 1. 冻结输入与真实执行身份

| 对象 | 固定身份 |
| --- | --- |
| 源仓库 | jiying2007/kws-data |
| 原始音频 Run | [46224271719](https://github.com/jiying2007/kws-data/actions/runs/46224271719) |
| 原始音频 Commit | 665db462623ef877dd62e98ae2f96734d4fb6c08 |
| 修复 PR | [#409](https://github.com/jiying2007/kws-data/pull/409) |
| 修复最终 HEAD | bf5f4ccaab7f15176a774b5198c02b87a5972159 |
| 实际执行 Commit | 38599c8e5db87adeb6e375e4323a979f52bb45e8 |
| 实际执行 Run | [46577598642](https://github.com/jiying2007/kws-data/actions/runs/46577598642) |
| 实际观察器 Job | [142404657713](https://github.com/jiying2007/kws-data/actions/runs/46577598642/job/142404657713) |
| 公开 Artifact | [15454036090](https://github.com/jiying2007/kws-data/actions/runs/46577598642/artifacts/15454036090) |

### 原始 Artifact 身份

| 类型 / Artifact ID | 名称 | ZIP 字节数 | ZIP SHA-256 |
| --- | --- | --- | --- |
| blind / 15294824534 | voxcpm-v7-blind-source-46224271719 | 642058 | 5386418d2a15aeff215d89e14bfe462aa70d2e36baf8057f2f7ab8ca68bc5df5 |
| full / 15295008777 | voxcpm-v7-source-46224271719 | 1049302 | 1e3b5832c357215fe6571809fb90cf34d38b2c8ea21b2f13448689809afc0d17 |

两个 ZIP、原始 FILES 清单、每个成员的大小与 SHA-256，以及两包共有音频的逐字节同一性均核验通过。Full 清单验证 58 个成员，Blind 清单验证 25 个成员；ZIP 中另有各自 FILES.json。共同 BLIND_SOURCE.json SHA-256：`5861dafc29d56e428922a917caf3c3ed8f9872e6fde5ba06527c813d16603eb8`。未重新生成、覆盖或重编码原始音频。详见 [source-integrity.json](source-integrity.json)。

## 2. G0–G6 验收矩阵

| 阶段 | 证据结果 | 验收判断 |
| --- | --- | --- |
| G0 原始音频 | 12/12，Full/Blind 哈希一致，WAV payload 等于 PCM | PASS |
| G1 执行环境 | 四个 Python 3.12.16 独立 venv、完整依赖锁、模型与权重核验成功 | 实际执行完成；成功资源实测未公开 |
| G2 实际推理 | 每模型 12/12，共 48/48；warmup 与自动重试为 0 | PASS |
| G3 逐条回读 | 48 Return、48 Capture；四阶段共 192 个哈希承诺，计数独立重算一致 | PASS |
| G4 独立评估 | 两候选各6条；三 ASR 全目标命中均0/6，Phoneme为0/6及2/6 | 评估完成；机器质量 NOT_PASSED |
| G5 隐私与执行边界 | Canary、两文件白名单、CI通过；历史误读和进程标签常量缺口有据 | NOT_ACCEPTED |
| G6 归档与报告 | 原始源引用、精确公开ZIP、公开JSON、回读器、独立结果与失败记录归档 | 完成；最终 NOT_ACCEPTED |

## 3. 调用与回执计数

| 观察器 | 完整音频原生调用 | Native Return | Capture | 失败 | 未开始 | 推理 UNKNOWN |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-ASR | 12 | 12 | 12 | 0 | 0 | 0 |
| Whisper-small | 12 | 12 | 12 | 0 | 0 | 0 |
| Parakeet TDT | 12 | 12 | 12 | 0 | 0 | 0 |
| Phoneme | 12 | 12 | 12 | 0 | 0 | 0 |
| 合计 | 48 | 48 | 48 | 0 | 0 | 0 |

这里的调用单位严格为“一个完整输入音频的一次原生推理入口调用”。Qwen 自回归生成与 Whisper 解码内部会执行多次张量运算；报告**不声称只执行了 48 次内部 torch.forward**。每个输入仅调用一次，未补跑失败条目、未 warmup、未重试。此前四个失败观察器包经原始 FILES/RESULT/阶段记录独立审计均为 0 次真实调用，见 [prior-forward-ledger-audit.json](prior-forward-ledger-audit.json)。

每一条观察器回执绑定 Source Run、输入 PCM/WAV 哈希、固定模型身份、调用计数、原生返回状态和 Capture 哈希。runner 在封存后从原始阶段回执重建计数；公开投影又重新执行原始回读并核对评估；下载后使用不导入生产 observer/evaluator 的标准库回读器，从公开逐条计数及哈希承诺再次重算。独立回读结果为 PASS，且实际 GitHub Run/Commit 的外部身份绑定通过。

公开哈希不能恢复或再次读取私有转写。原始私有回执双重复算发生在受控 runner 内，公开独立回读只证明公开投影、输入连接、计数和承诺的一致性，不能被描述为第三方已重新读取私有原文。详见 [independent-public-readback-report.json](independent-public-readback-report.json)。

## 4. 固定模型、权重和运行配置

| Observer | Model ID | Revision | 权重 SHA-256 |
| --- | --- | --- | --- |
| Qwen3-ASR | Qwen/Qwen3-ASR-0.6B | 5eb144179a02acc5e5ba31e748d22b0cf3e303b0 | 79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea |
| Whisper-small | openai/whisper-small | 31243bad24cc746f07d4c8bfdd2d974872cb1803 | 9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794 |
| Parakeet TDT | nvidia/parakeet-tdt-0.6b-v3 | 541d1f99c6b0c3cd0b11a95167540bb8edefd82b | e3880d0aaaaf2c308ea2c35016b2b895c423eb3fda924c1b463d1c19b7f4d32e |
| Phoneme | facebook/wav2vec2-xlsr-53-espeak-cv-ft | 2c733782da5604684829819a5eb744c193fe9398 | 04366b6c8d24099ef313cf02f0e58d26f5dddfda16edbfc8eb2c713d94a9f551 |

Whisper 的 revision 绑定官方 openai-whisper 运行源码，small.pt 的精确内容由单独权重 SHA-256 绑定。Parakeet 使用固定 Q8_0 GGUF 权重与 NVIDIA/NeMo-Speech.cpp v0.3.0 CPU release；release ZIP SHA-256 为 `255f12b722ab15b2a38a51cf125d56e3fa97058b528f7e895b39d6a473deb06e`，不是默认 GPU NeMo Python 路径。

| 观察器 | 核心 runtime | 固定 decode |
| --- | --- | --- |
| Qwen | qwen-asr 0.0.6；torch/torchaudio 2.9.1+cpu；transformers 4.57.6 | CPU float32、SDPA、batch=1、English、context为空、max_new_tokens=128 |
| Whisper | openai-whisper 20250625；torch 2.9.1+cpu | CPU、en、temperature=0、fp16=false、无prompt/prefix；波形右补零至480000后算Mel；单次decode、禁止trim |
| Parakeet | NeMo-Speech.cpp v0.3.0；huggingface-hub 0.36.2；hf-xet 1.2.0 | CPU、4线程、非streaming、无prompt、--no-warmup |
| Phoneme | transformers 4.46.3；torch 2.9.1+cpu；NumPy 1.26.4 | CPU、CTC greedy、weights_only、无目标输入、无phonemizer |

四路 Python 均为 **3.12.16**。完整包版本锁位于执行 Commit 的 `automation/runtime-locks/voxcpm-*.txt`。完整 distribution 集合、requirements、实际资产文件集合及 MODEL_LOCK 均在公开报告中保留 SHA-256。

| Observer | requirements SHA-256 | MODEL_LOCK SHA-256 |
| --- | --- | --- |
| Qwen3-ASR | e9fe8cceaf19be114fa9cd01442e9170a9f24cdac523ccbdb1d36b1a957ad63a | c08970dd65ec09905f2673d0524652740db4c8a3d8dd66709201470b93a3c44d |
| Whisper-small | 59794d28a5a521972958340605a2fca20856deb1e900d2d1fe11c0df3ccbe55d | 21f238252d1849898320e67448f561d02adb715fd8457d3b680cbf4bad00b0c6 |
| Parakeet TDT | 4a1c797b03cbe7f826107306a4883c03549a008014f8f59080174d002fbe5669 | 14df4db8f8c25942ad5df4419732c10ea2a367d566c27612ada739f87f29519f |
| Phoneme | 1950d8b17d094f674d8579db983f20729c962c1e1690d046e64b02325a162ea2 | 608bc1f48978ead40b522404320ae904beb6689bc988527913e5205d40f09a92 |

执行器资源预检下限为磁盘空闲 10 GiB、可用内存 6 GiB；每路独立缓存和虚拟环境，结束后回收。安装限时900秒、模型初始化840秒、单条原生调用180秒、观察器进程3000秒；网络连接/读取超时固定，无自动推理重试。成功运行的 CPU 数、内存和磁盘实测值未进入公开投影，公开 environment 四项资源字段为 null。不能用执行成功或常见 runner 规格反推这些实测值；该失败诊断分支中的 UNKNOWN 不等于推理 UNKNOWN，推理计数仍为0未知。

## 5. 12 条逐条机器结果

下表“是/否”只表示冻结规则下 ASR 目标精确匹配或独立 Phoneme 精确支持。所有行的四路执行均成功，且每路均为1次调用、1次返回、1个Capture；“否”不是执行失败。四观察器的原始转写、归一化转写、IPA、Phone Tokens 和私有错误文本不在本报告中。

| 序号 / Clip ID | 候选 | Qwen | Whisper | Parakeet | Phoneme | 三ASR目标全中 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 / clip-f820b3f5abf2abd644a1 | MERO | 是 | 否 | 否 | 否 | 否 |
| 2 / clip-399c038dc87fbd7d3e1d | MERO | 是 | 否 | 否 | 否 | 否 |
| 3 / clip-6cf42fe35d6d171a2358 | MERO | 是 | 否 | 否 | 否 | 否 |
| 4 / clip-c14f713389efbd4d28cf | VOSEN | 否 | 否 | 是 | 否 | 否 |
| 5 / clip-f3f56140bc5ec5ebc1f5 | VOSEN | 否 | 否 | 否 | 否 | 否 |
| 6 / clip-680a50a3f72ca893f3c1 | VOSEN | 否 | 否 | 否 | 否 | 否 |
| 7 / clip-f4d24064ae69ac72292e | MERO | 否 | 否 | 否 | 否 | 否 |
| 8 / clip-6301fafa12fd810dc45c | MERO | 否 | 否 | 否 | 否 | 否 |
| 9 / clip-87d1b664e4a604179b01 | MERO | 否 | 否 | 否 | 否 | 否 |
| 10 / clip-f81525e827c0dd35fef7 | VOSEN | 否 | 否 | 否 | 是 | 否 |
| 11 / clip-058d1f426affbc3811d8 | VOSEN | 否 | 否 | 否 | 是 | 否 |
| 12 / clip-6756af22ebee5877ea9f | VOSEN | 否 | 否 | 否 | 否 | 否 |

完整的192个阶段哈希及48个Capture哈希位于精确原始公开文件 [aggregate-status.json](public-46577598642/aggregate-status.json)。每个成功 Capture 的哈希与对应 CAPTURE 阶段承诺相等，且192个阶段承诺已独立检查。

## 6. 双候选比较和四观察器分歧

| 候选 | 四观察器完整率 | Qwen目标 | Whisper目标 | Parakeet目标 | 三ASR目标全中 | Phoneme支持 |
| --- | --- | --- | --- | --- | --- | --- |
| MERO | 6/6 (100%) | 3/6 (50.0%) | 0/6 | 0/6 | 0/6 | 0/6 |
| VOSEN | 6/6 (100%) | 0/6 | 0/6 | 1/6 (16.7%) | 0/6 | 2/6 (33.3%) |

两候选均未达到冻结的机器发音门槛。VOSEN 有2条 Phoneme 支持、MERO 有3条 Qwen 精确命中，属于不同观察器上的局部支持，不能选出可晋级方案。精确匹配未通过也不能据此定位具体发音错误；原始转写和音素内容未公开，本报告不猜测错误形式。

| ASR配对 | 输出一致 | 分歧 | UNKNOWN | 一致且双方目标正确 |
| --- | --- | --- | --- | --- |
| Qwen / Whisper | 9/12 (75.0%) | 3 | 0 | 0 |
| Qwen / Parakeet | 2/12 (16.7%) | 10 | 0 | 0 |
| Whisper / Parakeet | 5/12 (41.7%) | 7 | 0 | 0 |

上述所有两两一致事件中，两方的目标精确匹配均为 false。另有2条 MERO（`clip-6301fafa12fd810dc45c`、`clip-87d1b664e4a604179b01`）三ASR输出完全一致，但三个输出都未精确命中目标。因此，“三ASR输出相同”是2/12，“三ASR同时正确命中目标”仍是0/12，两者必须分开。

48个 `other_candidate` 标志均为 false，只能说明没有按冻结规则精确匹配另一个候选。实际上32/36个ASR结果和10/12个Phoneme结果同时不匹配任一候选；这不是零混淆或候选区分能力通过的证据，也不是KWS误唤醒率测试。详见 [independent-quality-review.json](independent-quality-review.json)。

### 声源分组

| 声源组哈希 | 候选 / 分母 | Qwen | Whisper | Parakeet | Phoneme |
| --- | --- | --- | --- | --- | --- |
| 3ff897030bcfa001362e33128cc4a8f5bbffb954dd66e560bc1ae8d594d4d1a8 | MERO / 3 | 0 | 0 | 0 | 0 |
| 3ff897030bcfa001362e33128cc4a8f5bbffb954dd66e560bc1ae8d594d4d1a8 | VOSEN / 3 | 0 | 0 | 0 | 2 |
| d916d764caa97166fceb93bd0b72bcd6c64a5f5bf2d9ac8a0b5db7fb5e2dcd43 | MERO / 3 | 3 | 0 | 0 | 0 |
| d916d764caa97166fceb93bd0b72bcd6c64a5f5bf2d9ac8a0b5db7fb5e2dcd43 | VOSEN / 3 | 0 | 0 | 1 | 0 |

每个声源组含两个候选各3条。冻结生成设计为2个合成 donor 声源 × 2候选 × 3速度变体，来源于4次原始TTS调用；本轮新增TTS调用为0。12条不是12个独立说话人，不能把这批比例外推为总体识别准确率或产品KWS性能。

## 7. 音频有效性与逐条原始哈希

全部为16,000 Hz、单通道、16-bit PCM，WAV音频payload逐字节等于对应PCM。总采样数342,602，总时长21.412625秒；单条时长1.1639375–2.583秒；RMS约−33.70至−22.07 dBFS；削波采样数0。信号完整性通过不等于自然度或正确发音通过。

| Clip ID | 采样数 / 秒 | WAV SHA-256 | PCM SHA-256 |
| --- | --- | --- | --- |
| clip-f820b3f5abf2abd644a1 | 21832 / 1.3645 | c857ddbcddce64f93e6dd713d789a2f531c9a9c85e66e3ff41be516b3f55d577 | ac4ecf5acaf8f09b496cc547efe7d19ad84fa5074be52d6a26c840586ba8cbb7 |
| clip-399c038dc87fbd7d3e1d | 20109 / 1.2568125 | b2b45dc1c252f2074b57ddfdde62b58af12043b3a376a97cb6d7d74dd05232ce | f916689e6403422e0077c1c85cb923e2eeae090aa5ea09c5d8980a5f38af2ab2 |
| clip-6cf42fe35d6d171a2358 | 18623 / 1.1639375 | 1c627d47aa6c49e247cdb15cd4c49e18ef6fd3e6880466c7361da673c55a3110 | 83716f2d05259ce64f34ee8b63086106790f4f2ee10206ad0306b09be7f56bc1 |
| clip-c14f713389efbd4d28cf | 41328 / 2.583 | 580b3097997373d4ea10d7fa5cf65b7f7965b739dfca0868dfa19ede7e2850eb | 89bab5f335268b7e01bc4c3111c55ae8e754670c2574fde9309c5120ea1a545d |
| clip-f3f56140bc5ec5ebc1f5 | 38029 / 2.3768125 | 5512200f59436907f9b06d73befd9315ce709386bd58805eea7a0aa2a450c8f9 | 59ba4665e141fbefec1d0fa007e0b028fd448dad28112ecfc5377a83c61512ca |
| clip-680a50a3f72ca893f3c1 | 35235 / 2.2021875 | 9cc933ab2868a5d76ba124330e44127dcdb1eee26230f02fad335a2e291842a4 | 4628cd19d20b286f56081b816aa4f12f40690882f6a6e7e899a7a93acd42a5e1 |
| clip-f4d24064ae69ac72292e | 27398 / 1.712375 | 62aa8e4928d13d097bbe75cf1b363b4bed959b3d611caa355043c4cc5c0d73cb | 34b1a1aca24baf6bd73b7b64431a35d96605531ac218a5362a5a83d3397d74a6 |
| clip-6301fafa12fd810dc45c | 25229 / 1.5768125 | f8ac96430c4c00cbfb755240ef892be70ed0f93bce4c7bb0a1336fd55ef3928b | 1e081d7e3d0e904b52d84d7ebb48a3e21ef0259b7bc6b86a0d3fb378680595a3 |
| clip-87d1b664e4a604179b01 | 23386 / 1.461625 | 4270a037e827dc33c835147fbe413af8eecb885a68c9516d3632d99478b4d3b9 | 8ee86b93616265a7686ae50ed93017650107e605d6df45f69a4f9288886a42c5 |
| clip-f81525e827c0dd35fef7 | 32964 / 2.06025 | 520eb75ec0c45a5f1581f69a31623c6e2ee5ff52c8ed526598712764d1ea8409 | 2347147edb6f8e4603970c077b8c4d19e6e9fbfc4a002dda0d64e7abc28ce123 |
| clip-058d1f426affbc3811d8 | 30349 / 1.8968125 | 5fac960783472106f007e259037d22f2b64f359a14b0527d9887d936b61f0435 | 8376ea272cc2e81c51c79260eaa427b2d3f726dbb9b9861abc925faa585be5fe |
| clip-6756af22ebee5877ea9f | 28120 / 1.7575 | d2bc71e577ebcd050c3a4aefce37d56f939c3f085095998b3731362f67a4373c | 16d7ad8cd14fe26cabba808064065524aecfdf6125576fe5c468fc1ef22aa622 |

## 8. 隐私、盲审和已发生的边界事件

**当前公开输出隐私检查通过。** 六类 Canary 覆盖原始转写、归一化转写、目标文本、IPA、Phone Tokens、私有错误文本，normal/-O/-OO均通过。公开相关15项测试×3模式=45通过，完整无模型矩阵50项×3模式=150通过。实际ZIP只含 `aggregate-status.json` 和 `artifact-index.json`；生产白名单验证与独立标准库验证均通过。详见 [privacy-verification.json](privacy-verification.json)。

**文件释放顺序通过，进程级严格盲审未通过。** 实际步骤先验证盲包、完成四观察器、封存目录，再下载full源并计算标签评估。封存成功日志时间为12:48:29.5966659 +08:00。可是Phase A导入了生成模块，该模块的目标/候选/发音源码常量进入Python进程；代码哈希检查也读取相关源文件。模型输入没有使用这些常量，且Qwen context为空、Whisper prompt/prefix为空，但不能据此声称进程与标签完全隔离。详见 [blindness-scope-audit.json](blindness-scope-audit.json) 和 [execution-verification.json](execution-verification.json)。

**本轮确有历史 Calibration/Locked 误读，不能回溯改写为未发生。** 前两次PR CI因历史Workflow订阅全局retention文件而触发4个音频audit Job：fresh24-sealed两次读取96条（每次含calibration16、locked-test16）；locked8两次读取32条locked-test。它们实际读取WAV与PCM内容，并非仅查metadata；历史模型Job均跳过。另3个旧标题含LOCKED的Job实际仅DEV，已明确排除出禁读事件。

| 历史链 | PR CI Run | Job | 冻结Artifact | 实际禁读范围 |
| --- | --- | --- | --- | --- |
| fresh24-sealed | 46574738663 | 142394656747 | 14507208152 | calibration16 + locked-test16 |
| fresh24-sealed | 46575094383 | 142395610416 | 14507208152 | calibration16 + locked-test16 |
| locked8 | 46574738907 | 142394492615 | 14512598412 | locked-test32 |
| locked8 | 46575094316 | 142396010255 | 14512598412 | locked-test32 |

97份历史Workflow触发边界已集中修复。最终PR的51个受保护Job全部明确跳过；实际main执行为46个明确跳过、5个所在Workflow未触发。本次修复后的真实观察器Run没有打开这些历史数据，但修复不消除先前事件。详见 [legacy-ci-data-boundary-incident.json](legacy-ci-data-boundary-incident.json)。

五个旧公开泄漏Artifact已由清理Run `46577600768` / Job `142403891204` 删除：15295706237、15295930057、15295396287、15294874510、15294854617；Workflow对每个删除后GET断言404，且源Run的独立列表仅剩Full、Blind及modelprep。不能从删除推断此前没有暴露或没有副本。冻结Full/Blind不变。见 [cleanup-38599-audit.json](cleanup-38599-audit.json)。

## 9. CI、工程修复及 pipeline 状态

PR #405历史合并与恢复分支已核对；#409最终HEAD与分支HEAD一致后按精确expected-head合并。历史零Job故障来自未引号保护的含冒号YAML步骤名称；原始四观察器在`python -S`下无法看到虚拟环境依赖，均停在forward前。当前执行将stdlib监督器与带site-packages的模型Python进程分离，并修复原生返回/Capture解耦、原始回读、调用计数、文件封存及公开allowlist。删除已消费且含不安全上传路径的旧生成Workflow，原始生成Commit与Artifact保持冻结。

| 验证层 | 结果 |
| --- | --- |
| 本地无模型矩阵 | 150/150 |
| 历史Workflow YAML / Bash | 97/97；578/578 |
| 最终PR CI | 113个：105成功、8跳过、0失败 |
| 实际main CI | 98个：90成功、8跳过、0失败 |
| 实际验证Job | verify 142403884177；source-contract 142404333308；observers 142404657713，均成功 |
| mandatory gates | verify、saved-public-evidence、retained-publication-bytes保持启用并通过 |

`jiying2007/kws-pipeline` 已完成只读审计，固定main为 `eb0c82309ef96214559d127216a5d053206334ac`。训练保持关闭，源状态为WAITING_FOR_VOXCPM_G3_SOURCE / NOT_BOUND；原96条、6 TRAIN+2 DEV声源门槛没有被12条pilot替代。没有修改KWS权重、触发训练或产品晋级。详见 [pipeline-readonly-audit.json](pipeline-readonly-audit.json)。

## 10. 归档、复核入口与最终决定

| 归档对象 | 字节数 / SHA-256 |
| --- | --- |
| 公开ZIP / 15454036090 | 14494 / 25ce530e4e255b57b5c3717bcbc4dcb3b180bf96ba84ad1f25cf739945d09c14 |
| aggregate-status.json | 62871 / 32a886d71af53e57e447e9b9c499545ddc8ae500159bd3b11b84a972e1ebb6cf |
| artifact-index.json | 563 / ee6e916e82fdbbccd7aacc7b881d753ca383eb79f17361989042b712c087798f |
| 独立回读报告 | ff12067f07e914409db6b0e2722b55be1cf7ec863c18b354fe211cbc6d791da4 |
| 独立质量复核 | f06d439fb11ada270212c1f8259f293bb3d59554c48d3e0711ffd105295aa912 |

本报告与完整公开证据固定在独立归档分支 `evidence/voxcpm-v7-acceptance-46577598642`，其父提交就是实际执行 Commit。归档没有另开重复执行 PR，也不再次推送 main。已检查执行 Commit 的全部323份 Workflow：308份订阅push的分支过滤均不匹配该归档分支，无on.create订阅。见 [archive-trigger-audit.json](archive-trigger-audit.json)。

精确公开ZIP另存 [public-artifact-15454036090.zip](public-artifact-15454036090.zip)，保证公开证据与Actions下载原字节相同。原始生成音频继续引用冻结源Run及其原Artifact；没有新上传含目标文本的full源包。私有原始转写、IPA/Phone Tokens与异常文本按要求仅在受控临时runner中处理，公开归档保存完整安全投影及哈希承诺，不宣称私有原文已经公开或能够由哈希恢复。文件级归档清单见 [evidence-index.json](evidence-index.json)。

可在不加载模型的条件下复核公开结果（输出路径需为尚不存在的新文件）：

```bash
python -I -S -B research/voxcpm-v7-acceptance-20261201/independent_public_readback.py \
  --public-directory research/voxcpm-v7-acceptance-20261201/public-46577598642 \
  --source-integrity research/voxcpm-v7-acceptance-20261201/source-integrity.json \
  --output-json /tmp/voxcpm-independent-readback-new.json \
  --expected-recovery-run 46577598642 \
  --expected-recovery-commit 38599c8e5db87adeb6e375e4323a979f52bb45e8
```

**最终决定仍为 NOT_ACCEPTED。** 实际收集与回读完成；机器发音门槛失败；严格盲审及本轮数据边界失败；自然度尚待独立盲听，商业衍生权利未获确认，产品晋级和训练均不允许。48次本批调用预算已经用完，后续归档和复核没有新增推理，也没有改变门槛迁就结果。
