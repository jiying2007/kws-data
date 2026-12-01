# 固定 VoxCPM 1.5 输入与随机性验证

研究补丁以 bluryar/VoxCPM.cpp 的 e5b89534 为基线。冻结生成器以及历史音频不变。新增 CLI 的 `--inspect-input` 只读取 GGUF 词表和文本，调用真实条件序列构造与噪声函数，不初始化神经网络、读取参考录音或写出试验音频。`--seed` 接受无符号 32 位十进制数；在显式指定种子的真实单次解码中，stderr 的 `V7_DECODE` 记录种子、目标 token 数、帧数、上限及停止状态。

`metadata-probe.json` 是本机实跑的无权重检查。四份资产均来自固定官方提交 09c7a389。补丁仅跳过权重读写，沿用原转换器的词表、合并规则、特殊 token 与序列化。实际调用固定 Python 函数 mask_multichar_chinese_tokens 和本机 C++ 二进制。20 个配对覆盖两词、音素、标点和前导空格、重音、字节回退，以及有无克隆提示的直接拼接；另查不同种子、两端边界和 7 种无效选项。

全量复核可运行 `bash research/voxcpm-v7-input-probe/run_original_q8.sh /tmp/original-q8.json`，要求 Python ≥3.11、CMake、C++17 及 CPU 构建环境。脚本先按历史源文件、工具与选项生成 F32 和 Q8 包；分别登记两个整包哈希是否吻合。重建 Q8 必须通过全部八项 tokenizer 原始字段字节摘要、690 个张量的类型分布以及 C++/Python 实测，才可标记为 reconstructed-q8。历史 Q8 只有整个文件 SHA 完全一致才可记为原包。只下载两份权重和四份 tokenizer/config 文件。固定 Q8 为 2e88e1f863fb8ca88bc47fae9ac2fa948a61161df243c91684234880b03865be。该预检不验证实际音频质量或两次完整 TTS 的字节复现性；阶段 B 生成依赖阶段 A 的独立诊断决定。

首次精确复建 [46604301060](https://github.com/jiying2007/kws-data/actions/runs/46604301060) 在 F32 文件哈希处停止。历史转换器用 Python set 迭代恢复 AudioVAE 权重并保留该顺序，生成工作流没有保存 PYTHONHASHSEED。原工作流仅归档准备回执与音频，未归档模型二进制或张量顺序。重建单独固定哈希种子为 0；不能据此恢复未知的历史排序。输入研究结论仅涵盖实际比较过的词表、分词、边界与初始噪声。

完整 Q8 复核 [46605216080](https://github.com/jiying2007/kws-data/actions/runs/46605216080) 的原始回执见 reconstructed-q8.json。解包前独立核对 Artifact 15465313201 的 ZIP SHA-256 b0c7707a3f7ef2f33e9b1249ae5200b85189710aedca6b808d9fffc8f09ee697。重建包的 690 个张量类型、全部 8 个分词器字段、20 对 C++／Python token 测试及 7 个非法种子检查均通过。重建 F32 与 Q8 两个整包哈希均不同于历史身份。没有新增语音生成、语音识别调用或优化器更新。

## 同次原生生成回执

在上述源码与 research-input.patch 基础上再应用 native-acquisition.patch，安装 OpenSSL libcrypto 开发包，以 Release、GGML_NATIVE=OFF 编译 voxcpm_tts。单次 CPU 解码使用 `--native-journal --backend cpu --seed N --threads N --model-path MODEL --prompt-audio SYNTHETIC.wav --prompt-text PROMPT --text INPUT --output mother.wav`。请在清空继承环境的只读模型与源程序挂载中运行。stderr 中恰有一个 V7_DECODE 和一个 V7_NATIVE；后者在母音写完并由原生进程回读后输出。它绑定真实 prefill 序列、目标 IDs、clone 数据块、文本与种子、加载的二进制和 GGUF、解码与 AudioVAE 输出。代码基于 Linux /proc/self/exe 与 OpenSSL EVP。

neutral-acquisition.json 登记一次新编译进程的真实中性合成。该包在独立原版 tokenizer 上完整吻合，共 5 个目标与 12 个条件 IDs。14 个生成帧，停止步为 13（从 0 起）。母音为 98,784 个 44.1 kHz 样本。离线使用 FFmpeg 的 0.92/1.00/1.08 三档 atempo，再转单声道 16 kHz PCM16，分别得到 38,530、35,469、32,853 个样本。每份母音及派生波形的信号活跃界限取 |sample|≥256 的首末位置，左闭右开。此中性样本只检验取证链，启用 G2 仍须取得对应评分体系的真实 G1 通过证据。GGUF 来自维护者的独立发布，模型身份以本次实际整包摘要登记。该实验没有验证第二次生成的逐字节确定性。私有回放用 `python replay_neutral.py EVIDENCE_DIRECTORY`，依赖 Python 3.11+、transformers==4.46.3、tokenizers==0.20.3、gguf==0.17.1 及登记版本的 FFmpeg。

## 后续批次的生产回读

在已通过该版 G1 的生产评估入口传入 `--native-journal DIRECTORY`。在首次生成前，独立冻结设计 raw SHA 及目录中 PLAN.json 的 raw SHA。在独立可信生成方封存母音、原生 stderr、观察输入和派生输出后，将 SEALED.json 的 raw SHA 作为另一项独立登记。不能把未认证目录的自报摘要用作登记值。该 ABI 的外部信任根是独立托管的计划及采集封存；日志本身不含硬件签名。

* 源登记按角色保存 preregistered[role].native_plan_sha256 与 native_acquisitions[role].seal_sha256。计划包含 schema=voxcpm-native-plan-v1、role、batch_id、design_sha256、runtime、sources、mothers 和 rows。runtime 登记 backend、binary_sha256、gguf_sha256、cfg_value、threads、inference_timesteps、两份源补丁 SHA 和 ffmpeg_sha256。采集环境应另行保存构建命令、动态库清单和哈希、型号与许可。
* 私有目录保存 tokenizer/ 的四份官方 JSON 与 utils.py、references/ 下按 WAV SHA 命名的合成参考、mothers/<32位十六进制ID>/{stderr,mother.wav}。sources 以 voice_family 为键，含 origin=synthetic、权利依据、引擎包 SHA、WAV 和 PCM 摘要以及正式批的 source_group_id 与 train/development 角色。mothers 依 ID 登记 voice_family、input_text、prompt_text、seed、reference_wav_sha256、prompt_pcm_sha256、官方 tokenizer 独立生成的 target_ids 与 conditioning_ids。rows 以匿名 id 登记 parent_id、speed 和可选的 crop_16k 半开样本范围。设计行同时登记这些源操作数、arm 和条件。命名细胞使用 verifier 的明确词形与音素表，开放条件单独在设计阶段冻结。
* SEALED.json 使用 schema=voxcpm-native-seal-v1，登记 plan_sha256 及逐母音、逐派生行的摘要。母音对象由 verify_mother 计算，含 stderr/WAV/PCM 摘要、原生样本数与 active_samples。派生行含 pcm_sha256、samples、active_samples。回读从母音按固定 FFmpeg 参数重新导出，直接比较四路观察所见 PCM 的摘要。正式 96 格核验 80 次唯一母音、8 个合成源、逐组条件、各词两个母音三档速度及实际样本长度。
* 生产回读在临时目录执行冻结评分器，经验证的 native_acquisition 同时进入最终证据与 G2 门槛，并重算证据摘要。只有数值、摘要和程序进入公共仓库。真实近音、确认批和正式 96 格均需各自另行封存；此中性实验未执行这些批次。

原生进程逐项返回后，执行 `python automation/voxcpm_native_journal.py PRIVATE_CAPTURE --plan-sha256 PLAN_SHA --design-sha256 DESIGN_SHA --output NEW_HANDOFF`。该命令离线从真实母音制备匿名 controls/blind 和 SEALED.json，输出其摘要供独立托管人登记。将同一份 SEALED.json 放回 PRIVATE_CAPTURE 供准入回读，观察方仅接收 controls/blind。

正式证据的每个 rows 项附 native_source，按同一后台回读的 PCM 与匿名 ID 连接源组、声型、TRAIN/DEV 角色、母音 UID/WAV、clone PCM、参考生成引擎、速度和输入文本摘要。逐行证据及其 rows_sha256 只在私有包中保留，用于跨库阻断调换母音、声源或分组。
正式私有评估输出还包含 native/formal96/PLAN.json 与 native/formal96/SEALED.json 的逐字节原件，其 raw SHA-256 分别从独立计划和采集登记获取。各源组的 lineage.parent_ids 对应本轮实际生成的十个 32 位母音 UID；来源参考的上游祖先单独登记。
