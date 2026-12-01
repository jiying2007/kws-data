# 固定 VoxCPM 1.5 输入与随机性验证

研究补丁以 bluryar/VoxCPM.cpp 的 e5b89534 为基线。冻结生成器以及历史音频不变。新增 CLI 的 `--inspect-input` 只读取 GGUF 词表和文本，调用真实条件序列构造与噪声函数，不初始化神经网络、读取参考录音或写出试验音频。`--seed` 接受无符号 32 位十进制数；在显式指定种子的真实单次解码中，stderr 的 `V7_DECODE` 记录种子、目标 token 数、帧数、上限及停止状态。

`metadata-probe.json` 是本机实跑的无权重检查。四份资产均来自固定官方提交 09c7a389。补丁仅跳过权重读写，沿用原转换器的词表、合并规则、特殊 token 与序列化。实际调用固定 Python 函数 mask_multichar_chinese_tokens 和本机 C++ 二进制。20 个配对覆盖两词、音素、标点和前导空格、重音、字节回退，以及有无克隆提示的直接拼接；另查不同种子、两端边界和 7 种无效选项。

全量复核可运行 `bash research/voxcpm-v7-input-probe/run_original_q8.sh /tmp/original-q8.json`，要求 Python ≥3.11、CMake、C++17 及 CPU 构建环境。脚本先按历史源文件、工具与选项生成 F32 和 Q8 包；F32 与冻结回执哈希不符即停止，用 Q8 回执哈希精确核验后才认可整包模式。只下载两份权重和四份 tokenizer/config 文件。固定 Q8 为 2e88e1f863fb8ca88bc47fae9ac2fa948a61161df243c91684234880b03865be。该预检不验证实际音频质量或两次完整 TTS 的字节复现性；阶段 B 生成依赖阶段 A 的独立诊断决定。
