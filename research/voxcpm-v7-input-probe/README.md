# 固定 VoxCPM 1.5 输入与随机性验证

研究补丁以 bluryar/VoxCPM.cpp 的 e5b89534 为基线。冻结生成器以及历史音频不变。新增 CLI 的 `--inspect-input` 只读取 GGUF 词表和文本，调用真实条件序列构造与噪声函数，不初始化神经网络、读取参考录音或写出试验音频。`--seed` 接受无符号 32 位十进制数；在显式指定种子的真实单次解码中，stderr 的 `V7_DECODE` 记录种子、目标 token 数、帧数、上限及停止状态。

`metadata-probe.json` 是本机实跑的无权重检查。四份资产均来自固定官方提交 09c7a389。补丁仅跳过权重读写，沿用原转换器的词表、合并规则、特殊 token 与序列化。实际调用固定 Python 函数 mask_multichar_chinese_tokens 和本机 C++ 二进制。20 个配对覆盖两词、音素、标点和前导空格、重音、字节回退，以及有无克隆提示的直接拼接；另查不同种子、两端边界和 7 种无效选项。

全量复核可运行 `bash research/voxcpm-v7-input-probe/run_original_q8.sh /tmp/original-q8.json`，要求 Python ≥3.11、CMake、C++17 及 CPU 构建环境。脚本先按历史源文件、工具与选项生成 F32 和 Q8 包；分别登记两个整包哈希是否吻合。重建 Q8 必须通过全部八项 tokenizer 原始字段字节摘要、690 个张量的类型分布以及 C++/Python 实测，才可标记为 reconstructed-q8。历史 Q8 只有整个文件 SHA 完全一致才可记为原包。只下载两份权重和四份 tokenizer/config 文件。固定 Q8 为 2e88e1f863fb8ca88bc47fae9ac2fa948a61161df243c91684234880b03865be。该预检不验证实际音频质量或两次完整 TTS 的字节复现性；阶段 B 生成依赖阶段 A 的独立诊断决定。

首次精确复建 [46604301060](https://github.com/jiying2007/kws-data/actions/runs/46604301060) 在 F32 文件哈希处停止。历史转换器用 Python set 迭代恢复 AudioVAE 权重并保留该顺序，生成工作流没有保存 PYTHONHASHSEED。原工作流仅归档准备回执与音频，未归档模型二进制或张量顺序。重建单独固定哈希种子为 0；不能据此恢复未知的历史排序。输入研究结论仅涵盖实际比较过的词表、分词、边界与初始噪声。

完整 Q8 复核 [46605216080](https://github.com/jiying2007/kws-data/actions/runs/46605216080) 的原始回执见 reconstructed-q8.json。解包前独立核对 Artifact 15465313201 的 ZIP SHA-256 b0c7707a3f7ef2f33e9b1249ae5200b85189710aedca6b808d9fffc8f09ee697。重建包的 690 个张量类型、全部 8 个分词器字段、20 对 C++／Python token 测试及 7 个非法种子检查均通过。重建 F32 与 Q8 两个整包哈希均不同于历史身份。没有新增语音生成、语音识别调用或优化器更新。
