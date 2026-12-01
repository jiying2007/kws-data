# 纯合成发音评分与封存回读

第一轮生产入口为 `automation/english_voxcpm_v7_evaluate.py final-ipa`。词表、音段等价、关键位置和有限阈值网格在 `automation/final_ipa_protocol.json`。四个观察进程用同一批完整匿名 PCM。每条音频的三路转写只供封存诊断。音素自由路径和八类 CTC 边际分数来自同一次 XLSR 前向。

## 第三轮 G1 独立盲测

第三轮使用 `acoustic-ipa` 评分器。18 个声源家族来自三种引擎，排除了前两轮已使用和预留的全部 36 个声源家族。72 条校准和 144 条盲测都在合成前独立承诺，所有 PCM 彼此不同，并排除了登记的 2,420 个历史 PCM。每条匿名音频由四个原生观察器分别处理。

在同一批 72 条校准音频上重选原版本阈值，eSpeak 与 Flite 的正确命名分别为 4/24 和 3/24。新版本按预登记规则分别得到 10/24 和 7/24，两个工作点均零误收。原方案固定格序的平局规则选择了另一组阈值，新版本在该阈值下分别为 9/24 和 7/24。两组实际阈值、正式锁的摘要和同一盲批的复核方案均在生成盲批前公开。

第三轮有 36 条 Flite 返回，其原生音段和每个元音的音节重音均与字典覆盖项逐项一致。108 条 eSpeak 返回的同次音素事件和重音符号均与输入一致。72 条 Piper 使用模型词表和显式 IPA 预检查。三种编码均标记名称首个重读元音，eSpeak 与 Flite 还显式标记 “Hey” 的重音，Piper 的前缀写作 `heɪ`。声源检查能核实各自的符号处理，听感重音仍待独立测量。

正式锁在 144 条盲音频上收到完整回执 576/576。八类中仅 MIRO 同时达到总计 10/12 和每引擎 4/6 的下限，实际为 12/12。MERO 为 7/12，VOSEN 为 3/12。两个目标均在 132 条非目标中误收 0 条。96 条命名音频共正确接纳 39 条，另有 1 条 MERO 被认成 NERO。80/96 条的正确音型排序第一，其中 41 条未达接纳条件。G1 **未通过**，实际 G2 入口按该回执停止。

按原方案固定格序复算，3 条 VOSEN 转为 UNKNOWN，正确接纳从 39/96 降到 36/96，G1 同样未通过。对相同盲音频回读旧版公开锁和本轮校准重拟合的旧版锁，正确接纳分别为 43/96、35/96，错误命名分别为 1、0，两者均未通过 G1。两份旧版工作点在本轮盲测评分前已公开。

[正式盲测聚合结果及文件摘要](../final-ipa-sources/iteration3/blind-result.json) · [原格序盲测](../final-ipa-sources/iteration3/blind-order-check.json) · [同盲音频 v2/v3 对照](../final-ipa-sources/iteration3/paired-blind.json) · [排序与拒收诊断](../final-ipa-sources/iteration3/blind-ranking.json)

[评分器](../acoustic-ipa-v3/README.md) · [预注册来源](../final-ipa-sources/iteration3/registration.json) · [开盲前双阈值承诺](../final-ipa-sources/iteration3/calibration-result.json) · [同音频配对比较](../final-ipa-sources/iteration3/paired-calibration.json) · [两种平局顺序](../final-ipa-sources/iteration3/calibration-order-check.json)

## 第二轮 G1 独立盲测

第二轮以 `aligned-ipa` 子命令运行。72 条新校准音频上的 405 组登记阈值中，361 组零误收，230 组在两个引擎上都有正确命名。冻结工作点的 eSpeak 覆盖为 5/24，Flite 为 11/24。旧评分器在同一批音频上可用组合为 0/48。

独立盲测使用 144 条新合成音频，四路原生回执 576/576。G1 **未通过**。八个命名音型中，0 个达到总计 10/12，1 个在两个引擎上均达到 4/6。MERO 在 132 条非目标上误收 0 条，VOSEN 在 132 条非目标上误收 0 条。本轮停在 G1。

[评分器与运行入口](../aligned-ipa-v2/README.md) · [预注册来源](../final-ipa-sources/iteration2/registration.json) · [开盲前阈值锁](../final-ipa-sources/iteration2/calibration-lock.json) · [同音频配对比较](../final-ipa-sources/iteration2/paired-calibration.json) · [盲测聚合回执](../final-ipa-sources/iteration2/blind-result.json)

## 第一轮执行

1. 在生成前冻结来源谱系、权重版本、角色和声型、独立生成/脚本/房间种子，登记独立的设计文件和原始字节 SHA-256。校准 72 条，盲测 144 条。每个设计行至少含 `id,engine,voice_family,condition_id`，ID 为随机 32 位十六进制。开放类词表在设计的 `open_phones` 中按类别登记，残词行附 `partial_family` 和 `truncation`。为角色独立登记开放短句及文本身份。观察输入树只含乱序匿名 WAV 和 `manifest.json`。
2. 用 `build_blind.py` 制备隔离 worker。调用 `run_blind.sh PRIVATE_RUN PROVIDER MANIFEST_SHA256 ROW_COUNT`。各提供方在自己的只读环境下执行一次，用已登记的原生锁和权重。真实返回的空转写和全空白音素路径均保留原始结果。带真实 started 记录的输入不得再次推理。
3. 封存四路结果后，用独立登记的设计摘要进行回读。运行目录、设计、私有输出均位于仓库之外。输出目录必须尚未存在。

```sh
python automation/english_voxcpm_v7_evaluate.py final-ipa \
  --run "$private_run" --design "$registered_design" \
  --design-sha256 "$registered_design_sha256" --output "$new_private_output"
```

校准仅在对八类均零误收的参数中最大化两引擎较低的命名样本覆盖数。48 个固定组合按注册顺序平局择优。无正覆盖的可用组合时，程序退出 2，并写出带计划分母的 `CALIBRATION.json`。成功时，冻结 `THRESHOLDS.json` 的规范 JSON 摘要，为盲测及后续角色增加 `--lock` 和 `--lock-sha256`。原始文件 SHA 与规范 JSON SHA 分别用于外部输入和跨仓证据对象。

盲测每个命名音型需至少 10/12，并在每引擎至少 4/6。每目标在全部 132 条非目标上需零误收。后续比较与确认按协议另批注册。一次盲测失败后停止放行。重新调整参数使用新的登记和独立盲批。各阶段运行资格由跨仓入口核验。

## 产物边界

`FINAL_IPA_EVIDENCE.json`、声型分组混淆、`PRIVATE_ACOUSTICS.json`、注册文件、阈值锁、原生逐条转写与 logits 均保存在受限目录。原生封存含每条 PCM、四份回执及原生运行时身份的校验信息。每行声学证据记录唯一的分类、OTHER 的具体开放语音或 UNKNOWN。UNKNOWN 不能赋负例。正式两条普通语句使用各自登记的音段支持身份。

允许发布的投影为 `CALIBRATION.json` 或 `GATE.json` 的明确计数及摘要。完整计数代码从计划行读回，无法校验原始输入或回执时返回错误。功能夹具从主入口走完整回读，运行 `python -m unittest discover -s automation -p test_final_ipa_evaluate.py -v`。夹具结果不计入神经模型调用或研究样本。

## 2026-12-01 第一轮实际校准

72 条不同的合成 PCM 全部生成并由四个冻结观察器完成 288 次原生推理。48 个登记阈值组合中 24 个做到零误收，两个引擎各自在这 24 个组合上的有效命名样本最高均为 0/24。程序停止，未签发阈值锁。计划的 144 条保留盲批未生成。

在八类整句 CTC 排序中，两个引擎的指定音型均有 15/24 独占第一。对 24 条命名样本自由解码时，完整匹配规定前缀的数量分别为 eSpeak 0 条、Flite 3 条。当前协议从该前缀定位名称并检查关键音段。通过这次校准无法取得训练用发音评分器或判断两候选优劣。

[来源登记](https://github.com/jiying2007/kws-data/blob/11901e9d69af301889f3ff91b75b6dca95a2be1b/research/final-ipa-sources/registration.json) · [聚合回执](public/final-calibration-20261201.json) · [私有档案的独立计算入口](read_final_calibration.py)

## 跨批放行

生产命令的 `final-ipa` 子命令使用已登记声源、评分器和盲观察 worker 的摘要。新研究可指定 `--source-registration` 和独立冻结的原始文件 `--source-registration-sha256`。将已封存的校准批目录传给 `--calibration-run`，验证器从其中的四路回执、音素 logits 和设计文件复算工作点并核对阈值锁。第一轮校准后，原先保留的 144 条盲批继续封存。重新核查该校准批的原始回执不会消耗模型调用。

后续 VoxCPM 采集需要先验证独立登记的 G1 盲测通过回执，再核对生成器的原生证据。第一轮使用的历史解码器只记录目标 token 数，完整 token ID 出自另一次 inspect-input 调用。当前生产入口保留对历史记录的停止判定。新版 CPU 生成器已在一次实际调用内记录目标和条件 token、合成参考、母音和输出 PCM 的关联。生产端和消费端均已用普通英语句子回读这些原生记录，历史冻结求值器继续用于封存复算。

同一机器上的独立种子复核采用相同二进制、权重、参考、文本和线程数。相同种子重现历史波形和 PCM，均为 98,784 个原生采样点。相邻种子返回 84,672 个采样点，两份输出的四路观察器回执共 8 份。三个文字观察器共 6 次准确返回登记的普通句，音素观察器两次均可回读逐帧结果。候选词的 G1 资格由独立登记的盲测产生。

[原生实现](https://github.com/jiying2007/kws-pipeline/pull/885) · [普通句种子复核计数](../final-ipa-sources/iteration3/neutral-seed-diagnostic.json)
