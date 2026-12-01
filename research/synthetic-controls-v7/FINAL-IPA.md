# 纯合成发音评分与封存回读

生产入口为 `automation/english_voxcpm_v7_evaluate.py final-ipa`。词表、音段等价、关键位置和有限阈值网格在 `automation/final_ipa_protocol.json`。四个观察进程用同一批完整匿名 PCM。每条音频的三路转写只供封存诊断。音素自由路径和八类 CTC 边际分数来自同一次 XLSR 前向。

## 执行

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
