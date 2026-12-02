# Flite 多模型浊音均值修正

本目录保存 KWS 开发合成源使用的 Flite 补丁。适用上游提交为 e9e2e37c329dbe98bfeb27a1828ef9a71fa84f88。现有研究的原始生成器、输入和观察结果按原版本复现。新登记的研究可以单独绑定修正后的源码、可执行文件和声型。

ClusterGen 对同一帧可能有多个声学参数模型。原来的循环在第三个模型处使用前两个模型的均值计算新均值，却少计了前两个模型的权重。三个模型返回同一个数值 x 时，原式得到 2x/3。补丁将每个模型的值除以模型总数再累加，得到等权均值。音素表、声型参数、时长和声码器均使用原实现。

在干净的上述提交上应用补丁，重新编译即可从普通的 Flite 合成入口使用修正。以下命令在已取得的 Flite 源码根目录运行，PATCH_DIR 指向本目录。

~~~sh
python "$PATCH_DIR/verify_voicing_mean.py" .
git apply --check "$PATCH_DIR/voicing-mean.patch"
git apply "$PATCH_DIR/voicing-mean.patch"
./configure --with-audio=none --disable-shared
make -j1
~~~

验证包含两个层面。对 20 条有原始波形和时钟的历史合成输入，原实现全部逐字节复现。修正后，12 条单模型控制的 PCM 均与原件一致。8 条三模型输入中有 2 条波形发生变化，共恢复 2 个有声帧，冻结的第十版发音评分器在两条上的最终判决均相同。另从干净源码完整构建原版和修正版，通过链接其静态库的公开 C API 回放 8 条三模型输入，两套各 8 条均与配对实验的 PCM 完全一致。

native-result.json 记录总体数量、上游源码身份、补丁身份及私有实验摘要。逐条声学数据随研究证据包保留。既有正式 G1 仍未通过。

## 上游补丁上下文的许可声明

~~~text
Language Technologies Institute
Carnegie Mellon University
Copyright (c) 2007-2017
All Rights Reserved.

Permission is hereby granted, free of charge, to use and distribute
this software and its documentation without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of this work, and to
permit persons to whom this work is furnished to do so, subject to
the following conditions:
1. The code must retain the above copyright notice, this list of
conditions and the following disclaimer.
2. Any modifications must be clearly marked as such.
3. Original authors' names are not deleted.
4. The authors' names are not used to endorse or promote products
derived from this software without specific prior written
permission.

CARNEGIE MELLON UNIVERSITY AND THE CONTRIBUTORS TO THIS WORK
DISCLAIM ALL WARRANTIES WITH REGARD TO THIS SOFTWARE, INCLUDING
ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS, IN NO EVENT
SHALL CARNEGIE MELLON UNIVERSITY NOR THE CONTRIBUTORS BE LIABLE
FOR ANY SPECIAL, INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN
AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF
THIS SOFTWARE.
~~~
