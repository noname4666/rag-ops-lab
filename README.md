# 显存受限的 GPU 向量检索与 RAG 质量诊断

《面向 AI 原生系统的智能运维》课程大作业，选题二。

实验里有一条自编的培养规定，学位课最低学分从 12 改成了 14。新规生效后，问答助手连续三次答了 12。前两次连引用的段落都一样，但只有第一次能靠更新索引修好。

| 请求 | 查询记录里看到的情况 | 出错环节 |
| --- | --- | --- |
| `test-0013` | 索引里只有旧条款 R13-1 | 索引更新 |
| `test-0014` | 新条款 R13-2 排第二，发给模型的只有旧条款 | 上下文选择 |
| `test-0015` | 模型读到新版，也答了 14，交付给用户的值却是 12 | 输出处理 |

第三次用程序把回答替换成了旧值，模拟生成阶段出错。数据库里保留了模型原始输出 `raw` 和最终回答 `answer`，可以直接对照。

## 查看实验记录

在仓库根目录执行下面的命令。这部分只用 Python 标准库，可以在没有 GPU 的电脑上运行。

```bash
python3 evidence.py incident
python3 evidence.py recovery
python3 evidence.py gpu
python3 verify.py
```

前三条依次显示上面的三次调查、修复和回滚日志、每批 512 个查询的性能数据。最后一条核对代码与数据的校验值、条款有效期、98 条请求记录和检索结果。

[24 道问题](clauses.tsv)按条款划分，R1 到 R12 用于开发，R13 到 R24 留作测试。每组有 8 道题的答案随版本变化，另外 4 道保持原值。[逐题标注](results/formal/question-annotations.csv)列出了日期、参考答案和两版原文。

在同一批 9 条故障请求上，只看答案和引用的规则判对了 6 条，漏掉的 3 条都是上下文丢段。加入索引快照、候选排名和实际上下文后，9 条都定位正确。另一次修复试验只补回 R13、R14、R16 的新版段落，12 道留出题中答对的题数从 9 增至 12。

- [逐次请求结果](results/formal/test-events.csv)包含 12 条正常请求、9 条故障请求、4 条干预记录和 24 条修复前后对照记录。
- [请求数据库](results/formal/test.sqlite)的 `requests` 表用 `id` 标识请求，`trace` 字段保存候选、提示词、回答、引用和耗时。
- [条款修复记录](results/formal/document-repair-history.csv)按条款列出修复前后的快照、请求编号、回答和 Token 用量。

## GPU 检索实验

问答中旧版和新版条款可能同时进入前五名。因此这里分别检查两件事。检索程序负责算对前五名，选段程序再根据提问日期找出适用版本。

性能测试使用单独生成的语料。[benchmark.py](benchmark.py) 的 `encode_corpus` 按主题、序号和版本生成文本，在 GPU 上将字节三元组编码成 128 维向量。整库和分块方法共用同一份归一化 FP32 向量，取余弦相似度最高的 5 段。[retrieval.py](retrieval.py) 的 `select` 处理并列得分，`retrieve` 逐块合并候选。`benchmark.py` 的 `measured` 分别记录传输、局部计算和合并耗时。

在一张 A30 上，每批 512 个查询检索 1,000,003 段时，整库分数矩阵约需 1.91 GiB，超过设定的 1 GiB 工作预算。两种分块方法返回的前五名顺序一致。

| 每块段落数 | PyTorch 峰值分配 | 批次 P95 | 每秒查询数 |
| ---: | ---: | ---: | ---: |
| 8,192 | 28.8 MiB | 3,837.4 ms | 158.7 |
| 32,768 | 89.3 MiB | 1,024.8 ms | 506.8 |

较大的块占用更多显存，但减少了局部排序和合并的次数。[完整计时记录](results/formal/benchmark.json)还包含 10 万段规模、每批 32 个查询的结果，以及 CPU 双精度抽查时出现的近似同分排序差异。

## 复现实验

实验环境为 Ubuntu、Python 3.8、PyTorch 2.4.1+cu118、Transformers 4.44.2 和一张 NVIDIA A30 24 GiB。以下命令在 Linux 仓库根目录执行。[环境配置](config/example.env)默认使用 0 号卡和 4 个 OpenMP 线程。

```bash
python3 -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118
python3 -m pip install --target runtime -r requirements-model.txt
source config/example.env
```

### 复现学分问题

从 [ModelScope 的 Qwen2.5-0.5B-Instruct 仓库](https://modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct)下载 [校验清单](model-sha256.txt) 中的五个文件，放到 `models/qwen/`。问答实验用该模型编码条款和问题，再根据选中的条文生成答案。相关代码在 [quality.py](quality.py) 的 `Service.encode` 和 `Service.answer`。

```bash
sha256sum -c model-sha256.txt

# 从缺少新版条款的快照启动，第一次应答 12
python3 operate.py start
python3 operate.py ask --clause R13

# 补入 R13-2，再问一次，应答 14
python3 operate.py repair --clause R13 --instruction 请按新规定回答
python3 operate.py ask --clause R13

# 分别丢弃正确段落、覆盖模型输出
python3 operate.py ask --clause R13 --fault context
python3 operate.py ask --clause R13 --fault generation

# 回滚到旧快照，再次确认回答
python3 operate.py rollback
python3 operate.py ask --clause R13

# 回放一次诊断，查询相关请求，清理本次演示状态
python3 operate.py replay --id test-0014
python3 operate.py impact --clause R13
python3 operate.py clean
```

演示状态写在 `replay-state/`。每次提问都会更新 `latest.json`，要看实际发给模型的文本，可以在下一次提问前查看其中的 `prompt` 字段。

### 重新评测

以下命令会更新本地的实验结果。单跑 GPU 检索时可从 `retrieval.py` 开始，跳过模型下载和问答实验。

```bash
source config/example.env
python3 quality.py dev
python3 quality.py test
python3 audit_records.py

python3 retrieval.py
python3 benchmark.py
python3 memory_check.py
python3 verify.py
```

`retrieval.py` 先在小集合上核对 CPU 与 GPU 的结果。`benchmark.py` 生成约 489 MiB 的向量文件，每组预热一次、测量 20 次。`memory_check.py` 读取这份向量文件，按进程采样显存。实验报告单独提交。
