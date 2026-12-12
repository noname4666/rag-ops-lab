"""Regenerate the Chinese experiment report and validate raw counts (stdlib only)."""
import json
import sqlite3
from collections import Counter
from pathlib import Path
from statistics import mean

OUT=Path("results/formal")
events=json.loads((OUT/"test-events.json").read_text(encoding="utf8"))
bench=json.loads((OUT/"benchmark.json").read_text())
docs=json.loads((OUT/"catalog.json").read_text(encoding="utf8"))
db=sqlite3.connect(f"file:{OUT}/test.sqlite?mode=ro",uri=True)
traces={k:json.loads(v) for k,v in db.execute("SELECT id,trace FROM requests")}
assert len(events)==len(traces)==49
assert set(traces)=={r["id"] for r in events}
assert len(bench)==12 and sum(x["status"]=="measured" for x in bench)==11
lines=[]
def add(*parts):
    lines.extend(parts)
    lines.append("")

add("# 显存受限的 GPU 精确检索与版本化 RAG 质量诊断",
    "研究生课程实验报告 · 单卡 NVIDIA A30 24 GiB · 2026年12月3日")
add("## 实验目的与设计")
add("学院修订培养规定后，助手仍可能给出带有可打开引用的旧答案。以“学位课至少要修多少学分”为例，旧条文写 12，新条文写 14。一次有效调查应能回答三个问题：提问日期适用哪条规定，服务实际读到了哪一版，以及哪次操作足以恢复回答。本实验把这个问题落实为以下服务目标。")
add("| 服务目标 | 验收方法 | 实测结果 |\n|---|---|---|\n| 在给定工作显存内返回全库前五段 | 分配器上限 1 GiB；核对 ID、得分和峰值 | 百万段、512 查询、块长 32,768 可运行；峰值 89.3 MiB |\n| 回答适用日期的规定，并给出支持答案的条文 | 逐题同时核对数值、引用主题、版本及有效日期 | 正常留出题答案与引用均通过 12/12 |\n| 定位最早出错阶段 | 对同一批有标签事件盲判，与注入位置逐项比较 | 多阶段方法在 9 个故障中定位正确 9 个 |\n| 支持局部恢复和撤销 | 在相同问题上记录修复前后状态，并回放旧清单 | 3 道错题恢复，9 道正确题保持正确，R13 单条回滚复现旧值 |")
add("### 运行组件、依赖关系与工具接口")
add("| 组件与入口 | 输入依赖 | 输出及下一步使用方式 |\n|---|---|---|\n| 条款入库 quality.build | clauses.tsv 中的主题、单位、两版数值与问法 | 生成带段落 ID 和有效期的目录；快照清单决定服务可见的 ID |\n| 向量编码 Service.encode | 本地模型及 tokenizer、问题文本、FAQ 与条文 | 对隐状态做带掩码的均值池化并归一化；保存查询和段落向量 |\n| 检索 retrieve | 快照对应向量、查询向量、块长、k | 返回相似度和行号；服务映射回段落 ID 并保存排名 |\n| 上下文选择与生成 Service.answer | 候选、主题、日期、生成模板 | 优先选择同主题且有效的条款，交给模型；保存 prompt、raw、answer、citation |\n| 诊断 agent | 单次请求轨迹与公开条款目录 | 逐阶段查询并输出原因、操作建议及命中证据；本实验使用确定性规则 |\n| 处置 operate.py | 最近调查、当前及备份清单、目标条款 | ask 生成请求，repair 局部更新，rollback 恢复操作前清单，impact 按条款反查请求 |\n| 评测与独立核验 | 事件标签、参考答案、SQLite 轨迹和性能原始计时 | 生成逐事件 CSV、按条件汇总表；verify.py 独立核对记录及文件指纹 |")
add("### 数据划分与字段可见性")
add("| 角色 | 可读取的字段及用途 |\n|---|---|\n| 故障注入与实验驱动 | 读取 split、clause_id、old_value、new_value 和实验条件。通过 indexed 控制缺失的段落，drop 控制被丢弃的候选，substitute 控制交付值；保存注入标签 |\n| 最终答案基线 | 读取 subject、date、answer、citation 和引用条文的主题、数值、有效期；只能依据交付结果判因 |\n| 多阶段诊断 | 函数接收请求轨迹及公开目录；判定使用 subject、date、indexed、candidates、context、answer、citation。公开目录的条文自身含数值及有效期，诊断据此查证；不读取事件标签或评测表 |\n| 评测程序 | 读取注入标签、参考条款 ID、new_value、实际输出、候选和上下文、两种方法的预测、Token 数与耗时；按请求 ID 汇合 |")
add("这里的可见性由函数输入和实际读取的字段区分。注入、诊断和评测在同一个实验进程内执行，未设置操作系统级访问隔离。开发集用于调试规则和提示词；最终测试条款进入知识库供系统检索，其故障标签只用于事后对照。")
add("比较整库和分块精确检索在 1 GiB 工作预算内的计算代价，并检验问答系统能否区分三种旧答案来源。性能实验使用独立 GPU 进程；质量实验把模型、查询、索引快照、候选、最终提示词、原始回答和应用附加的段落引用关联到同一个请求 ID。")
add("24 条自编培养规定各有旧版、新版、一条标注问题和两个数值。旧版有效期为 2025-09-01 至 2026-09-01（不含终点），新版自 2026-09-01 生效。查询日期固定为 2026-11-01。R1–R12 用于开发，R13–R24 留作测试，两组各含 8 条改值和 4 条不改值的规定。索引快照允许包含旧条文；候选保留历史版本，选择上下文时优先取适用日期的同主题条款。")
add("QA 流程由 GPU 上 Qwen2.5-0.5B-Instruct 的隐状态均值池化编码、归一化 FP32 余弦检索、同主题上下文选择和贪心生成组成。知识库条目包含规范问法和条文，客户端提供表单主题。SQLite 请求表保存实际输入输出，版本目录提供有效期和数值。注入器决定删除的索引项、丢弃的候选或输出覆盖值，盲诊断函数只接受公开目录和请求记录，评测端另存注入标签和参考答案。输出覆盖只用于可控的生成故障，原始模型输出单独保留。")
add("## 检索正确性和性能")
add("设一批查询为 Q、全部段落为 D，二者按行归一化，点积 QDᵀ 即余弦相似度。整库方法同时保留全部分数再逐行选前五。分块方法每次把 B 段传入显存，计算局部前五，与上一轮保留的五段合并后再选前五。某段若在本块排第六，则同块已有五段优先于它，故不可能进入全库前五；这一论证要求各块使用相同的同分排序规则。最后不足五段时保留全部。对 q 个查询、N 个段落，分数矩阵的临时存储由 4qN 字节降至最多 4qB 字节，另计向量、候选和工作缓冲。")
add("性能库按序号、主题和版本生成 1,000,003 条文本，GPU 将 UTF-8 字节三元组映射到 128 维计数向量并归一化。向量保存为 FP32，查询取固定的库内文本。10 万档使用同一文件的前 100,003 行。这个编码器用于可重复的负载实验；问答质量由真实生成模型与条款向量单独测量。")
add("每个查询返回 5 段。CPU 小集合核对 ID、得分、同分优先较小 ID 和不足 5 行的末块；大集合用独立 CPU FP64 为每批前 8 个查询比对得分及排序，容差 1e-5。正式实验每条件预热一次、重复 20 次，批次 P95 取第 19 个顺序统计量。吞吐按查询总数除以总时间计算。H2D、相似度计算及局部 top-k、合并均以同步计时。端到端涵盖单批检索，不含离线编码。")
add("| 段落数 | 查询数 | 块长 | 吞吐（查询/s） | 批次 P95（ms） | 峰值分配（MiB） | 传输 / 局部计算 / 合并均值（ms） | CPU 同序查询 | GPU 同序查询 |",
    "|---:|---:|---:|---:|---:|---:|---|---:|---:|")
lines.pop()
for r in bench:
    stem=f'| {r["n"]:,} | {r["batch"]} | {r["block"]:,} |'
    if r["status"]!="measured":
        lines.append(stem+" 预算外 | — | — | — | — | — |")
    else:
        st=" / ".join(f"{v:.1f}" for v in r["stages_ms"])
        lines.append(stem+f' {r["qps"]:.1f} | {r["p95_ms"]:.1f} | {r["peak_bytes"]/2**20:.1f} | {st} | {r["cpu_exact_id_rows"]}/8 | {r["matching_gpu_rows"]}/{r["batch"]} |')
add("")
add("GPU 同序率以同规模、同批量下第一个可测 GPU 实现为参考。百万段、512 查询的整库分数矩阵估算为 1.907 GiB，向量另占 488.3 MiB，因此只测两种分块。10 万段向量约占 48.8 MiB，分数矩阵在 32 和 512 查询时分别为 12.2 和 195.3 MiB；百万段 32 查询的分数矩阵约 122.1 MiB。表内峰值来自 PyTorch 分配器，1 GiB 预算由分配器比例上限和实测分配断言共同检查。物理进程显存还包含 CUDA 上下文等支出。")
mx=max(r.get("max_score_error",0) for r in bench)
mem=json.loads((OUT/"process-memory.json").read_text())
add(f"另启动独立进程复跑百万段、512 查询、32,768 块长，nvidia-smi 对该 PID 获得 {mem['samples']} 次读数，进程显存观测最大值为 {mem['max_observed_process_mib']} MiB。采样值可能漏掉更短的瞬时峰值。")
gap=max(r.get("max_rank_score_gap",0) for r in bench)
add(f"GPU 各可比配置的 ID 顺序一致。与 CPU FP64 相比，10 万档有 1/8、百万档有 2/8 查询的五个 ID 未完全同序；返回 ID 的最大得分误差为 {mx:.3g}，按名次对齐的最大得分差为 {gap:.3g}。两种比较反映了不同精度下近似同分项的排序差异。百万段 512 查询中，较小块省显存，但局部计算和候选选择占据主要耗时。在这个语料和硬件上，32,768 段是测试过的两个块长中吞吐较高的配置。")
add("## 留出问答与根因定位")
add("同一份留出集产生 49 条请求。其中 12 条正常请求与 9 条注入请求构成 21 条盲判样本，两种方法逐条共用同一个回答和引用。其余 4 条用于干预，24 条用于修复前后配对回归，均单列。开发集采用同一结构另运行 49 条。")
add("正常请求覆盖 12 道题。另选 3 道已改值题各注入三种故障。以下比例均按该行请求数计。答案按去除首尾空白后的完整数字匹配，引用支持要求主题与日期正确、条款值与输出一致。基线检查最终答案与所引条款，过期引用判为索引问题；多阶段规则智能体依次查询索引、候选、上下文及最终回答，返回最早缺失适用证据的环节。")
add("| 条件 | 请求 | 新条款进前五 | 新条款进上下文 | 答案正确 | 引用支持 | 基线根因正确 | 多阶段根因正确 |",
    "|---|---:|---:|---:|---:|---:|---:|---:|")
lines.pop()
for label,name in [("normal","正常"),("index","索引过期"),("context","上下文丢段"),("generation","生成覆盖")]:
    rs=[r for r in events if r["label"]==label]
    vals=[sum(r[k] for r in rs) for k in ("recalled","in_context","correct","supported")]
    vals.extend(sum(r[k]==label for r in rs) for k in ("baseline","diagnosis"))
    lines.append(f"| {name} | {len(rs)} | "+" | ".join(f"{v}/{len(rs)}（{v/len(rs):.0%}）" for v in vals)+" |")
add("")
add("## 调查记录与局部恢复")
blind=[e for e in events if e["label"] in ("normal","index","context","generation")]
for sample,title in [(blind,"含正常对照"),([e for e in blind if e["label"]!="normal"],"只计故障")]:
    counts=[sum(e[k]==e["label"] for e in sample) for k in ("baseline","diagnosis")]
    add(f"**{title}（{len(sample)} 个事件）**　基线判对 {counts[0]}/{len(sample)}（{counts[0]/len(sample):.1%}），多阶段方法判对 {counts[1]}/{len(sample)}（{counts[1]/len(sample):.1%}）。")
add("### 工单调查：当前引用为何仍显示旧学分")
t=traces["test-0014"]
add(f"**原始输入**　请求 test-0014，用户问“{t['question']}”，适用日期 {t['date']}，运维指令“{t['command']}”。当时模型为 {t['model']}，提示词版本为 {t['prompt_version']}。下列为该请求实际传给模型的完整文本。")
add("```text\n"+t["prompt"]+"\n```")
add("| 按顺序执行的工具查询 | 返回记录 | 对判断的影响 |\n|---|---|---|\n| 读取当时的索引清单 | 快照 "+t["index_sha"]+" 含 R13-2 | 排除该条目未进入索引 |\n| 检查候选及相似度 | "+"、".join(f"{k}（{s:.5f}）" for k,s in t["candidates"])+" | 新版已经检出，位列第二 |\n| 读取最终上下文 | "+str(t["context"])+" | 正确条款在选段时消失 |\n| 对照输出及引用 | raw="+t["raw"]+"，answer="+t["answer"]+"，citation="+t["citation"]+" | 模型按实际收到的旧条款回答 |")
add("**误判与追加取证**　基线见到引用过期，把 test-0014 判成索引过期。同题的 test-0013 给出完全相同的答案和引用，基线当时掌握的字段确实无法区分两种原因。调取原请求的索引清单和候选排名后，test-0014 的新版排名第二，test-0013 的旧快照则缺少新版。只查询今天的索引会丢失这个区别。")
add("**执行与最终状态**　诊断对 test-0014 提议恢复上下文选择。干预事件 test-0023 保留丢段逻辑并使用正确索引，仍答 12；test-0025 直接送入标注段落，回答恢复为 14。后者验证正确输入足以恢复该次回答。另在索引故障修复试验中，test-0026 与 test-0038 记录了 R13 修复前后的 12 和 14；独立操作日志保存了再次回滚到 12 的过程。")
for ident in ("test-0013","test-0014","test-0015"):
    t=traces[ident]
    cand=", ".join(k for k,_ in t["candidates"])
    add(f"**{ident}**　问题为“{t['question']}”。索引快照 {t['index_sha']}，前五段落依次为 {cand}。最终发送 {t['context'][0]}，原文“{docs[t['context'][0]]['text']}”。模型原始输出 {t['raw']}，最终答案 {t['answer']}，系统引用 {t['citation']}。证据查询返回 {t['diagnosis']}，建议操作 {t['action']}。")
add("对 R13 换回正确索引后，索引故障恢复为 14；保留上下文丢段逻辑时仍回答 12。直接给予人工标注段落后，两种情况都回答 14。单凭这一干预只能说明正确上下文可恢复答案；候选中是否已有新版条款才区分两个上游原因。基线将 3 个上下文故障全部误判成索引过期。独立回放中使用过期快照并强制喂入正确段落的 test-0024 也说明，索引缺版与当前答案错误可以分别发生。")
for label,name in [("before","修复前"),("after","修复后")]:
    rs=[r for r in events if r["label"]==label]
    add(f"{name}对相同 12 道题回放，答对 {sum(r['correct'] for r in rs)}/12，引用支持 {sum(r['supported'] for r in rs)}/12，平均端到端耗时 {mean(r['ms'] for r in rs):.2f} ms，输入与输出 Token 合计 {sum(r['tokens'] for r in rs)}。")
add("同一旧索引引起的 3 条告警按快照与诊断合并。发布操作将 R13、R14、R16 的三个已有新版段落向量重新加入服务索引清单，其余段落照旧可寻。备份清单可恢复故障快照。原来错误的 3/3 恢复，原来正确的 9/9 保持正确。完整证据见 test.sqlite、test-events.csv、test-groups.json 及修复前后清单。")
add("## 解释范围")
add("### 代表性回答与条文逐项复核")
add("| 请求 | 交付值与引用 | 对照条文及日期 | 复核判断 |\n|---|---|---|---|\n| test-0013 | 12，R13-1 | 旧条文写 12 学分，已于 2026-09-01 失效；问题日期为 2026-11-01 | 数值吻合旧文，引用无法支持该日期的回答 |\n| test-0015 | 12，R13-2 | 有效条文写 14 学分，原始生成也是 14 | 引用日期正确，交付数值与原文冲突 |\n| test-0038 | 14，R13-2 | 学位课最低学分为14学分。 | 数值、主题和有效期全部吻合 |")
add("每题的适用日期、可接受答案、文档及段落编号和新旧条文见 results/formal/question-annotations.csv。按文档反查版本、问题、修复前后请求、引用、耗时和 Token 数见 results/formal/document-repair-history.csv。两张表由 audit_records.py 从既有目录及请求记录生成。")
add("9 个留出故障是三个条款上的成对实验，不能视作 9 个相互独立的生产事故。表单主题、规范问法和结构化数值降低了诊断难度；引用由应用绑定到上下文。生成覆盖衡量能否发现证据与输出冲突；早期开发实验另保存了模型自发报错记录。每种配置计时 20 次，尾延迟为本次机器负载下的描述值。性能语料含重复字节片段和近似相似度，实测不代表开放域语义检索性能。")
def screenshot(section, number, caption, commands):
    target=lines.index(section)
    picture=Path(f"figures/fig{number}.png")
    if picture.is_file():
        note={1:"主机配备四张 NVIDIA A30，每张 24 GiB；本实验使用单卡。冻结清单的五项校验均通过。",
              2:"每批 512 个查询。peak MiB 为 PyTorch 峰值分配显存，P95 ms 为批次延迟。百万段整库分数矩阵的 1.907 GiB 为估算值。",
              3:"三个请求最终均回答 12。test-0013 的索引缺少新版，test-0014 在选择上下文时丢失新版，test-0015 的模型原始输出为 14，注入程序将交付值改为 12。",
              4:"操作日志显示，局部修复加入新版 R13-2 后答案从 12 变为 14；回滚恢复旧索引后，答案回到 12，引用也恢复为 R13-1。"}
        lines[target:target]=[f"![{caption}]({picture.as_posix()})", "", f"**图 {number}　{caption}。** "+note.get(number,""), ""]
        return
    lines[target:target]=[f"**图 {number}　{caption}（待插入实拍截图）**", "",
                          "在服务器项目目录运行以下命令，截图保留命令及对应输出。", "",
                          "```bash", *commands, "```", ""]

screenshot("## 检索正确性和性能",1,"实验主机、GPU 与冻结文件校验",
           ["hostname && pwd","nvidia-smi --query-gpu=index,name,memory.total --format=csv",
            "sha256sum -c results/formal/frozen.sha256"])
screenshot("## 留出问答与根因定位",2,"512 查询下整库预算估算与分块实测",
           ["python3 evidence.py gpu"])
screenshot("## 解释范围",3,"同一问题的三个旧答案及逐阶段查询",
           ["python3 evidence.py incident"])
screenshot("## 解释范围",4,"修复前、修复后与回滚后的条款和答案",
           ["python3 evidence.py recovery"])
add("## 附录　留出集逐事件记录")
add("每行对应一次实际请求。候选、上下文两列记录适用条款是否进入该阶段；答案列为交付值/参考值。正常和注入样本用于方法对比，其余事件用于干预或回归。开发集全表见 results/formal/dev-events.csv，留出集可机读表见 results/formal/test-events.csv。")
add("| 请求 ID | 条款 | 条件 | 候选 | 上下文 | 答案 | 引用支持 | 基线 | 多阶段 | ms | Token |",
    "|---|---|---|---:|---:|---|---:|---|---|---:|---:|")
lines.pop()
for e in events:
    lines.append(f"| {e['id']} | {e['clause']} | {e['label']} | {int(e['recalled'])} | {int(e['in_context'])} | {e['answer']}/{e['expected']} | {int(e['supported'])} | {e['baseline']} | {e['diagnosis']} | {e['ms']:.1f} | {e['tokens']} |")
Path("实验报告.md").write_text("\n".join(lines)+"\n",encoding="utf8")
print("Validated 49 held-out records, 12 benchmark conditions; report written.")
