# Falsifiable Memory Evolution 初步研究报告

## 1. 文献调研和问题判断

我把近期 Agent memory / test-time self-improvement 的工作先按“记忆到底在学什么”分成四类。

第一类是反思式和经验式记忆。Reflexion 把失败后的语言反馈写成下一次尝试的提示，ExpeL 从经验轨迹中提炼经验，Voyager 把成功探索沉淀为技能库。这些方法证明了语言记忆可以带来 test-time improvement，但它们的核心问题是：记忆通常以“经验建议”的形式进入 prompt，缺少严格的适用性边界。相似任务会触发相似经验，但相似并不等于可复用。

第二类是长期记忆管理和人物/交互记忆。Generative Agents、MemoryBank、MemGPT、A-MEM 等工作关心记忆的写入、压缩、检索和上下文管理，解决的是“怎么存、怎么取、怎么保持长期一致性”。这些工作对记忆系统工程很重要，但对复杂搜索任务中的错误归因仍然不够直接：agent 错了之后，系统往往知道“这次失败了”，却不知道是检索错、策略错、事实错、工具错，还是经验本身不该被用。

第三类是面向 Agent workflow / skill 的过程记忆。Agent Workflow Memory、SkillWeaver、Agent-KB、Dynamic Cheatsheet 等方法把经验抽象成 workflow、skill、cheatsheet 或跨任务知识库。它们比普通 episodic memory 更接近“可复用行为程序”。但是这些程序记忆仍然大多依赖检索相似度或全局经验权重，缺少执行前的“资格检查”：一个 workflow 被取出来之后，系统没有先问它是否满足当前任务的前提。

第四类是 memory 自进化和 benchmark。MemEvolve 的价值在于把 memory system 本身作为可进化对象，而不是只进化 memory content；Evo-Memory、MemoryAgentBench 一类工作开始把 test-time memory learning 作为评测对象。这一方向的重要趋势是：memory 不再只是 RAG 附件，而是 agent 的一部分可学习认知结构。我们的机会在于提出一种更原则化的 memory 单元，让“自进化”有更明确的局部归因对象。

参考文献包括：
Reflexion ([arXiv:2303.11366](https://arxiv.org/abs/2303.11366))、Generative Agents ([arXiv:2304.03442](https://arxiv.org/abs/2304.03442))、Voyager ([arXiv:2305.16291](https://arxiv.org/abs/2305.16291))、MemoryBank ([arXiv:2305.10250](https://arxiv.org/abs/2305.10250))、ExpeL ([arXiv:2308.10144](https://arxiv.org/abs/2308.10144))、MemGPT ([arXiv:2310.08560](https://arxiv.org/abs/2310.08560))、A-MEM ([arXiv:2502.12110](https://arxiv.org/abs/2502.12110))、Dynamic Cheatsheet ([arXiv:2504.07952](https://arxiv.org/abs/2504.07952))、SkillWeaver ([arXiv:2504.07079](https://arxiv.org/abs/2504.07079))、Agent-KB ([arXiv:2507.06229](https://arxiv.org/abs/2507.06229))、MemEvolve ([arXiv:2512.18746](https://arxiv.org/abs/2512.18746))、Externalization in LLM Agents ([arXiv:2604.08224](https://arxiv.org/abs/2604.08224))。另外我还查了 Agent Workflow Memory、Evo-Memory、MemoryAgentBench 和近两年 memory survey，后续正式论文需要再补全精确版本和系统性对照表。

## 2. 技术选型和基础环境

当前 repo 的 memory 系统已经有统一接口：`BaseMemoryProvider`、`MemoryType`、`PROVIDER_MAPPING`、`get_memory_config`。Flash-Searcher 运行时通过 `--memory_provider` 动态加载 provider，任务结束后用 `TrajectoryData` 把 query、trajectory、result 和 judge 信息传回 memory。因此第三个方法最适合实现为一个新 provider，不需要改 agent 主循环。

本轮新增分支：`feature/falsifiable-memory-evolution`。

新增/修改文件：

- `EvolveLab/memory_types.py`：注册 `falsifiable_memory_evolution`。
- `EvolveLab/config.py`：加入默认配置。
- `EvolveLab/providers/falsifiable_memory_evolution_provider.py`：新方法原型。

已经验证：

```bash
conda run -n mini-swe-agent python -m py_compile \
  EvolveLab/memory_types.py \
  EvolveLab/config.py \
  EvolveLab/providers/falsifiable_memory_evolution_provider.py

conda run -n mini-swe-agent python -c "from run_flash_searcher_mm_xbench import load_memory_provider; p=load_memory_provider('falsifiable_memory_evolution'); print(type(p).__name__ if p else None)"
```

编译和动态加载均通过。真实 XBench 单题 smoke test 曾启动，但外部模型/检索调用长时间无输出，我手动中断；所以当前结论只到 provider 级别可运行和闭环 sanity test，不声称真实任务有效性。

## 3. 新想法：Falsifiable Memory Evolution

我认为 Agent memory 自进化里最根本的问题不是“记忆不够多”，而是“记忆缺少适用性判断”。一个成功经验只说明它曾经有效，不说明它现在有效；一个失败经验也不能直接当知识用，因为没有 ground truth 时失败很难归因。更优雅的 memory 单元应该像科学假设或控制规则：它不仅告诉 agent 怎么做，还要告诉 agent 在什么条件下可以做、做之前要验证什么、执行中要检查什么、什么时候应该停止使用。

因此我提出 Falsifiable Memory Evolution，中文可以叫“可证伪记忆进化”。它的基本单位不是普通文本 memory，而是 memory contract：

1. Strategy：这类任务应该怎么做。
2. Preconditions：这条策略成立需要什么前提。
3. Probes：执行前可检查的适用性探针。
4. Checkpoints：执行中必须完成的中间证据检查。
5. Abort conditions：什么情况下应该降权、停止或不用这条记忆。
6. Falsifiers：曾经让这条 contract 失效的失败边界，只作为限制条件，不作为事实来源。

这和我们前一个 contrastive memory 的区别是：contrastive memory 主要把失败样本变成 caution text，而 Falsifiable Memory 把 caution 进一步变成可执行的 probe/checkpoint/abort 条件。也就是说，失败样本不只是“提醒 agent 小心”，而是在改造这条成功经验的适用域。

第一性原则上，它把 memory 从“相似经验检索”改成“可检验的局部策略”。检索只负责提出候选 contract，probe gate 决定它能不能进入 prompt。这样自进化时的归因对象更清楚：如果 contract 没被检索，是索引问题；如果 probe 没通过，是适用域不匹配；如果 probe 通过但任务失败，是 probe/checkpoint 不够强，需要把失败吸收为新的 falsifier。

## 4. 原型实现

当前原型先用低成本规则实现，不依赖额外 LLM：

- 成功任务会生成一条 contract。系统根据 query 的任务特征打 tag，例如 `counting_or_calculation`、`entity_disambiguation`、`structured_data`、`multimedia_or_web_specific`。
- 每个 tag 对应一组 probe。例如计数任务要先判断候选集合是否可枚举；实体消歧任务要检查是否存在标题、别名、角色、同名实体；多媒体任务要确认具体视频、节目、字幕或来源。
- 检索时先按 tag overlap、词面 overlap、task family、quality score 排名，再执行 probe gate。只有 probe 通过率超过阈值的 contract 才会作为 memory 注入。
- 如果任务失败，而且之前用了某条 contract，就降低其质量分，并追加 abort condition / repair probe。失败样本只进入 `falsifiers`，不会作为答案事实进入长期记忆。

sanity test 过程：

1. 输入一个成功样本：“统计《乐队的夏天》各季 Top5 乐队中一共有多少名女性成员？”
2. provider 生成一条 count + entity + media + structured source 的 contract。
3. 对相似任务检索，probe 通过，返回 contract。
4. 再输入一个失败样本：“节目名单来源不一致导致计数错误”。
5. provider 把它吸收为 falsifier，新增边界：必须检查 source scope、entity definition、answer format，且新增 count/entity 相关 repair probes。

输出文件位于：

```text
storage/falsifiable_memory_evolution_sanity/memory_contracts.json
```

这个 sanity test 已经证明最小闭环成立：成功经验能变成 contract，检索前能 probe gate，失败样本能收窄 contract。

## 5. 初步结果和下一轮迭代

当前结果还不是“方法有效”的证据，只是“方法形态可实现、能接入 repo、能跑通自进化闭环”的证据。它的潜力在于解决了前两轮实验暴露的核心问题：memory 有时有用，有时干扰，而仅靠相似度和 caution 文本不够。Falsifiable Memory 把干扰问题前移到适用性检测，并把失败归因落到 contract 的 probe/checkpoint 上。

下一轮我建议这样迭代：

先做一个 20-40 题的小规模 XBench/GAIA 对照，比较 `cerebra_fusion_memory`、`contrastive_memory_evolution`、`sample_routed_hybrid_memory`、`falsifiable_memory_evolution`。指标不只看 accuracy，还要记录 retrieved memory 数量、probe pass rate、被 gate 掉的 memory 数量、失败后新增了哪些 abort/probe。这样才能证明它减少了错误记忆干扰，而不是碰巧答对。

然后把规则 probe 升级成 LLM-generated probes，但要保持可解析结构。成功轨迹生成 contract 时，让模型输出 JSON：strategy、preconditions、probe questions、observable signals、checkpoints、abort conditions。失败时让模型只做“边界归因”，不写事实答案。这样方法会更通用，也更接近论文贡献。

最后加一个 meta-evolution 层：不是只进化 contract 内容，还进化 probe 模板本身。比如如果很多 count 任务失败都来自 source scope mismatch，系统应该自动提高 count 类 contract 的 source-scope probe 权重；如果很多 multimedia 任务失败都来自字幕/时间戳缺失，就进化出更强的 media evidence checkpoint。这个方向可以和 MemEvolve 的 harness/meta-evolution 接上，形成一个更完整的 AAAI 级故事：memory evolution should optimize not only what agents remember, but how memories are allowed to act.

我的当前判断是：这个方向比单纯“混合记忆路由”更有论文味。路由方法更像系统工程改进，而 Falsifiable Memory Evolution 改变了 memory 的基本语义：memory 不是提示，而是带有效域的可检验策略。这个定义更优雅，也更容易形成清晰的理论动机、方法模块和实验指标。
