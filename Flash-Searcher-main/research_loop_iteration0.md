# Research Loop Iteration 0: 从复现结果出发，而不是从概念出发

这份记录用于纠正上一版“先造概念”的问题。当前阶段不主张新方法已经成立，只记录从文献、复现、case 观察中真正长出来的问题。

## 1. 已读/待复查文献位置

当前相关工作先按可复现实验作用来读，而不是按概念罗列：

Reflexion 和 ExpeL 说明语言反思/经验总结可以提升下一轮 agent 行为，但它们容易把失败写成泛泛提醒。Voyager、SkillWeaver 和 Agent-KB 更接近 skill / workflow / cross-domain experience，重点是把成功轨迹变成可复用程序。Dynamic Cheatsheet 是最接近本实验的 procedural memory baseline。A-MEM、MemGPT、MemoryBank 主要启发长期记忆管理和结构化记忆。MemEvolve 的核心不是某个手写 memory，而是用 meta-evolution 搜索 memory system 本身。

目前要复查的重点不是“谁提过适用条件”，而是这些方法如何处理两个具体问题：第一，失败样本如何进入后续学习；第二，memory guidance 如何约束最终答案口径，而不只是提醒检索步骤。

## 2. 已复现 baseline

本地已有 Flash-Searcher + DeepSeek-V4-Flash + xBench DeepSearch 前 20 题复现结果，原始 JSON 在 `runs/xbench_official/`，不是只靠笔记。

`agent_kb` 是 15/20，主要错在 task 16、17、18，task 10 和 14 没有结果文件，按 timeout 处理。

`dynamic_cheatsheet` 是 13/20，错在 task 3、12、15、16、17、18、19。

`cerebra_fusion_memory` 是 17/20，错在 task 9 和 16，task 14 没有结果文件，按 timeout 处理。它是 MemEvolve 进化出的 memory system，在这 20 题上整体最好。

这一步给出的事实是：MemEvolve evolved memory 确实比两个 EvolveLab baseline 好，但不是全面好。它在结构化多跳、时间边界、候选枚举、计算口径上更强；在视频/表演出场顺序、结构化表格解析和工具卡死上仍然会失败。

## 3. 从 case 观察出的真实问题

task 16 问《喜人奇妙夜》最佳喜剧小队第一轮作品中最后一位出场演员。`cerebra_fusion_memory` 错答刘旸，轨迹里已经搜到了王建华饰唐僧、刘旸饰沙僧，也搜到了“最后出场”相关片段，但最终把剧情后段出现/角色结尾和“演员第一次出场顺序”混在一起。`sample_routed_hybrid_memory` 答对王建华，不是因为它知道答案，而是因为它更早把搜索 query 拉向“出场顺序”和“王建华”，从而拿到更贴近问题口径的证据。这个 case 暂时说明：收益来自检索目标被重新定向，不是来自泛泛的 failure boundary。

task 17 问清华建校到湖畔大学成立期间，中财历任校长哪个姓氏最多。`cerebra_fusion_memory` 答对王，`sample_routed_hybrid_memory` 即使加入失败提醒仍答“王、陈并列”。它的错误不是不知道要枚举，而是把“副院长主持工作、院长、校长、前身负责人、是否跨越截止日期”混成一个统计口径。这里自然语言提醒没有用，因为模型需要的是一个硬约束：先决定哪些 title/role 计入，再统计姓氏；不能在不同来源的职位口径之间随意合并。

task 18 问蔚来在某时间段发售几款轿车。`dynamic_cheatsheet` 错答 3，把 ET5T 算进轿车；`cerebra_fusion_memory` 答对 2，排除了 ET5T。这个 case 的关键不是搜索更多，而是边界项分类：候选列表出来以后，必须对每个边界项做“是否属于题目类别”的裁决。

这三个 case 指向同一个更具体的问题：当前 memory 对“找什么、怎么搜、怎么分解”有帮助，但对“最终答案的口径裁决”约束不稳定。失败往往发生在模型已经拿到部分证据之后，而不是完全没检索到。

## 4. 由问题推出的下一步方法，不先宣称创新

下一步不做新的宏大 memory 架构，而是先做一个很小的模块：`answer_scope_memory`，或者暂称“口径裁决记忆”。它只解决一个问题：当任务涉及枚举、计数、排序、比较时，memory 不直接给答案，而是强制 agent 在最终回答前生成一个结构化口径裁决表。

这个模块从成功和失败 case 中学习三类东西：

第一，`scope_key`：题目中必须先定义的口径，例如“最后出场”是首次出场顺序还是剧情结尾出现，“历任校长”是否包含主持工作的副职，“轿车”是否包含旅行车。

第二，`boundary_items`：容易误计入或误排除的边界项，例如 ET5T、陈岱孙、陈如龙、刘旸/王建华。

第三，`validation_rule`：最终答案前必须执行的检查，例如“每个候选项都要有计入/排除理由”“并列答案必须确认评测是否接受并列”“如果来源 A 和来源 B 的职位口径不同，优先官方职位名”。

这样它不是给 agent 一句“要小心口径”，而是要求 agent 在 final_answer 前输出一个 mini ledger：

候选项、来源、是否计入、计入/排除理由、对应题目口径。

如果 ledger 里仍有 undecided 或 source-scope conflict，就不能直接 final_answer，必须继续查证或给出更保守答案。

## 5. 下一轮实验设计

下一轮只跑一个小闭环，不做大而空实验。

先从已有 raw logs 中抽取 6-8 个 scope-sensitive case：task 16、17、18、19、12、15，再加两个 20 题外候选。用原始 `cerebra_fusion_memory` 和新模块对比。

评价不只看最终 accuracy，还看三个过程指标：是否生成了候选 ledger；错误候选是否被显式排除；最终答案是否遵守 ledger。这样即使小样本，也能看出模块是否真的在解决“口径裁决”问题，而不是碰巧答对。

如果结果显示 ledger 只是增加 token，没有改变答案，就说明方向不成立，需要转向工具层，例如结构化表格解析/视频时间轴工具。如果结果显示 task 17/18 类问题明显变好，但 task16 仍不稳，则说明方法适用于文本口径裁决，不适用于视觉 grounding，需要明确边界。

## 6. 当前结论

上一版“可证伪 memory contract”太泛，确实容易变成概念游戏。基于复现和 case 观察，更扎实的问题应该收窄为：

Agent memory 的主要收益已经不是简单检索经验，而是让 agent 在复杂搜索任务中保持稳定的答案口径。现有 memory 能改善任务分解和检索路径，但不能稳定约束最终候选集合的纳入/排除规则。

因此下一轮方法不应先包装成新理论，而应先实现并验证“口径裁决记忆 + final-answer ledger”能否减少边界项错误。
