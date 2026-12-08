# 金融反馈如何改变 agent harness

**跨工具放行契约。** 运行 `python financial_contract_replay.py` 对照 QuantStats 与 TA-Lib；运行 `python sqlite_financial_contract_transfer.py`、`python sqlite_contract_identifiability.py` 和 `python sqlite_contract_minimal_guards.py` 复现留出转移与不可区分回放。用 `python sqlite_contract_serve.py --surface numeric --scenario after_prepare` 体验可只读金额的 JSONL 证据接口。[工具迁移结果](ORDERED_MEMORY_PROPOSAL.md#同一放行契约迁移到弱可观测工具)

**并发写入下的凭证与结算。** 运行 `python native_cache_decision_commit.py --native`、`python native_cache_atomic_gate.py`、`python native_cache_visibility.py` 和 `python native_talib_concurrent_receipts.py` 复现真实线程实验、提交重验、签名信息购证与跨工具对照。运行 `python native_cache_proof_timing.py` 可重新测量本机凭证耗时。[并发回放与结果](ORDERED_MEMORY_PROPOSAL.md#并发写入下的联合回执与原子结算)

**可执行的检查依赖。** 运行 `python native_dependency_model.py`、`python native_dependency_observers.py` 和 `python native_dependency_cache_epoch.py` 复现模型提案、最短原生探针和签名重置对照。`python native_dependency_joint_release.py` 复现共享缓存边界下的联合账单放行。运行 `python native_dependency_serve.py --view witness --budget 10` 通过 JSONL 提交规则、采购开发探针并评分留出任务。[研究报告](ORDERED_MEMORY_PROPOSAL.md#从真实回执学习检查依赖与缓存作用域)

**真实改版中的决策回执。** 运行 `python native_receipt_quantstats.py`、`python native_receipt_edgar.py` 和 `python native_receipt_billing.py` 重现固定版本、配对反例与逐单计费对照。两个工具脚本可加 `--timing` 重新实测本机费用与耗时，`python native_receipt_serve.py --mode verdict --billing 2` 提供 JSONL 交互回放。运行 `python native_receipt_loss_gate.py` 重现真实工具回执与损失上限的整合实验。[实测报告](ORDERED_MEMORY_PROPOSAL.md#真实工具改版下怎样生成可学习的决策回执)

**工具切换与下游损失。** 运行 `python finch_financial_loss_serve.py --assist` 启动 JSONL 取证与决策任务，或用 `python market_challenge.py finch-financial-loss --spec` 查看匹配回放评分的参数。运行 `python finch_financial_loss_experiment.py`、`python finch_financial_loss_stress.py`、`python finch_financial_loss_voi.py` 重现账单对照、穷举和贝叶斯基线。运行 `python finch_financial_open_registry.py` 验证留出后端与首次失败，运行 `python finch_symbolic_exposure_experiment.py` 复现符号化的等价性与规模测试。[决策损失结果和证明](ORDERED_MEMORY_PROPOSAL.md#工具静默切换时的决策损失上限)

**静默切换下的业务续验。** 运行 `python finch_drift_serve.py --assist --cap 2` 启动有预算的签名续验任务。运行 `python finch_drift_renewal_experiment.py` 和 `python finch_drift_global_probe_ablation.py` 复现错误上限与同探查菜单对照。[续验结果和证明](ORDERED_MEMORY_PROPOSAL.md#静默切换后的续验与错误上限)

**无能力目录时的状态探查。** 运行 `python finch_discovery_serve.py --workload pair --scope stable --assist` 启动有预算的主动探查会话。用 `python finch_capability_discovery_experiment.py` 复现完整价格和作用域对照。[状态探查、业务回包及验收](ORDERED_MEMORY_PROPOSAL.md#没有能力目录时让业务回包兼作探查)

**未支持能力的凭证与整包采购。** 运行 `python finch_negative_serve.py --stream timeout --limit 3` 启动带瞬时故障的购买环境。运行 `python finch_negative_capability_experiment.py` 复现能力作用域、租期和联合采购对照。[真实接口探针与最小割采购](ORDERED_MEMORY_PROPOSAL.md#未支持能力的凭证和整包结算)

**从工具反例学习证据依赖。** 用 `python finch_effect_serve.py --blind --budget 13` 启动跨引擎证据发现任务。用 `python market_challenge.py finch-effect-discovery --spec` 查看诊断预算、逐公式费用和基线。另可运行 `python finch_effect_bundle_prices.py` 复现整工作簿计价对照。[注册干预与留出结果](ORDERED_MEMORY_PROPOSAL.md#从真实引擎的反例学习依赖键)

**FINCH 工作簿证据迁移。** 用 `python finch_release_serve.py --case 2 --limit 5` 启动带模拟读预算的 JSONL 环境。用 `python market_challenge.py finch-release-revalidation --spec` 查看报价与策略对照。[FINCH 回放和工作簿级依赖](ORDERED_MEMORY_PROPOSAL.md#finch-上的付费证据与工作簿级依赖)

**根据行动后悔决定是否回查。** 运行 `python vintage_queue_decision_revalidation_experiment.py` 比较挂价、临界价和实付回查对照，再用 `python vintage_queue_decision_revalidation_stop.py` 核对一次回查何时可能回本。评测入口是 `python market_challenge.py vintage-queue-decision-revalidation --spec`。[决策、价格改版与留出回放](ORDERED_MEMORY_PROPOSAL.md#改版后回查值不值取决于行动后悔)

**证据改版与有限预算回查。** 运行 `python vintage_queue_trace_capsule_experiment.py` 复现旧收据恢复界，运行 `python vintage_queue_trace_reopen_experiment.py` 复现预算对照。用 `python market_challenge.py vintage-queue-trace-reopen --spec` 查看评测入口。[旧证据的恢复界与回查预算](ORDERED_MEMORY_PROPOSAL.md#旧收据能支持哪一种-harness-更新)

**从已验证的逐步收据学习。** 比较只用账单、加上有领取选项时的收据以及使用所有已付费影子步骤的收据。运行 `python vintage_queue_trace_feedback_experiment.py` 复现，另可用 `python vintage_queue_execution_learning_experiment.py` 查看带探索预算的动作对照。[正常执行与轨迹反馈](ORDERED_MEMORY_PROPOSAL.md#让正常执行同时提供学习反馈)

**用已执行账单学习，按预算补查另一侧。** 运行 `python market_challenge.py vintage-queue-invoice-feedback --spec` 查看精确账单与两种区间账单的注册策略。运行 `python vintage_queue_active_invoice_experiment.py` 和 `python vintage_queue_bucketed_invoice_experiment.py` 离线复现。[单侧账单与补查](ORDERED_MEMORY_PROPOSAL.md#一张已执行的账单能告诉-harness-多少)

**从配对账单校准取证策略。** 按工作流留出测试，从领取前后的查询树预测实付节省，再按当前报价决定。运行 `python market_challenge.py vintage-queue-calibrated-claims --spec` 查看注册控制器，运行 `python vintage_queue_interactive_calibration_experiment.py` 复现完整回放。[报价迁移与账单校准](ORDERED_MEMORY_PROPOSAL.md#用实付账单校准查询路径)

**用 JSONL 接入自定义 agent。** 运行 `python vintage_queue_interactive_experiment.py --serve 0 --contract price` 启动一个归档任务。读取首条观察，再把某个动作的 `id` 作为 `{"id":"…"}` 写回标准输入。每次返回收据和新观察，结束时另附独立评分。可切换五种契约，用 `python vintage_queue_interactive_experiment.py` 离线复现参考策略。[协议与报价迁移结果](ORDERED_MEMORY_PROPOSAL.md#把取证策略变成可交互的评测)

**把完整执行的副产品变成后续凭据。** 把实际读到的过期原码和标准码绑定到当前批次，在不同到达时点与领取价格下评估复用。运行 `python market_challenge.py vintage-queue-byproduct-evidence --spec` 查看注册策略，运行 `python vintage_queue_byproduct_evidence_experiment.py` 离线复现。[执行副产物与选择性领取](ORDERED_MEMORY_PROPOSAL.md#从已付费的影子执行中顺带取得凭据)

**通过旧收据核验相对解码规则。** 比较同源、解码关系和完整后端标签，逐步验收重建的影子签名。运行 `python market_challenge.py vintage-queue-anchor-evidence --spec` 查看注册策略，运行 `python vintage_queue_anchor_evidence_experiment.py` 离线复现。[相对解码凭据与价格对照](ORDERED_MEMORY_PROPOSAL.md#直接询问两条收据的解码关系)

**按真实后端授权收据复用。** 拆开路由身份与精确值核验，在同一任务上对照批次混合、身份披露时点与费用。运行 `python market_challenge.py vintage-queue-route-evidence --spec` 查看注册策略，运行 `python vintage_queue_route_evidence_experiment.py` 离线复现。[混合后端与路由凭据](ORDERED_MEMORY_PROPOSAL.md#一张后端身份证明值多少钱)

**静默改版时按实际用到的字段核验。** 先检查原始状态是否已足以重建，然后为影响影子执行签名的过期字段查证当前批次的映射。在同一留出流上比较版本轮询、按影响选探针、使用时核验和完整影子执行。运行 `python market_challenge.py vintage-queue-drift-probe --spec` 查看接口，运行 `python vintage_queue_drift_probe_experiment.py` 离线复现。[静默改版与使用时核验](ORDERED_MEMORY_PROPOSAL.md#静默改版时按实际用到的字段核验)

**跨版本学习收据解码。** 用已核实字段约束可执行候选，在已确认的作用域内复用，并单独验收静默改版、错误外推和审计费用。运行 `python market_challenge.py vintage-queue-codec-learning --spec` 查看入口。[学习语义与改版回放](ORDERED_MEMORY_PROPOSAL.md#从历史工具收据学习可复用的解码规则)

**用低价收据重建影子执行签名。** 对每个可行回复保证还原同一可见任务结果，按实际支出、逐步一致性和改派成效评分。运行 `python market_challenge.py vintage-queue-receipt-reconstruction --spec` 查看接口，运行 `python vintage_queue_receipt_reconstruction_experiment.py` 离线复现。[收据重建与回放](ORDERED_MEMORY_PROPOSAL.md#用少量收据重建一次影子执行)

**从完整轨迹学习付费深度。** 同一组证书前缀可以在不同试跑价格下重新核算。运行 `python market_challenge.py vintage-queue-certificate-curve --spec` 查看接口，运行 `python vintage_queue_certificate_curve_experiment.py` 离线复现。[证书深度与跨价格评测](ORDERED_MEMORY_PROPOSAL.md#从完整轨迹学习何时值得试跑)

**一起决定何时报价、继续跑或停止。** 在可执行调度上比较两类付费证据，按证书和实际取证费用评分。运行 `python market_challenge.py vintage-queue-joint-evidence --spec` 查看入口，运行 `python vintage_queue_joint_evidence_experiment.py` 离线复现。[联合取证与高价归因](ORDERED_MEMORY_PROPOSAL.md#执行报价和停止如何联合选择)

**按成本区间暂停或延长配对试跑。** 共享任务结果，逐步比较两个调度，按同一生产费用口径决定是否启用。运行 `python market_challenge.py vintage-queue-paired-stop --spec` 查看接口，运行 `python vintage_queue_paired_stop_experiment.py` 复现回放。[配对试跑及额外生产报价](ORDERED_MEMORY_PROPOSAL.md#配对试跑需要执行到多深)

**执行短流程取得缺失的计费证据。** 试跑遵守原期限，联合推断生产规则和试跑折扣，分别验收改派损失与报价覆盖。运行 `python market_challenge.py vintage-queue-tariff-microflow --spec` 查看接口，运行 `python vintage_queue_tariff_microflow_experiment.py` 离线复现。[试跑与固定前缀对照](ORDERED_MEMORY_PROPOSAL.md#试跑能补足历史账单缺失的证据吗)

**保留多条相容公式，再决定是否回查账单。** 用最坏动作后悔选择调度并定价历史发票，比较单步、两步、熵与不回查的控制。运行 `python market_challenge.py vintage-queue-tariff-set-decision --spec` 查看入口。[集合决策与付费证据](ORDERED_MEMORY_PROPOSAL.md#多条公式还可行时先确定下一步动作)

**主动推翻仍和账单相容的旧公式。** 选择负担可控的业务调度来取得反例，校验从实际反例生成的程序，并测量账单精度不足时剩下多少可行公式。运行 `python market_challenge.py vintage-queue-tariff-falsification --spec` 查看提交格式。[主动验证与修订实验](ORDERED_MEMORY_PROPOSAL.md#主动寻找能够推翻计费公式的账单)

**从已付账单合成新的计费公式。** 比较单组费用旧库、线性组合、可执行非线性规则与四种调度选择，分开评分公式、动作和反事实报价。运行 `python market_challenge.py vintage-queue-tariff-synthesis --spec` 查看提交格式。[可辨识性、公式更新和真实档案回放](ORDERED_MEMORY_PROPOSAL.md#从账单合成可执行的计费公式)

**从正常业务的账单学到结算合同。** 在同一档案和工具回复上回放收费规则变动，比较普通执行产生的反馈、付费查询合同、付费验章和一步规划。用 `python market_challenge.py vintage-queue-contract-learning --spec` 查看提交接口。[合同学习与实付费用](ORDERED_MEMORY_PROPOSAL.md#执行一次正常任务能否验证当前合同)

**验章分布保持不变时，何时应该暂停旧的执行规则？** 用随机抽取的结算账单验证回复对应的调度收益，比较窗口重训、按回复频率重置、暂停后复证及不同抽样率。运行 `python market_challenge.py vintage-queue-receipt-revalidation --spec` 查看提交格式。[机制、噪声与档案留出](ORDERED_MEMORY_PROPOSAL.md#相同的工具回复会不会支持相反动作)

**让收据回复决定采用哪种调度。** 将默认调度的改进与付费观察的收益分别记账，比较原模型响应、基于部分账单学习的响应规则、正常日志复用及随机补读。运行 `python market_challenge.py vintage-queue-receipt-policy --spec` 查看提交接口。[回复映射、留出结果与模拟对照](ORDERED_MEMORY_PROPOSAL.md#能否学到收据所支持的调度动作)

**从有限的付费试买中学习收据价值。** 用随机试买、结算后的普通日志和反事实账单区间训练购证门控。比较零购证、模型定价、经验校准、同条件均匀抽样和部署后补查。运行 `python market_challenge.py vintage-queue-empirical-receipt --spec` 查看提交格式。[留出回放和已知收益正对照](ORDERED_MEMORY_PROPOSAL.md#能否从付费试买学出一张收据的价值)

**用部署决策的成本训练门控，并估价当期证据。** 对比绝对误差训练、错选成本训练、按熵购证与程序分歧处的收据。运行 `python market_challenge.py vintage-queue-decision-gate --spec` 查看评分入口。[门控损失与匹配取证实验](ORDERED_MEMORY_PROPOSAL.md#以错选动作的实际代价训练门控)

**依据两个程序的公开成本响应匹配历史。** 两个新档案与 EDGAR 的回放检验匹配能否跨日志合约迁移，并比较预测误差和启用后的实际成本。运行 `python market_challenge.py vintage-queue-transport --spec` 查看评分入口。[公开响应、迁移失败与实际部署](ORDERED_MEMORY_PROPOSAL.md#哪些历史程序分歧能指导下一批部署)

**从已执行的账单定位下一种调度程序的反事实成本。** 比较选择性补查、同预算随机补查及无额外取证的部署门控。运行 `python market_challenge.py vintage-queue-contrast --spec` 查看入口。[账单约束、成本区间与选择性补查](ORDERED_MEMORY_PROPOSAL.md#账单能确定多少反事实成本)

**在截止时间内调整任务顺序，提前获得普通执行的反馈。** 配对回放比较固定顺序、直接按预期成本排序、信息量排序与联合规划，并检验结论能否迁移到 EDGAR。运行 `python market_challenge.py vintage-feedback-queue --spec` 查看提交规则。[正常任务取证与跨工具迁移](ORDERED_MEMORY_PROPOSAL.md#先做哪一项任务能带来可复用的证据)

**先执行正常任务，还是先补买证据。** 规划器对普通采购的可见日志做后验预测。两套新档案与相同任务的完整、稀疏日志对照用于检验是否还需补查。运行 `python market_challenge.py vintage-endogenous-feedback --spec` 查看评测协议。[机制与匹配对照](ORDERED_MEMORY_PROPOSAL.md#先做任务还是先买反馈)

**后续任务正常取证时，额外补查还能带来多少收益？** 736 条冻结档案轨迹与 389 次配对续跑分别测量正常反馈的收益和额外采购的边际贡献。运行 `python market_challenge.py vintage-receipt-audit-value --spec` 查看规则接口，每次提交都和使用相同持久度的零补查规则配对。[预期决策收益与后续正常取证](ORDERED_MEMORY_PROPOSAL.md#后续任务自己取证时补查值多少钱)

**让已付费的证据更新下一轮取证策略。** 每期先冻结策略，再从已完成的采购历史校准。比较累计窗口、丢弃失败日志和额外补查的收益。运行 `python market_challenge.py vintage-receipt-feedback --spec` 可查看提交格式。[闭环校准和期中撤销](ORDERED_MEMORY_PROPOSAL.md#策略改变后还能从自己的日志学习吗)

**在预算内购买足以授权动作的收据。** 比较盖章、重取、证据继承和合成反馈后的模型规则，记录实付与未决定的代价。`python market_challenge.py vintage-active-action-evidence --spec` 可查看购买规则的提交格式。[在线购证与真实档案校验](ORDERED_MEMORY_PROPOSAL.md#主动购买足以决定动作的证据)

**两项工具证据能否在同一时刻授权结算。** 比较逐项核验、提交时核验、失效后定向重读和回执丢失后的结算恢复。运行 `python market_challenge.py vintage-joint-receipt-commit --spec` 可查看采购与恢复策略的提交接口。[在途撤销和联合结算](ORDERED_MEMORY_PROPOSAL.md#两项证据分别有效时能否结算)

**一次核验能否授权一批请求。** 比较按次核验、预买有限授权和已付费用抵扣，独立评测范围覆盖与截止错误。运行 `python market_challenge.py vintage-receipt-lease --spec` 可查看购买策略的提交接口。[有限授权、在线费用与新档案](ORDERED_MEMORY_PROPOSAL.md#一次核验何时足以授权一批请求)

**在连续缓存里分别更新范围与送达证据。** 在两份新档案上回放 48 次连续部署。当前代次下，选择性失效每次比全量清空多省 138.5 个模拟单位。晚到的公告要改用权威核验。运行 `python market_challenge.py vintage-receipt-epochs --spec` 可查看提交接口。[连续缓存与合同变化](ORDERED_MEMORY_PROPOSAL.md#合同变化时哪些缓存证据仍然有效)

**先算证据能解锁哪些安全复用，再决定买不买。** 冻结的两步规划已在两份新消费档案上逐次验账。来件类型匹配时平均净省 62.3 个模拟单位，变化后出现净损失。运行 `python vintage_fork_reuse_value_experiment.py` 可核验查询、收费、范围和版本。[取证收益与来件变化](ORDERED_MEMORY_PROPOSAL.md#只买能改变复用决策的证据)

**从正常付款中学习缓存键。** 可比较的范围和版本标识只在实际付款后进入学习器。在同批档案回溯中，这项反馈让公告类型换位组平均净省 4.63 个模拟单位。运行 `python vintage_fork_receipt_feedback_loop.py` 可重放权限、版本和收费的消融。[结算反馈](ORDERED_MEMORY_PROPOSAL.md#普通结算能否提供下一次复用所需的证据)

**让模型在取证时保留预算内的完成路径。** 比较固定检查、信息量、随机顺序和 DeepSeek 逐次选反例。执行器根据已付费结果更新菜单，只有在所有可能结果下还能完成的查询才可选择。两段实验可用 `python vintage_fork_active_probes.py` 和 `python vintage_fork_guard_experiment.py` 离线重放。[付费取证、预算上界与新档案回放](ORDERED_MEMORY_PROPOSAL.md#模型能否在预算内买到足够的反例)

**让模型修补收据范围，并验证它是否还会复用。** 新模块接受每种公告的缓存键和每种通知渠道的验证模式。在两个未见档案上记录错用、动作、费用和实际复用。运行 `python vintage_fork_receipt_repair.py --score program.json` 可提交策略。[模型修补与最小见证](ORDERED_MEMORY_PROPOSAL.md#模型修复后究竟还能不能复用收据)

**有版本的付费公告可以共享，也必须处理迟到的更正。** 两个未见档案上，精确共享在通知及时的条件下保留每次逐次购买的动作。迟一个客户可能使运营损失超过查证费。运行 `python vintage_fork_shared_horizon.py --score program.json` 比较始终核验、认证修改上限和一次条件结算。[冻结协议、轨迹和成本](ORDERED_MEMORY_PROPOSAL.md#同一份付费公告在什么条件下能跨客户复用)

**可执行反例开始改变模型的取证程序。** 在两个新档案上，要求按相同前缀的行为测试编写查询门，能产生实际购买后继合同公告的程序。按适用范围启用这些查询程序比每次购买省钱。运行 `python vintage_fork_notice_evolution.py --score program.json` 可评分自己的查询门。[反例、受损轨迹与费用界](ORDERED_MEMORY_PROPOSAL.md#可执行反例能让模型买对公告吗)

**让模型的修订接受真实执行验收。** DeepSeek-V4.1-Flash 的 10 份回答可以离线重放。在两个新档案及两种价格下，四份修订都沿用了原候选。模型生成、选择、验证和费用上界已接入同一组对照。[候选程序、判分与费用界](ORDERED_MEMORY_PROPOSAL.md#模型重写后究竟改变了什么)

**让取证直接服务于程序更新。** 在两个新档案上比较固定两期反馈和按真实工具合同停止查证，并按部署净成本验收。回溯诊断同时评估了从多份候选程序的分歧中选择该购买的收据。运行 `python vintage_fork_audit_experiment.py` 和 `python vintage_fork_scope_audit.py` 可复核。[协议、费用与待验证的迁移](ORDERED_MEMORY_PROPOSAL.md#花钱查证的是哪份程序可以上线)

**在首次实际分岔时学习该不该切换程序。** 开发档案学出的规则在耐用品消费和进口上把六期费用从 7,560 降至 7,205，零轨迹变贵。配对报价实验进一步测量，为下一期工具报价买证据在哪些状态值得。运行 `python market_challenge.py vintage-fork-quote --spec` 查看付费查证接口，或用 `python replay_vintage_harness.py` 离线复现。[实验与判分](ORDERED_MEMORY_PROPOSAL.md#在实际分岔点学何时改程序)

分批上线实验在两个新的金融档案系列上逐次计费。从 48 位客户中选定 12 位试运行时，按报价选择比约 94.6% 的随机组合贵。按报价回退可以减少实际试运行损失。在下一批客户上，完美的历史审计也会因为效果翻转而出错。[分批部署结果与复现](ORDERED_MEMORY_PROPOSAL.md#容易取证的试运行和证据能否迁移)

闭环实验让 harness 决定何时试运行、追加取证和局部回退。48 条新轨迹各经历 12 次更新。直接试用快照补丁会改写可见反馈，账单不全时能使原本可证的负效果变得不确定。保留原程序直到下一批适用任务出现，可以在这批数据上避免编辑与额外取证费用。[闭环协议、对照与复现](ORDERED_MEMORY_PROPOSAL.md#部署动作本身会改变下一次审计能证明什么)

`python market_challenge.py vintage-intervention --spec` 评测运行中段的 harness 编辑。按真实两期缓存影响学出的条件在两个新官方序列上实际改动 12 次，六期总费用从 13,637 降为 13,125。把当期与下期报价一起移到另一个介入位置后，常规工具的总费用持平，隔期关闭索引时节省 243。主动购买多少证据、最终采用哪个编辑以及部署节省分别记账。[方法、公开提交与对照](ORDERED_MEMORY_PROPOSAL.md#在运行中的-harness-上学习何时改动)

**学到一个改动之后，什么时候可以启用？** 单期账单晋升的补丁在六期上增加了成本。两期账单选出另一个补丁，首期应用能省 180 个单位，反复应用则增加 3,945。另下载了两个官方系列的 14 份历史快照。补丁在新轨迹中连续使用的成本从 12,434 升至 16,359，按证据适用范围部署则与原策略持平。新轨迹中没有实际启用的行动变化。运行 `python replay_vintage_harness.py` 可离线复核证据采购、两期反馈、持续部署和中途安装。[实验及最新前作](ORDERED_MEMORY_PROPOSAL.md#让-harness-编辑带着可验证的适用范围)

**用连续发布检验未来工具价格。** 在跨六次版本更新的 48 条新档案轨迹上，只看到当前价格的拟合规则比当前版收支平衡节省 22.5%。收到准确公告也可能变贵。同一首步信息的两条真实档案重放给出了精确的最坏多付费用下界。使用 `python market_challenge.py vintage-lifecycle --spec` 查看如何提交不同的跨版编排策略。[实验、价格反馈与下界](ORDERED_MEMORY_PROPOSAL.md#在连续发布中学习何时为下一版买证据)

**按共享缓存后的总成本验收。** 相同档案上，集中看近期的客户适合局部查证，逐步覆盖全历史的流需要尽早整份下载。英国服务业和居民消费的 336 个留出前缀中，筛出的 DeepSeek 触发器与固定规则同分。拟合的简单跨度阈值将总读取成本降约 8%。若旧客户只留下认证答案，按它挑选需要验证的区域也能省读取。使用 `python market_challenge.py vintage-budget --spec` 查看触发器任务。[结果、负对照与费用边界](ORDERED_MEMORY_PROPOSAL.md#把逐条查证放回共享缓存和下载预算)

**版本和业务口径同时变了。** 商业投资的一次真实变号让 16 个重叠窗口的旧答案不再适用于新版本。把旧答案保留为旧历史的约束，新的三分类告警只需 31 个读取单位，立即丢弃旧答案用 39 个，均零错。八个 DeepSeek 补丁根据版本通知的合成对照验收，选出的适配器在 7,315 次新来源精确查询中零错。用 `python market_challenge.py vintage-notice --spec` 查看评测接口。[实证、机制和前作](ORDERED_MEMORY_PROPOSAL.md#已被新版本推翻的旧答案还能怎样作证)

**从反例编译证据停止规则。** 在金融档案中，同样的两个可见起止值可能对应不同修订历史。参照短历史中调用者的实际结果，反例驱动的规则生成在 55,404 个新观测状态上恢复了完整的停止边界。最新八个英国观察季度的 972 次查询均正确且证据充分。八个初代模型补丁与十六个二次提交都保留了漏判欧洲修订的旧分支。新的增长率评测比较加入零增长类别后何时必须重查，并验证旧答案在 GDPNow 预测档案上的复用。用 `python market_challenge.py vintage-probe --spec` 查看提交入口，运行 `python replay_vintage_harness.py` 离线复现。[实验与理论](ORDERED_MEMORY_PROPOSAL.md#从反例编译证据停止规则)

**一位证据记忆的留出实验。** 金融 agent 多存一位时，可以保存上次答案，也可以保存两个事实是否相同。两个交易场所交换日期后，每组 123,468 个请求。预存公开问题的四位缓存在新窗口上重新查证 40,885 次，开发数据选出的“首单时间 + 相等位”查 854 次，两种方法都零错。可运行 `python market_challenge.py origin-codec --spec` 提交自己的写入策略。`python replay_origin_codec.py` 离线复现模型候选选取、未见窗口、真实后续成交和 GDP/CPI 的跨来源结果。[研究报告](ORDERED_MEMORY_PROPOSAL.md#在下一份证据里多存哪一位) · [结果图](native_route_results/origin_codec_figure.pdf)

最新实验让金融 agent 为未来调用者选择应保存的证据。两份完整交易所档案上的 2,548 次同编号后续成交检验旧记忆迁移。13,831 个编号的配对查询进一步揭示了自然重放漏掉的错误。开放入口 `python market_challenge.py origin-memory --spec` 接收读写程序，`origin-relations` 接收模型提出的时间关系。`python replay_origin_acquisition.py` 离线重建结果、图形与原始帧核验。[方法与实测](ORDERED_MEMORY_PROPOSAL.md#换一个调用者后旧证据还能回答什么)

模型现在可以提交两代可执行验证程序。同一策略需要处理交易所收紧、放宽和再次修改报价规则。八个未见日期上，能检测两个方向的模型程序查四次，发现了全部四次变更。给下一代模型看三次查证轨迹能修掉受控实验中的重复查询，两版在这八天的实际成本相同。一份来源审计说明了为什么不能把单个历史对照的收益算作泛化。[研究结果和来源审计](ORDERED_MEMORY_PROPOSAL.md#模型如何修订自己的查证程序) · [效果图](native_route_results/market_tick_repair_figure.pdf)

这个 benchmark 研究金融 agent 如何用可执行的反例来升级自己的验证工具。Nasdaq 上的一个真实 151 股查询要求模拟器能分别设定两档挂量。切换到 BitMEX 的实际规则变更后，验证器还必须禁止交易所已经不接受的股数。在四天 5,760 份分钟快照上，用正确单位重放，在 1,866,096 次区间判断中找全 1,439,880 次必要回查。另有 138 次港科广 DeepSeek-V4.1-Flash 提交，测量模型自行修改验证器和接口的能力。每种程序都按真实错答、漏查、额外读取和虚拟订单簿合法性评分。[研究报告与前作](ORDERED_MEMORY_PROPOSAL.md#订单簿上的反例能否教会-harness-何时回查) · [美国股票和衍生品提交入口](market_challenge.py) · [跨市场图](native_route_results/market_lot_figure.pdf)

当前 benchmark 让金融 agent 在升级自己的程序后继续维护旧记录，也能在所有候选被真实数据推翻后自行生成替代程序。CPI、工业生产和 20 家公司的 SEC 档案提供按发布日期重放的观察。十一种报警接受程序提交，六起实际触发的修复事件另有独立评分。在一次跨公司回放中，IBM 报警的一次回查足以让后来的沃尔玛记录少查一次。运行 `python receipt_challenge.py recover --spec` 可获得修复事件，`python replay_receipt_legacy.py` 可离线重建。[当前研究 proposal](ORDERED_MEMORY_PROPOSAL.md) · [提交本地 benchmark](receipt_challenge.py) · [回查与错答对照图](native_route_results/receipt_joint_migration_figure.pdf)

当前研究维护 agent 如何用有限的黑箱重放，证明过去保存的信息已经不足，以及在后续披露中修好自己的记忆。最新结果包含 13,374 项财报查询的全量复核、模拟换版的正反效应、相同模型在完整 SQL 与受限提交接口上的对照，以及隐藏失败旧代码的消融。运行 `python replay_blind_receipt.py` 可离线复现。[实验、理论与最近前作](BLIND_RECEIPT_BENCHMARK.md)

这个研究原型让模型在收到金融记录的后续观察后，决定是否修改带时间的事实记忆、版本选择逻辑和报表期间选择逻辑。编辑器只能看到当前提醒及预算内的诊断结果。评分器在新的 Python 进程中载入持久化产物，执行历史查询、新案例与健康对照。另一个入口允许模型直接生成和改写 SQL。

最新实验让 agent 在未来修订未知时设计持久记忆，并定位失败发生在写入还是读取。六个 SEC 指标、两类费城联储数据和可枚举的小表共同提供真值与反例。运行 `python replay_receipt_design.py` 可离线复现。[结果、理论和最近前作](RECEIPT_DESIGN.md)

- 研究问题、对外部评价的取舍及实验假设见 [GOAL.md](GOAL.md)。
- 前一阶段研究金融 agent 能否学会何时需要补证据。完整的论证、QuantLib 对照、两组 SEC 迁移、十二个训练种子与成本在[观测策略 benchmark](OBSERVATION_BENCHMARK.md)。
- 截至 2026 年 12 月的研究盘点、已验证的现象、失败的学习方法与独立验证见 [研究进展](RESEARCH_STATUS.md)。
- 首轮试跑的结果、失败案例及立项判断见 [REPORT.md](REPORT.md)。
- 持续研究的新基准、DeepSeek 对照与多轮部署在 [AUTORESEARCH.md](AUTORESEARCH.md)。使用 `python scope_reproduce.py` 复现该轮工作。
- 当前主要结果包括 yfinance 和 EdgarTools 的实际版本回放，以及工具升级和 SEC 重列同时发生时的取证对照。见 [真实连接器报告](NATIVE_CONNECTOR_REPORT.md)。
- 原始公共文件的 URL 和字节哈希在 [sources.json](data/sources.json)。已经生成的数据和模型答复均随项目保存。

## 本地复现

在这个目录下使用 Python 3.11 运行。完整依赖版本见 [requirements.txt](requirements.txt)。

```bash
python reproduce.py
```

该命令从冻结的工作簿和 Companyfacts 重新抽取记录，核验原件，重建规则与两种校园模型的已保存补丁，独立评分，生成图片并运行回归测试。它从本地读取之前已真实请求并保存的模型回答，复现步骤无需账号、联网或额外费用。

## 实验入口

| 命令 | 用途 |
|---|---|
| `python market_order_origin.py --verify` | 从五只 Nasdaq 股票的逐笔消息重建相同成交特征、不同挂单来源的真实实例和证据成本参照 |
| `python market_challenge.py tick-transfer --spec` | 查看跨市场取证接口，另有 tick-repair、tick-continuous 和 tick-sequence 三个可评分任务 |
| `python market_tick_transfer.py --verify` 与 `python market_tick_repair.py --verify` | 离线重建两代模型程序、已见与未见市场评分 |
| `python market_tick_continuous.py --verify` 与 `python market_tick_sequence.py --verify` | 重建跨日与二次变更实验，包括来源敏感性、效果图和证据可区分性小实验 |
| `python market_challenge.py rule-timing --spec` | 提交用普通成交观察触发正式规则查证的程序，测量查证成本与发现换版的时延 |
| `python market_challenge.py lots --spec` | 将同一金融验证程序提交给 BitMEX 单位变更前后的四天快照，同时评估固定和上一分钟确定的业务区间 |
| `python replay_market_lots.py` | 离线重建跨市场验证、观察式规则选择、换版当天的成交记录与对照图 |
| `python market_challenge.py band --spec` | 查看区间查询的验证器提交规范，另有直接回查、数值反例与单边阈值任务 |
| `python replay_market_receipts.py` | 从五个 Nasdaq 样本、开发协议与冻结的校园模型回答重建订单簿实验、接口学习和图表 |
| `python replay_receipt_legacy.py` | 重建旧记忆迁移、两种披露范围、十年窗口、五种金融报警，以及跨 SEC 和宏观来源的有限标签对照 |
| `python replay_receipt_order.py` | 重建顺序查询的状态下界、模型局部修复、80 项交叉诊断与反例教学实验 |
| `python receipt_challenge.py migrate --spec` | 查看第三方策略提交契约，另有 diagnose、repair 和 route 子任务 |
| `python replay_observation_benchmark.py` | 从已归档的模型回答和原始数据离线再生本轮全部策略、评价及训练种子对照，校验输出哈希 |
| `python quantlib_calendar_data.py --fetch` | 从官方发行渠道补齐固定 Linux x86-64 环境所用三个 wheel，供可选的原生重建使用 |
| `python replay_observation_benchmark.py --rebuild-native` | 另行在三个独立版本中重算市场日历，并重新执行开发阶段的原生干预 |
| `python timezone_observer.py` | 用三个已归档的 TZif 版本重算交付时间，比较完整接口、能力变化和模型的持久修订 |
| `python plot_observation_benchmark.py` | 从已归档的财报与十二种训练种子结果重绘论文图 |
| `python fetch_data.py` | 从官方站点补齐缺少的原始文件并写入哈希清单，已存在的快照会复用 |
| `python build_data.py` | 生成时间与公司隔离的配对基准候选记录 |
| `python q4_data.py` | 抽取有单独季度披露可核对的财政第四季度案例并记录排除原因 |
| `python run.py rules` | 保存冻结、写记忆、固定查询规则及回放参考方法的持久化产物 |
| `python run.py live --model gpt-4o-mini` | 在港科广运行真实编辑器。也支持 `gpt-4o`。逐字相同的同模型请求复用已保存的回答 |
| `python score.py` | 独立载入所有已提交的产物，用留出数据逐查询评分 |
| `python ablate.py` | 固定模型回答，仅改变补丁适用范围或事实刷新权限，再重放评分 |
| `python sql_experiment.py live` | 生成初始 SQL，按相同开发案例反馈生成盲修和查证后修订的 SQL |
| `python sql_experiment.py live-checked` | 在另一个实验中给每个候选 SQL 最多两次开发环境的 SQLite 报错反馈 |
| `python sql_experiment.py score` | 执行已保存的 SQL，对全量、历史截断、未来扰动和输入重排四种视图复评 |
| `python edgartools_replay.py --coverage` | 回放已固定的 MCP 修复和近似修复，扩展到单季与累计金额同时存在的申报样本 |
| `python edgartools_history.py` | 按历史截止时间回放真实 MCP 工具的多版本修复与回归 |
| `python edgartools_release_panel.py` | 从 22 家发行人的冻结申报执行四个真实营收接口版本 |
| `python edgartools_receipt_transfer.py` | 对照跨坏版本留存、原报表核验及同一 DeepSeek 补丁的发布结果 |
| `python edgartools_cashflow.py` | 验证已报告现金流、可接纳的持续经营金额和应返回空值的情况 |
| `python edgartools_probes.py` | 根据候选程序的预测输出选取能区分补丁的回放 |
| `python edgartools_model_repair.py` | 从归档 DeepSeek 响应重建真实工具补丁，并复评主动回放与有限规则扩展 |
| `python edgartools_cashflow_render.py` | 重放现金流的规则表示与证据格式对照 |
| `python edgartools_alias_audit.py` | 核验真实报表中相同输入投影的冲突，并对未展示申报复评模型补丁 |
| `python edgartools_surface_refinement.py` | 对照自然回放和单字段回放，重建从反证中发现的编辑字段 |
| `python edgartools_next_replay.py` | 重建补丁定向取证与额外生成、固定取证的消融 |
| `python edgartools_noisy_replay.py` | 对照独立投票、同源重试和来源核验，重建读取预算曲线与实际模型补丁 |
| `python edgartools_noisy_followup.py` | 对照复用已核验来源与重新投票，重放补丁提出的后续取证 |
| `python edgartools_temporal_replay.py` | 对照缓存确认标签与保留原始报告，重放故障变化和查询依赖变更 |
| `python tradingagents_replay.py` | 用冻结 Yahoo 日线验证 TradingAgents 的范围边界与缓存过滤 |
| `python tradingagents_evolution.py` | 重放两种日期边界语义下连续五轮的修复和留出部署 |
| `python tradingagents_cache_state.py` | 用已部署规则比较旧缓存延用、按版本分隔和按已发现字段分隔 |
| `python tradingagents_vendor_lineage.py` | 执行三个上游提交，追踪配置提供商、实际来源、回退和请求日结果 |
| `python tradingagents_statement_lineage.py` | 回放 SEC 映射、财年过滤与并发图供应商隔离的四个上游提交 |
| `python tradingagents_filing_revisions.py` | 固定工具与查询，回放真实申报到达时哪些财报数值及证据来源需要更新 |
| `python filing_verification_scheduler.py` | 在同一批申报更新上比较菜单顺序、联合证据排序和优先核验实际需更新的断言 |
| `python filing_notice_replay.py` | 对照申报索引、行数、范围摘要及有预算的遗漏恢复 |
| `python filing_basis_tape.py` | 用真实申报配对和四版工具构建申报口径回放 |
| `python filing_basis_harness.py` | 比较历史与最新口径并行发布、两类缓存依赖及模型取证控制 |
| `python scope_transfer_tape.py` | 从实际行情、申报和同一期末的全年及末季数据构建收据比较 |
| `python scope_transfer_experiment.py` | 复现同一核验器在留出工具上的主动取证、证据范围学习和 DeepSeek 对照 |
| `python gdp_vintage.py` | 重跑真实 GDP 发布版本、三种增长公式和底层证据缓存对照 |
| `python gdp_scope_experiment.py` | 复现只在行情和财报拟合来源规则的 GDP 留出实验及 DeepSeek 对照 |
| `python scope_witness_experiment.py` | 对照先挑战来源规则再直接取证，并更换菜单和部署流量信息 |
| `python scope_evidence_discovery.py` | 复现模型自主取证、阶段化证据字段修订和部分证据的发布对照 |
| `python scope_deploy_evidence.py` | 从发现轨迹编译持久化发布规则，独立重载并复评留出队列 |
| `python native_breadcrumbs.py` | 执行行情和财报的真实版本，记录后端参数与实际金额来源 |
| `python native_receipt_paths.py` | 比较证据获取、原始发布和从原生取数候选重算的效果 |
| `python native_path_transfer.py` | 重跑版本升级与真实申报更替交叉时的证明迁移 |
| `python native_observer_synthesis.py` | 编译模型提交的源码观测点及发布规则，在未见标的和版本上执行 |
| `python native_observer_induction.py` | 用原生观测归纳发布谓词，对照无模型的静态搜索 |
| `python native_observer_rebinding.py` | 重挂真实旧版缺失的观测点，复评完整性检查 |
| `python sec_range_evidence.py` | 复现 SEC 来源范围证明、版本回放、缓存及读取调度 |
| `python sec_range_evidence.py --verify-receipt native_route_results/sec_range_receipt_example.json` | 用独立的冻结 SEC 数据校验范围证明样本 |
| `python sec_range_agent.py` | 离线重算配对的 DeepSeek 决策与确定性取证对照 |
| `python sec_range_revalidation.py` | 复现以旧范围事实校验新申报及传输成本消融 |
| `python sec_range_online_bound.py` | 复验同一查询前缀下的在线读取成本界限 |
| `python sec_range_multi.py` | 重放跨期共享证明、独立打包与全量快照对照 |
| `python sec_range_evidence.py --verify-receipt native_route_results/sec_multi_receipt_example.json` | 用独立的冻结 SEC 数据校验多报告期收据 |
| `python sec_range_codec.py` | 离线复算 DeepSeek 在受控传输变更下的校准及程序对照 |
| `python sec_range_codec_probe.py` | 离线对照复读整份快照与重读一份可识别变化的范围证明 |
| `python sec_claim_dependencies.py` | 核验真实申报更替中独立金额与派生结论的变化 |
| `python sec_claim_dependencies.py --verify-receipt native_route_results/sec_claim_receipt_example.json` | 用两期认证范围重验百事同比收据 |
| `python sec_dependency_discovery.py` | 离线比较真实重放、单输入反事实、DeepSeek 和精确探针 |
| `python sec_dependency_deploy.py` | 独立重验诊断反馈、重载规则并重新验证留出申报 |
| `python sec_expression_repair.py` | 离线重放目录外公式修复、变化标记和精确数值对照 |
| `python sec_expression_deployment.py` | 用真实财报验证计算证书、范围边界和延迟审计 |
| `python sec_expression_extension.py` | 比较真实跨零档案和设计反例如何触发新增计算操作 |
| `python sec_native_growth.py` | 在真实财报上执行四版工具并验证负分母增长规则 |
| `python sec_growth_delivery.py` | 重放五个原生代码节点的季度增长率、取数期间和缺期 |
| `python sec_growth_maintenance.py` | 离线重算模型诊断及独立证据编译 |
| `python sec_growth_certificate.py` | 核对年度公式回放和季度操作数的独立范围证明 |
| `python sec_growth_scope_cache.py` | 重放工具升级和回滚，复用经过验证的源码组件 |
| `python sec_growth_operand_cache.py` | 核对缺失比较期的补读和范围证明缓存 |
| `python sec_growth_invariance.py` | 回放五版原生工具，检验年化增长率对中间财年缺失的反应 |
| `python sec_growth_invariant_agent.py` | 离线复现 DeepSeek 自选回放、完整公式生成和仅推断计息期的对照 |
| `python sec_cagr_receipt.py` | 复验两端财报证据、范围授权和复利取整对照 |
| `python sec_cagr_receipt.py --verify native_route_results/sec_cagr_receipt_example.json` | 从冻结的 SEC 档案独立核验年度增长率样本 |
| `python sec_cagr_semantic_cache.py` | 对照按工具版本和按计算代码复用校准证据 |
| `python sec_cagr_generalization.py` | 在未展示过的四个年度输入上检验模型推断和插值对照 |
| `python quantstats_replay.py` | 从固定的 PyPI 包重放波动率和最大回撤，用美联储外汇数据检验修复 |
| `python quantstats_harness_agent.py` | 离线重放 DeepSeek 自选请求与历史探针、配对证据和留出发布结果 |
| `python quantstats_session_replay.py` | 对照不同缓存键的请求交错时的共享缓存、失败后重读和按状态范围隔离 |
| `python talib_state_replay.py` | 用打包的 Linux x86-64 CPython 3.11 wheel 验证 TA-Lib 的 Python 设置回读、C 状态、跨版绑定与缓存范围 |
| `python talib_state_agent.py` | 重放 DeepSeek 的状态探针和修改，并从真实留出执行结果评价修复 |
| `python talib_binding_revalidation.py` | 比较单探针与成对验收对真实换版及受控未知写入的判别能力 |
| `python talib_probe_fixture.py` | 在真实发行版上重放自然配置与受控串写，保存公开指标和独立 C 状态证据 |
| `python talib_probe_budget.py` | 对照审计、固定顺序、信息增益、最优规划和 DeepSeek。用 `--deterministic-only` 仅运行程序对照 |
| `python quantstats_probe_transfer.py` | 在真实缓存会话上复用探针规划器，并用受控校准决定新版是否继续预筛 |
| `python probe_benchmark.py --suite talib --list` | 输出公开试次 ID 和协议。用 `--case ID --budget 7` 打开一个 JSON Lines 评测会话，另可选 `--suite quantstats` |
| `python fragment_audit_bench.py` | 离线回放跨版本的分段审计与发布竞态。用 `--list` 查试次，再用 `--case ID --budget 2` 进入 JSON Lines 会话。用 `--no-model` 仅运行程序对照 |
| `python conditional_invalidation.py` | 用成组的原生组合回放学习条件重算规则，对照同等预算下的 DeepSeek、升级流和原生范围读回。用 `--list` 列出试次，`--case ID --budget 4` 与评测器交互 |
| `python paired_observer_search.py` | 从相反结果的原生回放选择观测点，比较主动对照、跨版绑定和 DeepSeek。用 `--list` 找到试次，再用 `--case ID --budget 4` 接入 JSON Lines |
| `python source_stage_discovery.py` | 验证从 QuantStats 和 TradingAgents 源码提出的观测，以及同形缓存下的数值与调用者消融。用 `--list` 列出 `--case` 可用的连接器 |
| `python quantstats_semantic_synthesis.py` | 用原生逐行反例区分算术、调用实例和版本缺失策略。用 `--list` 列指标，或用 `--case sharpe --budget 2` 通过 JSON Lines 提交契约 |
| `python financial_bridge_contract.py` | 对齐费城联储 GDP 与 SEC 累计披露的来源契约，用直接季度事实对账并评估证据缓存。用 `--list` 或 `--case quarter_margin --budget 2` 进入评测 |
| `python standalone_witness_discovery.py` | 由累计披露构造 SEC 季度请求，查找独立证据并比较单条事实、完备范围与跨任务证据缓存。用 `--list` 列试次，再用 `--case ID --budget 2` 进入 JSON Lines 会话 |
| `python sec_exhibit_evolution.py` | 在独立 8-K 附件中选择季度现金流证据，对比固定回退、主动选择反例和 DeepSeek 的规则更新。用 `--case ID` 接收单个 JSON 规则 |
| `python historical_relation_audit.py` | 在真实 SEC 调节表上重放历史列取证、列间错位及来源行重绑。用 `--list` 找试次，`--case ID --budget 6` 打开交互，可用 `--bind` 请求源行位置 |
| `python sec_document_evidence.py` | 从完整发行人 HTML 自动查找调节关系和单元格出处，保存证据并在备案附件与新闻稿之间重新绑定 |
| `python fcf_definition_evolution.py` | 从原始披露核验自由现金流定义变化，按 accession 重放历史公式、比较重列，并复现模型有无披露原句的配对实验 |
| `python fcf_patch_transfer.py` | 在未用于规则开发的发行人上检索定义证据，将模型的行角色补丁序列化，再重放原报和未提供给模型的后续财报 |
| `python fcf_base_evolution.py` | 用披露原件验证同金额不同口径、经营现金流基准变更、合报主体错绑及有限取证预算下的选择 |
| `python fcf_observer_discovery.py` | 从完整披露发现自由现金流公式、期间和来源约束，比较取证字段并重放后续财报 |
| `python fcf_observer_adaptation.py` | 用两家发行人的解析诊断学习可审计的观察规则，在隔离的发行人文件上验证迁移 |
| `python filing_vintage_lineage.py --with-model` | 按 SEC 受理时间重放原申报、更正与非依赖通知，并比较金额与原件版本 |
| `python notice_scope_evolution.py --fit --with-model` | 从缓存中的模型回答重建并冻结两种读取策略，以开发发行人判断是否采用补丁 |
| `python notice_scope_evolution.py --with-model` | 在独立发行人的真实修订公告上离线比较冻结规则、固定读取、全文片段与文本差异 |
| `python notice_scope_memory.py --compile` | 重建 18 次已归档的模型状态更新，在历史缓存不同的配对任务上计算信息上限与实际结果 |
| `python notice_scope_validation.py --freeze-policy` 和 `python notice_scope_validation.py` | 从第一批结果冻结追加阅读策略，再用独立发行人的归档响应复评 |
| `python notice_history_readback.py` | 让同一模型逐题或整批重读三个版本，并与不知道未来问题的状态更新、读旧状态后再看新原件两种做法比较 |
| `python notice_compiler_repair.py --fit`、`--fit-guard`、`--fit-search` 和 `python notice_compiler_repair.py` | 从一次失败重建提示与可执行规则，用训练回放确定哪些规则能修复故障，再在另一批发行人上检验，并对照人工规则与整批重读 |
| `python history_visibility.py` | 重跑六个原生工具版本，按实际请求参数和数据的哈希配对历史，并与 SEC 的同输入实验比较 |
| `python history_state_anchors.py` | 给旧缓存的二值变化判断补一条事先读取的状态，复评动作正确但两端状态颠倒的案例 |
| `python filing_stale_model.py` | 离线复现 DeepSeek 对同源重试、独立取证和同申报不同范围证据的选择 |
| `python evolving_receipt_guard.py` | 离线重放四版发布规则、主动反查变更说明及 DeepSeek 字段呈现对照 |
| `python yfinance_semantics.py` | 离线执行三个发布版本，比较同名 `Close` 的价格口径和变更提示 |
| `python yfinance_receipt_evolution.py` | 重放证据选择、DeepSeek 补丁及滚动升级时的缓存迁移 |

所有付费模型调用使用港科广官方 HTTPS 端点。运行时通过隐藏输入或 `AIGC_API_KEY` 读取密钥。累计本地上限为 105 元。使用量按每次请求先预留、再以返回 token 数和公开价格估算，未知状态保留预留额。[校园 API 使用说明](https://docs.hpc.hkust-gz.edu.cn/docs/aigc/api-usage/) · [官方定价](https://docs.hpc.hkust-gz.edu.cn/docs/aigc/api-model-list/)

### 预算探针接口

TA-Lib 和 QuantStats 会话共用同一协议，包含 360 条设置写入轨迹和 288 条缓存会话轨迹。用 `--list` 获取试次 ID，再用 `--case` 打开指定会话。首条消息返回合同、预算、可用探针和动作。每行提交一个 `{"probe":"探针 ID"}` 或 `{"commit":"current"}`。只有已执行的探针会返回观测。终局分别报告提交的决定、证据门控后应用的决定、正确性、探针支出和无效操作数量。正式盲测时，打分器读取回放文件，代理通过 JSON Lines 收发动作和观测。

## 目录和边界

| 路径 | 内容 |
|---|---|
| `data/raw/` | 官方原始工作簿、ALFRED CSV 和无损压缩的 SEC Companyfacts JSON |
| `data/records.jsonl` | 正式配对实验的 2,619 条候选记录，每条带版本、日期、单位、单元格或 accession |
| `data/q4_cases.jsonl.gz` | SQL 实验的 178 条案例与可独立追查的参考披露 |
| `harness.py`, `benchmark.py` | 持久状态、运行时查询、证据读取预算与场景构造 |
| `results/artifacts_*.jsonl` | 每个方法逐场景的实际选择、读取、非法提交和最终产物 |
| `results/model_responses.jsonl` | 原始编辑提示、选择、模型答复与请求用量。可以从 artifact 的 responses 字段定位 |
| `results/scored_queries.jsonl.gz`, `results/sql_queries.jsonl.gz` | 每个查询的输入条件、输出和参考答案，包括对照、失败和压力测试 |
| `results/scores.csv`, `results/ablations.json`, `results/sql_scores.json` | 可直接使用的汇总结果 |
| `results/audit.json`, `results/api_usage.jsonl` | 来源核验、数据隔离与用量记录 |

正式配对实验的执行器是确定性程序，语言模型负责提出持久更新。任务在每个事件前恢复到该事件的初始 harness。SQL 分支单独测量模型生成的可执行代码。所有隐藏评测记录只进入本地评分器。这个原型适合复现实验和开发方法，公开在同一目录里的答案需要在组织外部盲测时独立托管。

### 异步执行时验证动作并恢复结果

`python market_challenge.py financial-async-commit --spec` 查看异步调度程序的公开提交格式。`python financial_async_commit_experiment.py` 重跑 SEC 申报和模拟报价的 488 条 SQLite WAL 轨迹。`python financial_async_commit_split.py` 重跑队列与独立账本间的故障恢复对照。`python financial_async_commit_bounds.py` 计算匹配历史的最坏损失下界。`python financial_async_commit_model.py` 离线复评冻结的 DeepSeek 调度程序。[异步执行报告](ORDERED_MEMORY_PROPOSAL.md#异步执行时验证动作并恢复结果)

### 多来源报价的执行证明

`python market_challenge.py financial-threshold-guard --spec` 查看阈值与强制来源的授权程序格式。`python financial_threshold_guard_experiment.py` 重跑四种提交能力，`python financial_threshold_guard_boundary.py` 重跑入队后更换能力凭证的实验，`python financial_threshold_guard_model.py` 复算 DeepSeek 原程序与编译后程序，`python financial_threshold_guard_model_native.py` 将编译后的程序接入 SQLite worker 复核落账结果。[多来源实验报告](ORDERED_MEMORY_PROPOSAL.md#多来源报价的执行证明与模型程序解释)

### 替代报价与独立工具进程

`python market_challenge.py financial-choice-rpc --spec` 查看报价和跨进程恢复的调度程序格式。`python financial_choice_rpc_experiment.py` 重跑独立供应商的 JSON-RPC 轨迹。`python financial_choice_rpc_recovery.py` 复现数据库提交前后的进程退出。`python financial_choice_proof_audit.py` 核验联合证明和密集报价的容量。`python financial_choice_rpc_model.py` 复评分冻结的 Flash 调度程序。[独立工具与替代报价报告](ORDERED_MEMORY_PROPOSAL.md#独立工具进程中的替代报价与授权迁移)

### 密集报价的按需证明

`python market_challenge.py financial-choice-demand --spec` 查看计算预算及停止策略的程序格式。`python financial_choice_demand_experiment.py` 重放 32 和 64 来源的独立工具场景，加 `--stopping` 重跑证书式停止与可见性上限，`python financial_choice_demand_model.py` 复算 Flash 策略和经核验的停止规则。[密集报价实验报告](ORDERED_MEMORY_PROPOSAL.md#密集替代报价的按需证明与停止条件)

### 提交期付费证据

`python market_challenge.py financial-choice-market --spec` 查看预算和目录换约的控制器格式。`python financial_choice_market_experiment.py` 重跑单项、批量及聚合比较，`--matched` 用同价同范围对照原始行披露。`python financial_choice_market_boundary.py` 核验账单与动作一起恢复。`python financial_choice_market_model.py` 复评 Flash 控制方案。[付费证据的实验报告](ORDERED_MEMORY_PROPOSAL.md#有预算的提交期证据采购)

### 预签替代动作与聚合摘要

`python market_challenge.py financial-choice-delegate --spec` 查看选择范围和回执解释的提交格式。`python financial_choice_delegate_experiment.py` 重跑同额比较，可加 `--scope` 或 `--resume` 检查范围缩减及证据调度。`python financial_choice_delegate_boundary.py` 复验实际进程退出和替代落账。`python financial_choice_delegate_model.py` 复评模型提案。[预签替代动作研究报告](ORDERED_MEMORY_PROPOSAL.md#预签替代动作与可组合聚合凭证)

### 保留采购基线的补读

`python market_challenge.py financial-choice-schedule --spec` 查看调度提案和可验证编译接口。`python financial_choice_schedule_experiment.py` 核对实际落账及付费前缀。`python financial_choice_schedule_model.py` 复评冻结的 Flash 原方案和编译方案。[补充核验调度报告](ORDERED_MEMORY_PROPOSAL.md#保留采购前缀的补充核验调度)

### 共享核验预算

`python market_challenge.py financial-choice-budget --spec` 查看控制器提交格式。`python financial_choice_budget_experiment.py` 重放两个预算档位的配对留出集，`--full-read-cap` 重放完整读费额度下的全量留出集，`--residual` 重放上轮未决的五笔交易，`--defer` 对比直接购买与保留完整套餐作后备。`python financial_choice_budget_model.py` 离线复评冻结的 DeepSeek 策略。[共享核验预算报告](ORDERED_MEMORY_PROPOSAL.md#共享核验预算下的基线保留)

### 分支核验与冗余采购

`python market_challenge.py financial-choice-branch --spec` 查看按覆盖范围提交控制器的格式，`--score` 依据逐笔账本评分。`python financial_choice_budget_experiment.py --branch` 重跑分支与去掉范围门槛的消融，`--release` 重跑冗余采购的证书对照，`--hybrid` 重跑两种机制的组合。`python financial_choice_budget_model.py --branch` 离线复评两份模型提交。[分支核验报告](ORDERED_MEMORY_PROPOSAL.md#按观测分支核验与释放冗余采购预留)

### 跨重试的签名费用承诺

`python market_challenge.py financial-choice-retry --spec` 查看按重试场景提交控制器的格式，`--score` 分别显示模型原方案和预算校验后的成绩。`python financial_choice_retry_experiment.py` 逐笔重跑替换目录和报价过期对照。`python financial_choice_retry_model.py` 离线复评冻结的 DeepSeek 提案。[跨重试研究报告](ORDERED_MEMORY_PROPOSAL.md#跨重试的签名费用承诺)

### 参考采购余额

`python market_challenge.py financial-choice-reference --spec` 查看控制器与参考序列的联合提交格式。`python financial_choice_reference_experiment.py` 重跑参考采购对照，加 `--branch` 检验省下的费用如何影响分支补读。`python financial_choice_reference_model.py` 离线复评冻结的模型输出。[参考采购研究报告](ORDERED_MEMORY_PROPOSAL.md#跨重试保留参考采购余额)

### 部分重叠与采购序列证书

`python financial_choice_overlap_experiment.py` 重跑部分重叠目录对照，加 `--lazy` 按参考采购路径展开未知字段。`python market_challenge.py financial-choice-overlap --spec` 查看模型提交格式。`python financial_choice_overlap_model.py` 离线复评两次冻结的 DeepSeek 判别。[部分重叠研究报告](ORDERED_MEMORY_PROPOSAL.md#部分重叠的参考采购证书)

### 私有证据与许可补读

`python financial_choice_overlap_experiment.py --augmented` 回放增强核验的参考后缀。`python financial_choice_augmentation_experiment.py` 重跑证据互补和余额配对实验。`python market_challenge.py financial-choice-augmentation --spec` 查看控制器和互补性提交格式，`python financial_choice_augmentation_model.py` 离线复评冻结模型输出。[互补证据研究报告](ORDERED_MEMORY_PROPOSAL.md#对许可补读的互补作用做保留证明)

`python financial_choice_budget_reference_experiment.py` 核对跨重试参考核验额度的 110 条基准轨迹。加 `--with-virtual` 复现一共 118 条轨迹，含跨目录结转虚拟许可读取费的对照。两种命令都离线核对购买顺序、真实和参考扣费及签名结算。[参考额度和隔离探索报告](ORDERED_MEMORY_PROPOSAL.md#保留参考核验额度并复用已证实的费用节余)

`python financial_choice_budget_reference_model.py` 离线复评原始提示，`--high-cap` 检查输出上限对照，`--guided` 复评明确公式和提交结构的对照。

`python financial_choice_budget_frontier.py` 重建逐额度的精确自适应策略和现有补读控制。加 `--with-retention` 复评强制保住上一档成功时，同一棵决策树可达到的覆盖及最低费用。

`python financial_choice_budget_frontier.py --with-staged` 核对单轮核验终点的余额释放消融，并与逐例保留的精确最优树比较。

`python financial_choice_budget_terminal_experiment.py` 从冻结的 118 条工具轨迹复评终点剩余余额、许可范围及可核验效果上界。

`python financial_choice_access_experiment.py --trim-witnesses` 重建许可与费率的最小证书反事实。 `python financial_choice_access_native.py` 复跑 72 组工具配对。 `python financial_choice_access_model.py` 用冻结的 Flash 许可建议重跑实际工具。 `python financial_choice_budget_possible.py --conditioned` 复评条件化决策图消融，`python financial_choice_budget_terminal_native.py` 核验最后一次签名尝试的真实扣费和效果。[许可与终点核验研究报告](ORDERED_MEMORY_PROPOSAL.md#许可范围读价与终点核验规划)

`python financial_choice_access_native.py --with-terminal` 将末轮核验与四种许可及价格变化交叉，复评两种工具接口逐笔结算和丢失的旧成功。

`python financial_choice_scope_migration_bound.py` 计算固定旧路线后只追加许可补读时的事后覆盖上界。

`python financial_choice_menu_migration_native.py` 复评签名菜单兼容性、实际扣费和备用分支留资。 `python financial_choice_menu_recompile_native.py` 核验条件化重编译的费用。 `python financial_choice_menu_witness.py` 与 `python financial_choice_menu_early_model.py` 枚举小报价的兼容世界，核对提前读、模型提示和精确保留上界。[菜单迁移研究报告](ORDERED_MEMORY_PROPOSAL.md#签名菜单迁移与分支备用预算)

`python financial_choice_menu_exact_native.py` 复核两种工具接口中小报价的精确保留策略。 `python financial_choice_menu_prefix_gap.py` 重建仍未恢复的目录选择分叉。

`python financial_choice_menu_retention_frontier.py --with-optimal` 核对多个已部署版本同时逐例保留时的最低预算。

`python financial_choice_aggregate_migration_native.py` 检查聚合预付、同一快照字段复用和三种余额。 `python financial_choice_aggregate_model.py` 复跑已冻结的 Flash 商品提议。两者都核验实际付费和旧签名效果。[聚合预付研究报告](ORDERED_MEMORY_PROPOSAL.md#提前采购聚合证据并保留旧路线)

`python financial_choice_aggregate_stress_native.py` 复跑削薄目录、价格翻倍与动态排序；`python financial_choice_aggregate_frontier_native.py` 核验有限世界的三预算精确上界；`python financial_choice_aggregate_tail_bound.py` 检查物理付款余额允许的追加聚合证据。

`python financial_choice_aggregate_tail_native.py` 复核最后一次尝试追加聚合订单的采购授权、三类余额、实际扣费和效果。

`python financial_choice_aggregate_exact_native.py` 用两种签名工具复核多步采购、保住两个基线的逐例成功和实际账单。`python financial_choice_bundle_prefix_exact_native.py` 核验付费前缀上的条件化决策树，加 `--width 32` 或 `--width 64` 重跑受控宽度对照。`python financial_choice_bundle_exact_stress_native.py` 重跑 SEC 衍生的三组目录干预。

`python financial_choice_exact_bundle_model.py --normalise` 用冻结的 Flash 推荐复评首步约束与工具费用，无需调用 API。`python financial_choice_bundle_symbolic_experiment.py --node-cap 250000` 在既有签名付费前缀上比较符号证书与采购顺序。默认节点上限为五万。[多步采购研究记录](ORDERED_MEMORY_PROPOSAL.md#多步证据采购与逐例保留)

`python financial_choice_bundle_symbolic_native.py` 用两种接口重跑符号末轮策略并审计新订单。加 `--minimum` 重跑最低价阈值编译版本。离线编译容量消融可用 `python financial_choice_bundle_symbolic_experiment.py --node-cap 250000 --minimum`。已冻结的排序对照用 `python financial_choice_bundle_symbolic_model.py` 复评，加 `--complete-prefix` 核查补齐遗漏变量的影响。[签名符号采购研究记录](ORDERED_MEMORY_PROPOSAL.md#签名环境中的符号采购和最低价编译)

`python financial_choice_route_transfer.py` 比较冻结的 Flash、确定性拟合和手工规则在四个未见合同家族中的迁移。 `python financial_choice_route_transfer_resource.py` 复核隔离编译工作量和撤去逐例保留的消融。 `python financial_choice_route_transfer_native.py` 对相同家族重跑两种签名工具，加 `--terminal-evidence` 复核聚合证据只能在末轮付费的对照。[跨合同策略迁移](ORDERED_MEMORY_PROPOSAL.md#跨合同家族的采购策略迁移)

`python financial_choice_route_transfer_adaptive.py --verify-worlds` 复核根据一个已付二值证据选择第二笔的有限策略上界，并用逐世界报价枚举核对费用与逐例保留。

`python financial_choice_branch_transfer.py` 重算冻结的分支提议、逐例保留和离线覆盖，`python financial_choice_branch_verify.py` 用独立的逐世界报价枚举核验。 `python financial_choice_branch_native.py` 在两种签名工具中复跑实际分支订单，主面板与预先冻结的诊断世界分别汇总。 `python financial_choice_branch_history.py` 核对四个候选版本成功并集的保留。[已付证据驱动的分支采购](ORDERED_MEMORY_PROPOSAL.md#已付证据驱动的分支采购)

`python financial_choice_catalog_shocks.py` 重算撤包、涨价及范围变化的最小修复额度。 `python financial_choice_catalog_shocks_native.py` 重跑两种签名工具，加 `--diagnose` 核对停单修复报价。 `python financial_choice_catalog_shocks_verify.py` 独立枚举离线报价世界，加 `--native` 核对签名的诊断与额度。 `python financial_choice_catalog_model.py` 复评冻结的 Flash 修复建议。[目录迁移](ORDERED_MEMORY_PROPOSAL.md#供应商目录变化下的历史策略迁移)

`python financial_choice_catalog_reservations.py --curve` 重算单包冲击下，事前旧条款预留和事后机动额度的边界。 `python financial_choice_catalog_joint_shocks.py` 复核单包预留方案在两包同时撤销时的缺口。

`python financial_choice_reservations_native.py` 重跑有价、有限期的签名预留及其兑现，`python financial_choice_reservation_verify.py` 用独立报价枚举逐笔校验。 `python financial_choice_catalog_feedback.py` 复跑相同候选预算下有无符号反例的 Flash 对照，加 `--hard` 重跑结构方法存在缺口的诊断样本。 `python financial_choice_reservation_shared_budget.py` 枚举保费和证据共享现金时的可行边界。[签名预留研究](ORDERED_MEMORY_PROPOSAL.md#有价预留的签名执行)

`python financial_choice_reservation_shared_native.py` 在两种签名接口下重跑保费与证据共用现金的对照。 `python financial_choice_shared_portfolio_model.py` 用已缓存的 Flash 回复重跑异价保费和混合冲击诊断。 `python financial_choice_priced_portfolio_native.py` 核验对应的签名结算。 `python financial_choice_portfolio_proof_cache.py` 对比原商品目录和按证据范围归并后的逐场景可行性与证明调用次数。[共享现金与范围归并](ORDERED_MEMORY_PROPOSAL.md#签名共享现金与预留组合)

`python financial_choice_catalog_proof_transfer.py` 重放目录与预算连续变化期间的正反见证复用，逐版本比对原商品目录上的精确重证。加 `--timing 5` 可测五轮查询阶段的 CPU 时间中位数。[连续目录回放](ORDERED_MEMORY_PROPOSAL.md#工具目录连续变化时的历史证明)

`python financial_choice_certificate_core.py` 检查充分字段证书在未来目录上的迁移上界。 `python financial_choice_certificate_core_model.py` 用冻结的 Flash 回复重放相同候选预算下的反例消融。加 `--baseline` 可只核对确定性方案。[证书压缩](ORDERED_MEMORY_PROPOSAL.md#只保留能决定结算的字段)

`python financial_choice_certificate_core_native.py` 在两种签名工具下重放压缩证书产生的合法候选，逐笔审计退出分支搜索、过期商品回退和证据不足回退。[签名候选验证](ORDERED_MEMORY_PROPOSAL.md#签名执行器验证迁移候选)

`python financial_choice_certificate_bound.py` 复核签名诊断目录中证书费用下界和最大覆盖上界，与原分支穷举对照。加 `--timing 5` 比较包含精确回退的查询 CPU 中位数。[目标值认证消融](native_route_results/financial_choice_certificate_bound.json)

`python financial_choice_wide_catalogue.py` 复跑独立的目录宽度和已付前缀面板，用逐世界枚举核对完整目标。加 `--timing 5` 复跑计时，或加 `--antichain` 检查商品互不支配时的筛查表现。 `python financial_choice_wide_catalogue_native.py` 和 `python financial_choice_counterfactual_prefix_native.py` 分别复核两种签名接口的精确筛查及历史前缀缺失修复。[宽目录和历史前缀](ORDERED_MEMORY_PROPOSAL.md#宽目录与逐步扩展的已付前缀)

`python financial_choice_prefix_recovery_native.py` 在同一签名钱包复跑逐项补购、强制证据包和按历史承诺重证。`python financial_choice_schema_migration_native.py` 重跑字段含义变化、全世界回退和显式签名映射。`python financial_choice_semantic_bridge_model.py` 用冻结回复复核 Flash 与确定性规则的同预算提议。 `python financial_choice_bridge_canary.py` 重放有限观测下的语义判定和隐藏例外测试。[前缀恢复和语义变化](ORDERED_MEMORY_PROPOSAL.md#在同一钱包内比较强制补购和替代证据)

`python financial_choice_semantic_uncertainty.py` 重算一项语义确认占用钱包时的可行性边界，比较直接证明两个授权候选的并集、全兼容世界回退和先查询再执行。[语义不确定的采购对照](native_route_results/financial_choice_semantic_uncertainty.json)

`python financial_choice_paid_semantics_native.py` 经两种签名接口复核语义确认与采购的同一钱包与不同查询策略。`python financial_choice_semantic_wallet_transfer.py` 复算未见合同与目录，核对候选筛查是否保住目标值。[付费语义确认](ORDERED_MEMORY_PROPOSAL.md#签名语义查询与证据采购共用钱包)

`python financial_choice_semantic_wallet_transfer.py --fee-ablation` 复核零费用询问与完全信息消融。`python financial_choice_semantic_wallet_model.py` 用冻结的模型回复比较 Flash 和确定性方法在同一提议预算下的查询选择。[语义查询的费用和模型对照](ORDERED_MEMORY_PROPOSAL.md#语义查询的成本消融与模型提议)

`python financial_choice_semantic_tree_native.py` 复核多次付费、重叠回答、共同覆盖线和两种签名工具。`python financial_choice_semantic_tree_transfer.py` 比较四类新合同上的直接结算、多步查询、免费查询及已知真实语义。`python financial_choice_semantic_tree_model.py` 用冻结的 40 次 Flash 回复重放查询树提议和确定性对照。[多步语义查询](ORDERED_MEMORY_PROPOSAL.md#多步语义查询与共同覆盖线)

`python financial_choice_semantic_tree_transfer.py --native` 用两种签名工具复核未见目录中的执行、查询和实际账单。

`python financial_choice_semantic_tree_transfer.py --screen` 比较付最低查询费后立即获知正确映射的上界与原全树搜索，复核每个目标及末端规划次数。

`python financial_choice_semantic_proof_routing.py` 比较完整搜索、固定先查界和在历史合同上拟合的规则。加 `--double-holdout` 同时留出报价家族与干预种类，`--stress` 重放查询前后跨越现金边界的配对版本，`--native` 核查逐笔签名效果与账单，`--time 5` 比较包含符号编译的五轮 CPU 时间。运行 `python financial_choice_semantic_proof_routing_model.py` 用冻结的 Flash 回复复评，无需调用 API。[可验证的证明调度](ORDERED_MEMORY_PROPOSAL.md#从历史证明开销学习何时先查界)

`python financial_choice_semantic_proof_routing.py --reuse` 复跑 384 次有向目录变更、旧最优值复用及语义变化后必须重新证明的反例。

`python financial_choice_semantic_proof_archive_native.py` 用两种接口核查签名旧上界的发行、跨部署结算与账单。定向故障和范围变更用例可用 `python -m pytest -q tests/test_financial_choice_semantic_proof_archive.py` 复跑。

该命令加 `--filings` 使用附有来源记录的 36 份披露衍生报价重放两种签名接口。

`python financial_choice_semantic_proof_transport_native.py` 复核字段和工具重命名、统一改价与真正语义变化时的签名上界复用。加 `--time 5` 可测同一配对路径中两种策略的签名执行时间。`python financial_choice_semantic_proof_transport_model.py` 复跑冻结模型映射，`--indexed` 对比字段索引输出。[行为等价凭证](ORDERED_MEMORY_PROPOSAL.md#通过行为等价迁移签名上界)

行为迁移命令加 `--stronger-obligations` 验证历史义务严格扩大的离线上界。模型命令加 `--retry-length` 复评已冻结的索引回复长度重试。

`python financial_choice_semantic_proof_dominance_native.py` 复跑历史义务与授权单向包含的签名对照。加 `--noisy-replies` 核查查询回答集合的收紧方向，加 `--time 5` 测五轮签名执行耗时，加 `--version-history` 比较回滚轨迹中不同的离线归档长度。[单向语义收紧](ORDERED_MEMORY_PROPOSAL.md#单向语义收紧下复用签名上界)

`python financial_choice_semantic_proof_history_native.py` 重跑有界归档、近期凭证与转交原凭证的连续版本对照。加 `--mixed` 使用互不可比的发布顺序，`--time 3` 独立测客户端选择和签名执行耗时。模型排序的冻结对照用 `python financial_choice_semantic_proof_history_model.py` 重跑。[有界归档与回滚](ORDERED_MEMORY_PROPOSAL.md#有界历史归档与回滚中的证书沿用)

归档模型命令加 `--one-proof` 复核按公开义务和工具范围排序后只发送一份凭证的结构对照。

`python financial_choice_semantic_proof_reference_native.py` 比较发送完整凭证与发送内容地址短引用。加 `--wide` 重放较宽的披露衍生报价，`--eviction` 检查归档容量不足时的重证，`--capacity-sweep` 比较不同归档容量，`--time 3` 测三轮策略选择及已签名执行 RPC。[凭证短引用与归档失效](ORDERED_MEMORY_PROPOSAL.md#签名凭证短引用与归档失效)

`python financial_choice_semantic_proof_retention_native.py` 重放签名凭证之间的可复用关系，计算固定签发序列的事后最优保留策略。加 `--online` 复跑三种在线保留策略，加 `--preview` 用冻结回放比较已公布的发布信息能否改善保留决定。[有界记忆与发布预告](ORDERED_MEMORY_PROPOSAL.md#凭证价值与已公布的版本变更)

`python financial_choice_semantic_announcement_native.py` 比较带到达时刻的缺失、晚到、错报和漂移公告。加 `--utility` 对比按公告内容准确率与按推荐凭证范围一致性更新信任，加 `--pressure` 比较不同容量下的凭证驱逐。可用 `--cohort` 或 `--profile` 单跑一个场景。[带时间戳的版本公告](ORDERED_MEMORY_PROPOSAL.md#用公告反馈选择保留的凭证)

`python financial_choice_announcement_value_native.py --matrix` 核对六条留出轨迹的签名历史配对。省略参数可扫公告核对价格，加 `--continuation` 核查后续重新签发的影响，加 `--online` 对同一决策配对不同报价并核对观察钱包和业务账本。[付费核对的价值](ORDERED_MEMORY_PROPOSAL.md#公告核对的决策价值)

`python financial_choice_release_option_native.py` 在两种签名接口上对照撤包、重新发布及共享现金挤占。加 `--full` 保留完整供应商菜单，加 `--offline` 用逐世界裁判扫描全部留出布局，加 `--price-stress` 比较核对费低于保费时的两项预留。[有限钱包中的核对与预留](ORDERED_MEMORY_PROPOSAL.md#共享现金下的发布核对)

`python financial_choice_release_signal_native.py` 复跑 60 个留出布局的分步披露与验证反馈对照。加 `--native` 核对签名信号及共享现金账本，加 `--joint` 检验两个信号各自不足、合起来能决定预留的情况，加 `--carry` 核对跨相邻报价保留可行性证明的效果。[分步核对与可复用验证](ORDERED_MEMORY_PROPOSAL.md#定向披露与可复用的可行性验证)

`python financial_choice_paid_proof_transfer.py` 比较完整重证、同一请求缓存、忽略已付值的缓存及按已付事实蕴含方向复用。加 `--native` 核查改变已付前缀后的签名执行和账单。`python financial_choice_release_drift_native.py` 复核公告漏列与有偿核对。加 `--transport` 比较实际目录发布后的完整重证与语义复用。[公告之外的目录与已付事实变化](ORDERED_MEMORY_PROPOSAL.md#公告之外的目录与已付事实变化)

`python financial_choice_release_availability.py` 测试供应商只披露旧证据能否取回时，harness 如何选择预留。加 `--native` 逐笔核对签名账单，加 `--bounded` 复核预留选择是否满足两笔采购与共享预算，可与 `--native` 同时使用。[面向预留的查询](ORDERED_MEMORY_PROPOSAL.md#直接查询可以保住的旧证据)

`python financial_choice_release_frontier.py` 比较完整目录、字段范围与价格、保留采购顺序的范围前沿，以及只列最终字段的范围前沿。加 `--native` 核查签名查询和执行账单，加 `--contexts` 检查同一份报价披露能否跨已付状态重用，加 `--filings` 复跑公开披露衍生报价，可与 `--native` 同时使用。[可在本地复核的披露](ORDERED_MEMORY_PROPOSAL.md#让供应商披露证据范围让-harness-决定可行性)

`python financial_choice_release_information_bound.py` 复现两个不可区分发布需要互斥预留时的结算上界。加 `--native` 在两种签名接口核查付费信息跨过可行动作现金门槛的对照。[查证与行动的现金边界](ORDERED_MEMORY_PROPOSAL.md#查证也可能用掉行动所需的现金)

`python financial_choice_release_policy_learning.py` 重放连续发布期间的查询学习。加 `--filings` 复跑公开披露衍生报价，加 `--stress` 改变结算价值与发布反馈延迟，加 `--paired` 按报价布局重采样估计成对差值。`--native` 和 `--native-long` 在两种签名接口逐笔核查查询、预留和结算。`python financial_choice_release_policy_model.py` 用冻结的 Flash 回答复评同一历史输入有无动作收益摘要的两种提示。[从结算反馈学习何时查证](ORDERED_MEMORY_PROPOSAL.md#从结算反馈学习何时查证)

`python financial_choice_release_fee_replay.py` 用冻结的实际发布与已付前缀核查终端取证费用。加 `--learn` 重放将预期终端费用纳入学习目标的对照。模型对照加 `--think-record` 或 `--think-small-record` 可复评两个推理模式批次。[账单与学习目标](ORDERED_MEMORY_PROPOSAL.md#从结算反馈学习何时查证)

`python financial_choice_release_coverage.py` 在全口径费用目标下比较直接执行、允许放弃、预测覆盖保护和逐前缀覆盖保护。加 `--native` 执行两种签名接口的配对轨迹，加 `--filings` 或 `--native-filings` 复跑披露衍生报价，加 `--delay` 检查反馈延迟。`--frontier` 用同一签名轨迹求解事后最优的费用与结算前沿，`--lookahead` 和 `--native-lookahead` 比较只看当期费用与估计下一笔可用覆盖余额的策略。`python financial_choice_release_coverage_oracle.py` 在同一覆盖护栏下计算已知发布分布、即时反馈的因果动态规划对照。[结算覆盖与整体费用](ORDERED_MEMORY_PROPOSAL.md#在每个结算前缀约束覆盖)

`python financial_choice_release_post_query.py` 在两种签名接口上重放同时拥有两项可行预留、后续取证价格不同的配对报价。加 `--audit` 在已经签名回放的发布轨迹上复算两种选择是否产生不同账单。[查询后比较取证费用](ORDERED_MEMORY_PROPOSAL.md#在每个结算前缀约束覆盖)

`python financial_choice_release_partial.py` 比较只收到自身结果、收到基线结果上界、等到配对结果和把超时当失败时的覆盖。加 `--native` 复放签名的执行与被裁剪的反馈，加 `--filings` 使用披露衍生报价。[不完整的结果反馈](ORDERED_MEMORY_PROPOSAL.md#用不完整回执核算覆盖)

`python financial_choice_release_reactive.py` 将同一发布下的影子基线与会改变发布的独立基线轨迹并列核算。加 `--native` 签名重放两条轨迹，加 `--filings` 复放披露衍生报价，加 `--censored` 或 `--native-censored` 裁掉独立基线反馈。`--witness` 验证供应商实际记住两笔、保护规则只预留一笔时的具体失败回合。[会被策略改变的发布](ORDERED_MEMORY_PROPOSAL.md#供应商会响应策略时覆盖按哪条轨迹核算)

`python financial_choice_release_leases.py` 比较同动作、保守记忆上界、付费状态核对、付费记忆上界与免费上界。加 `--filings` 使用披露衍生报价，加 `--native` 重放两种签名工具的实际账单。`--collision` 重放目录相同却仍受历史影响的案例，`--witness` 核对取证费用挤占与持有记忆上界凭证后的偏离和回归。[有价状态与记忆上界](ORDERED_MEMORY_PROPOSAL.md#付费核对供应商状态与记忆上界)

`python financial_choice_release_lease_oracle.py` 对同一反应式轨迹求带覆盖约束的事后最优净收益。`python financial_choice_release_dominance.py` 比较保持行为一致、已知恢复期、保持未来结算可行性支配关系三种策略。两组复现都可以加 `--filings` 使用披露衍生报价。`financial_choice_release_dominance.py` 加 `--native` 在两种签名接口上逐笔核对费用与结算。[覆盖约束下的事后上界](ORDERED_MEMORY_PROPOSAL.md#付费核对供应商状态与记忆上界) [未来结算可行性](ORDERED_MEMORY_PROPOSAL.md#不同的供应商状态可以保持结算覆盖)

`python financial_choice_release_belief.py` 比较从回执被动学习、购买本轮来源与知道规则。加 `--calibration` 比较按候选分歧和按待执行动作购买隔离历史，取证与结算共用钱包。两组都可加 `--filings` 使用披露衍生报价，或加 `--native` 重放签名账单。`python financial_choice_release_probes.py` 检查指定偏离所需的证据。加 `--structured` 重放三种已保存的 Flash 条件，加 `--native` 核对这些探针的签名与费用。`--live-structured --record` 在有港科广凭据时运行真实模型请求。[从计费反馈学习动作许可](ORDERED_MEMORY_PROPOSAL.md#从计费回执学习状态关系)

`python financial_choice_release_value.py` 估算隔离回执在发布段内的复用收益，逐轮选择购买、推迟或放弃。加 `--two` 允许在预测窗口中规划两笔相关取证，加 `--filings` 使用披露衍生的报价，加 `--native` 与两种签名接口的实际账本对照。`--panel` 取每个合成报价族和披露报价族的第一条布局，包含两种取证价格与两次种子。[跨结算轮次的取证价值](ORDERED_MEMORY_PROPOSAL.md#跨结算轮次的取证价值)

`python financial_choice_release_value.py --certificate-depth` 穷举各候选语义族需要的最小固定取证集合。`--certificate-depth-native` 用两个签名接口复现未纳入三轮奇偶反应时的错误放行。[候选规则集合改变后的证书检查](ORDERED_MEMORY_PROPOSAL.md#跨结算轮次的取证价值)

`python financial_choice_release_priors.py` 重放冻结的 Flash 文档先验。加 `--heldout` 使用新的文档写法，加 `--live --record` 重新取得尚未冻结的先验。`python financial_choice_release_prior_execution.py` 运行带文档先验的报价面板，`--heldout` 切换文档写法，`--native` 执行双接口签名重放，`--buy-ablation` 比较同一先验是否允许取证，`--effect-ablation` 按允许动作的等价类合并先验权重。[先验与结算的配对对照](ORDERED_MEMORY_PROPOSAL.md#文档先验只参与估价)

`python financial_choice_release_prior_execution.py --heldout --native-effects` 将候选权重按许可方向合并后，在两种签名接口重放留出说明对照。

`python financial_choice_release_receipt_trust.py` 比较自然采购和发布段首四轮内尝试购买共同校准回执。`--detectability` 穷举固定菜单在不同证据预算下可达到的最大似然比。`--actionability` 同时穷举可签证的动作权限与似然比报警。`--cluster` 测试相关的陈旧候选，`--review` 重放冻结的 Flash 复核，`--veto` 比较均匀预测也要求回本的选购规则，`--native` 逐笔对照两种签名接口并可与 `--review` 合用。`python financial_choice_release_receipt_review.py` 复评已保存的模型输出。[方法、账本与结果](ORDERED_MEMORY_PROPOSAL.md#签名回执能否及时纠正文档先验)

`python financial_choice_release_information_oracle.py` 计算同一测试轨迹下无采购、同钱包付费、可用独立钱包付费、免费回执和提前知道真实规则时的净收益上界。`--windows` 把事后采购集中到每段头四轮或尾四轮，`--online-windows` 用同一在线策略比较窗口，`--native` 在两种签名方言重放最优方案的账单。`python financial_choice_release_scope_planning.py` 冻结探针菜单并对照 6、12、18 轮估价，`--expanded` 扩充规则族，`--opportunity` 用种子 0 选出取证有收益的布局后再用种子 1 和 2 复评。[事后上界和前瞻消融](ORDERED_MEMORY_PROPOSAL.md#可证动作在结算账本上的价值)

`python financial_choice_release_opportunity_gate.py --anchored --collect` 复放从同一无采购前缀分出的候选策略。`--anchored` 复训跨报价族选择器并应用两个阶段窗口。`--anchored --native` 重放签名样本，添加 `--feedback` 可核对两轮被动观察后更新的版本。`--deployment` 逐段使用各策略自己的余额闭环部署，可加 `--robust` 复放训练阶段用两种说明校准文档权重的对照。单独使用 `--robust` 复训该对照。`--twins` 比较旧说明相同而新规则不同的采购得失。[首段取证学习协议](ORDERED_MEMORY_PROPOSAL.md#学习何时打开早期采购)

`python financial_choice_release_receipt_policy.py` 复放固定首条回执后停止、续购和根据答案分流的机制对照。`--native` 在两种签名接口上验证账本。`--collect` 生成共用首条回执的配对数据，`--assess` 复训和评分分阶段策略，`--deployment` 执行闭环对照，也可加 `--native` 逐笔核对。`--calibrated` 使用在内层报价族留出上校准的价格门槛。`--misstop` 签名复核陈旧说明下损失最大的误停例。[依据已付回答决定续购](ORDERED_MEMORY_PROPOSAL.md#根据首条回执的答案决定是否续购)

`python financial_choice_release_certificate_fallback.py` 复跑 12 个新布局和新种子的证书估价对照。默认复核接近零的停止分数，`--all-stops` 复核所有停止且最多补买一条，`--myopic` 将结构估价缩到一轮，`--forecast-feedback` 使用本段已经见到的报价更新经济预测。`--witness --native` 验证原误停例，`--rescued --native` 验证独立样本中的续购收益，`--liquidity` 用新种子复测现金管理报价。`--exposure` 固定采购前缀和费用，改变后续响应次数，添加 `--native` 可在两套签名实现验算端点。[停止决策的证书估价](ORDERED_MEMORY_PROPOSAL.md#用可执行许可复核停止)

`python financial_choice_release_factorial_bench.py --prepare` 检查冻结的 576 个任务清单。省略参数复现主面板与两个事后上界，`--smoke` 在固定布局、种子和价格下检查全部规则、作用域及复用设定。`--native-matched` 用两种签名接口对照取证深度和后续响应。`--paired` 用同一预测器分别回放允许与禁止采购，分解执行和采购各自的收益。`--timing` 测试日历错一轮与平滑估计。`--forced` 计算恰好购买零、一、两条回执时的事后最优净收益。`--planning` 比较相同实付上限下逐条和联合估价。`--native-planning` 用两种签名接口重放其中四个条件。[取证与许可复用](ORDERED_MEMORY_PROPOSAL.md#取证难度与许可复用)

`python financial_choice_release_factorial_bench.py --prepare-transfer` 验证 1,152 个迁移任务的清单，`--transfer` 复跑评测。`python financial_choice_release_factorial_reveal.py --transfer` 复现采购前后公开日历的精确配对对照，加 `--native` 核对披露报价的签名见证，加 `--rule-bound` 计算首笔采购的后悔下界。[迁移与揭示结果](ORDERED_MEMORY_PROPOSAL.md#联合估价迁移与不可避免的首笔成本)

给评测脚本加 `--reserve` 或 `--transfer-reserve` 复现两个面板的费用缓冲对照。`--transfer-settlement` 在四个披露报价布局中分别给估价器精确计费、生成器报价频率及两者，并提供同估价器的禁购基线。

`python financial_choice_release_factorial_credit.py --transfer` 对照使用全部余额反馈、仅用本方结算、只在售卖期刷新、只在售卖后刷新和冻结额度。加 `--native` 复核上轮披露案例的两套签名余额轨迹。`python financial_choice_release_factorial_bench.py --transfer-hints` 和 `--transfer-notes` 分别复现现金与规则提示、DeepSeek 说明解析的在线消融。`python financial_choice_release_structured_notes.py --revision-control` 离线复放改版说明的版本绑定与提示对照。[覆盖余额与说明版本](ORDERED_MEMORY_PROPOSAL.md#覆盖余额会更新规则说明有版本)

`python financial_choice_release_factorial_bench.py --credit-planning` 复现在线预测本方结算可产生的覆盖余额。用 `--native-credit-planning` 重放一个有益采购和一个无益采购的签名账本。

`python financial_choice_release_factorial_allocation.py --source transfer` 在同价、同作用域与同回执数构成下审计任务选择，`--source credit` 使用上一轮额度预测面板。运行 `python financial_choice_release_factorial_direct.py` 可用冻结的 DeepSeek 回复离线重放八条披露任务，`--native` 核对两个签名接口上的相同工具选择。

给直接决策脚本加 `--thinking --extend-thinking`，重放先用 1,024 token、只在截断时补到 4,096 token 的固定八条轨迹。再加 `--compare` 核对三个直接决策模式与同任务的联合规划结果。

用 `python financial_choice_release_factorial_bench.py --joint-planning --joint-layout filing-frontier-18 --record` 逐个重跑四个披露布局（编号 18 到 21），然后用 `--joint-planning --assemble-joint --record` 核对并合并全部分片。用 `--native-joint-planning` 验证两个签名账本。用 `python financial_choice_release_factorial_allocation.py --source joint --randomization-test` 重放固定购买数的精确置换。[联合估价与分配](ORDERED_MEMORY_PROPOSAL.md#余额预测与现行规则先验的互补性)

从[公开任务清单](native_route_results/financial_choice_release_factorial_transfer_tasks.json)选一个 ID，运行 `python financial_choice_release_factorial_serve.py --transfer --task <ID>`，按每轮返回的 `available_probes` 写入 `{"probe":0}`，或按 `available_actions` 写入 `{"action":3}`。可以购买一条回执后再选动作。结束时返回 agent 与同一轨迹的参考结算。加 `--dialect invoice` 或 `--dialect allocation` 使用本机签名工具。评估晚揭示时用 `--late-calendar`，向 agent 转发会话事件，任务选择参数和清单由评估端持有。

对同一个任务加 `--notice-round 3`，即可在开售时收到归档说明，并在第 3 轮决策前收到现行说明。轮号从 0 开始，第 4 轮为采购关闭。用 `python -m financial_choice_release_factorial_notice --layout filing-frontier-18 --record` 逐个复跑编号 18 至 21 的披露布局。`--assemble` 核对并合并分片，`--native` 重放签名账本和公开会话样例。默认核对已有产物，给相应阶段加 `--record` 落盘。[版本确认的时机](ORDERED_MEMORY_PROPOSAL.md#版本确认的时机与采购窗口)

`python -m financial_choice_release_factorial_anticipation` 用同样的分片和合并参数复放对未来版本发布的估价。运行 `python -m financial_choice_release_factorial_notice_oracle` 可复现精确决策树，树在现行说明发布前仅按已付回执的结果分支。

给版本到达或未来版本估价实验加 `--cross-family`，可复跑冻结清单中的八个抵押品、流动性、返利和续期布局。`python -m financial_choice_release_factorial_commitment` 使用相同的布局、合并和跨合约参数，重放保留采购规划但拦截实际付款的对照。给付款拦截重放加 `--anticipation`，可对估计未来说明的策略做同样分解。

用 `python -m financial_choice_release_factorial_notice_transfer --layout filing-frontier-18 --record` 生成一个布局的两个种子和价格分片，`--seed 11 --fee 1` 可单独复跑其中一个组合。运行 `--assemble --record` 合并 12 个布局。学习版用 `python -m financial_choice_release_factorial_release_gate --record` 在开售时从等待、中性先验和预测说明三个策略中选择，`--native --record` 重放实际在线选择和签名回执。

运行 `python -m financial_choice_release_factorial_first_payment_labels --layout filing-frontier-18 --record`，在冻结的等待轨迹上对每轮和每个合法探针计算首付款价值。全部布局完成后用 `--assemble --record` 合并。加 `--bridge` 比较版本发布前至多购买一条的情形。

用 `python -m financial_choice_release_factorial_bridge --fit --record` 学习首条回执的购买时点和探针。`--layout filing-frontier-18 --record` 闭环重放所选布局，`--assemble --record` 汇总留出轨迹，`--native --record` 核对两种签名接口和公开 JSONL 会话。先用 `python -m financial_choice_release_factorial_bridge_rollouts` 生成并合并实际续期策略的逐探针重放，再给学习程序加 `--rollouts` 或 `--backward` 可分别训练固定的等待增量或相对所学等待策略的增量。

用 `python -m financial_choice_release_factorial_bridge_capacity --layout filing-frontier-18 --record` 对照将一条回执上限用于规划递推和仅用于执行。`--assemble --record` 汇总全部布局，加 `--at-close` 将说明推迟到收市，`--native --record` 核对签名会话。`--contrast` 将两种发布时间的差异分解成收费和其他结算收益。

给公开会话加 `--notice-round 3 --uncertain-notice`，评估端将在第 3 轮决策前发送现行说明。用 `--notice-round 4 --uncertain-notice` 则在采购窗口关闭后发送。两种会话均在开场公布相同的到达概率，发布前的付费回执上限为一条。`python -m financial_choice_release_factorial_uncertain_arrival --layout filing-frontier-18 --record` 生成单个布局分片，`--assemble --record` 合并。`--sensitivity` 重算不同送达频率下的配对收益，`--miss-ablation` 将缺席更新的差异分解成收费与普通结算，`--native` 核对两种签名工具和公开会话。精确上界用 `python -m financial_choice_release_factorial_arrival_bound` 的相同布局与合并参数。[不确定发布时间实验](ORDERED_MEMORY_PROPOSAL.md#发布时间不确定时的采购)

规划器的 `--native-miss` 签名复核晚到时启用和关闭缺席更新的同一任务。精确上界合并后使用 `--decompose --record`，计算禁提前采购时获知日期还有多少价值。对规划器和上界的分片及合并命令加 `--seed 12` 重做第二种子。`python -m financial_choice_release_factorial_arrival_shift --record` 用第一个种子拟合派发权重，再用第二个种子计算发布频率变化时的最坏后悔。

用 `python -m financial_choice_release_factorial_arrival_window --record` 复跑两个候选日期都在采购窗口内的先导实验。评估第 1 和第 3 轮分别送达说明，共 240 条配对会话。加 `--exact` 复算同一任务子集的日期信息价值。

用 `python -m financial_choice_release_factorial_selective_arrival --record` 复跑选择性更新。三组发布日期在两个种子、两个回执价格、十二个报价布局上交叉。`--layout` 和 `--fee` 可选单个分片，`--assemble` 核验并合并。用 `python -m financial_choice_release_factorial_selective_arrival_bounds --record` 精确求界，加 `--audit` 核对闭环账本。`python -m financial_choice_release_factorial_selective_arrival_native --record` 用两个签名工具重放代表分叉。公开 JSONL 入口可用 `--notice-prior 2 1 --notice-prior 4 1 --notice-round 4` 设置相同的两个候选日期，并由评估端在实际轮次送达。

用 `python -m financial_choice_release_factorial_multidate --record` 复跑三个及四个候选发布日期，`--exact --record` 计算不同采购权限和到达信息下的上界，`--audit --record` 逐组检查闭环结算，`--diagnose --record` 按报价布局汇总配对结果。`python -m financial_choice_release_factorial_multidate_native --record` 用两个签名工具重放发布前决策的分叉。`python -m financial_choice_release_factorial_multidate_flash --replay` 离线重放 24 条直接模型会话，省略 `--replay` 时汇总同任务对照。公开 JSONL 示例为 `--notice-prior 0 2 --notice-prior 2 1 --notice-prior 4 1 --notice-round 2`。

用 `python -m financial_choice_release_factorial_wallet_timing --record` 重放现金冲击的精确反事实。`--online --record` 在保留开场现金的条件下组合两条现金路径和两个发布日程，`--signal --record` 检验仅使用当前现金信号更新采购预测的版本，`--audit --record` 核对精确上界和两次闭环实验的配对。试验说明见[多次通知缺席与未来采购机会](ORDERED_MEMORY_PROPOSAL.md#多次通知缺席与未来采购机会)。

用 `python -m financial_choice_release_factorial_selective_arrival_booking --record` 复跑按实际交易动作给回执估值的对照。加 `--audit` 核对控制组是否逐条匹配主面板，并检查新策略的分组收益上界。`--diagnose --record` 复跑主面板中整段更新与仅更新采购选择了不同回执路径的会话。

用 `python -m financial_choice_release_factorial_future_booking --record` 复跑第 0/2 和第 1/4 轮两个新日期组合。未来采购由说明缺席后的模型打分，递推中的普通交易用实际入账策略选取。`--assemble` 合并分片，`--exact --record` 求上界，`--audit --record` 核对全组，`--adjacent --record` 验证只有一轮仍待说明时的等价关系。`--native --record` 在两种签名工具上复核代表性分叉。

用 `python -m financial_choice_release_factorial_pending_rollouts --label --record` 重放同一可见状态的各个合法首笔回执与继续等待。依次用 `--train --record` 拟合并冻结策略、省略模式运行留出闭环，再用 `--audit --record` 核对执行分支及留出策略的精确上界。`--diagnose --record` 把三个采购估价策略的选择与实际结算分支逐条配对。训练与留出使用不同种子、发布日期、报价族和价格。

给标签、拟合、留出和审计命令加 `--match-date`，在保留同一留出任务和其他隔离条件时，用相同发布日期重建训练标签。在拟合、留出和审计时再加 `--shared-rounds`，固定训练可见的前两个购买轮次。另用 `python -m financial_choice_release_factorial_future_booking_transfer --record` 复跑完全留出的报价布局和种子 13。

用 `python -m financial_choice_release_factorial_receipt_residual --record` 将结构化采购分数与同一公共前缀的真实结算选项配对。用 `python -m financial_choice_release_factorial_receipt_residual_policy --fit --record` 冻结残差模型。加 `--offline --record` 复算分支选择，省略模式可逐任务按同一签名回执约束执行策略并复核精确上界。公开报价的 DeepSeek 对照入口为 `python -m financial_choice_release_factorial_receipt_residual_flash --live --record`，使用缓存加 `--replay`，与规划器对照时省略模式。

用残差策略脚本的 `--decompose` 分别固定购买轮次或回执排序，再执行离线分解与闭环核验。用 `python -m financial_choice_release_factorial_receipt_threshold --fit --record` 冻结直接按执行收益挑选的价格倍数门槛，分别用 `--offline --record` 和默认模式复算分支与真实结算。残差策略脚本的 `--native --record` 可重放选择发生分叉的公开签名会话。

运行 `python -m financial_choice_release_factorial_arrival_flash` 比较冻结的 DeepSeek 回复与同任务规划器。`--replay` 逐条离线重放缓存回复，`--native` 重放两种签名工具。需要采集模型回复时用 `--live --record`。

### 变化的验证工具窗口

用 `python -m financial_choice_release_factorial_market --prepare --record` 冻结独立报价任务，用不带 `--prepare` 的命令计算精确采购上界。加 `--timing-controls --record` 比较获准只在实际首次开放时购买的策略。窗口随会话变化，执行器仅公布市场先验和当轮开放状态。通过 `python -m financial_choice_release_factorial_serve --task ID --verification-market staggered --market-path 0 --notice-schedule within-window --notice-round 3` 运行 JSONL。任务 ID 见 [验证市场公开面板](native_route_results/financial_choice_release_factorial_verification_market_tasks.json)。

`python -m financial_choice_release_factorial_market_eval --local --record` 执行确定性对照。加 `--common-opening` 可使用开场共同开放的场景，并加入首次开放对照。`--replay` 重放同模型对照的冻结回复，`--diagnose --record` 审计同模型的首处分叉是否发生在采购，`--signed --record` 用两种签名工具重放模型轨迹，`--signed-local --record` 重放确定性轨迹。[协议与精确对照](ORDERED_MEMORY_PROPOSAL.md#可观测的验证工具开放状态)

### 执行器条件化与 FINCH 归档验证

用 `python -m financial_choice_release_factorial_actor_eval --prepare --record` 冻结执行器估价留出。用 `--live --record` 录制或用 `--replay` 复跑相同 Flash 执行路径，`--signed --record` 核验代表交易。`python -m financial_choice_release_factorial_actor_forks --live --record` 在首个合法机会生成买入与延后完整分叉，也支持 `--replay` 和 `--signed --record`。`--attribute --record` 按轮复放现金与证据费，`--rights --record` 检查新证据对合法菜单的影响。`python -m financial_choice_release_factorial_actor_imitation --record` 验证参考成交规则。给执行器实验增加 `--rollout`，会选择独立的参考延续留出。

用 `python -m finch_financial_loss_timing --record` 求解归档发票的付费验证时点，`--signed --record` 核验归档样例与持续开放下的反馈反例。[研究记录](ORDERED_MEMORY_PROPOSAL.md#完整执行分叉与可预测的参考成交)

用 `python -m financial_choice_release_factorial_scope_timing --record` 比较固定报价下单张回执的支付时点与行动授权，`--signed --record` 用真实收据复现一项新增合法动作。在执行器实验中用 `--rollout --briefed` 选择与完整候选集留出匹配的预认证任务。[授权深度对照](ORDERED_MEMORY_PROPOSAL.md#单张回执的行动授权范围)

### 证据采购与行动接管

用 `python -m financial_choice_release_factorial_execution_eval --prepare --record` 冻结配对任务，再用 `--live --record` 录制 Flash 四组对照。`--replay` 从冻结的模型回复重放，`--diagnose --record` 核对首次改动由哪个新动作引起，`--signed --record` 运行两个签名接口。加 `--coupled` 使用由实际接管规则构造的估价基线。加 `--replicate` 在该组的同批新报价复跑原四组，复用相同的接管执行记录。[交互与部署结果](ORDERED_MEMORY_PROPOSAL.md#付费证据与实际成交接管的交互)

在成交接管命令中加 `--matched`，可在同一批报价上交叉比较采购估价和接管估价，固定其中一侧解释另一侧的贡献。该对照从相同原始模型请求的缓存复放已经录制的部分。

`python -m financial_choice_release_factorial_execution_aggregate --figure` 验证两批配对合并数据并重画区间图。`python -m financial_choice_release_factorial_menu_feedback --prepare` 核验首次扩张状态清单，`--live --record` 录制同一状态下的两种菜单提示，`--replay` 从冻结回复重跑。

`python -m financial_choice_release_factorial_menu_closed_loop --prepare` 核验建议闭环实验，`--live --record` 和 `--replay` 复现与原模型及直接接管的配对结算，`--signed --record` 从两种签名接口复验每批的成交分叉。
