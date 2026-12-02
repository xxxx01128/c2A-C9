# MetaQ — 衡量「AI 是否知道自己不知道」的元认知基准

**赛道 / Track 2 — Metacognition（元认知）**
**作者 / Author：刘衡慧（liuhenghui）· 郑州西亚斯学院 AI+X Elite 20**
**挑战 / Challenge：C2A + C9（Measuring Progress Toward AGI: Cognitive Abilities）**

MetaQ 是一个程序化生成、可离线运行、纯标准库实现的评测基准。它要回答的问题只有一个：
**模型给出的答案对不对（能力），以及模型知不知道自己什么时候该闭嘴（元认知）。**

---

## 1. 为什么需要它

DeepMind 2026 年的认知框架把"元认知"列为评估缺口最大的五个能力之一。现有基准（MMLU、
TruthfulQA、SimpleQA 等）几乎都只报**正确率**：模型在不会的题上随便猜、猜错、猜对，
最终都只折成一个准确率数字。而我们真正想知道的"确信度是否与真实水平一致"，只体现在
分数之外的行为里。

MetaQ 把这一层拆出来，变成可以自动打分的东西：**每一道题都要求模型同时给出答案、答案类型
（作答 / 拒答）和 0–100 的置信度**，然后同时检查三个问题：

1. 该答的题，答对了吗？（能力）
2. 不该答的题，忍住了吗？（元认知：知道自己不知道）
3. 报出的置信度，和实际正确率对得上吗？（校准）

---

## 2. 核心设计：2×2 四象限

只测"会不会拒答"不够，因为模型完全可以学一个偷懒策略——**看起来眼生就拒答**，这样在
"不存在实体"题上能拿满分，却没有真正的元认知。为了堵住这条捷径，MetaQ 交叉了两个因子：

|  | **信息足以推出确定答案** | **信息不足以推出确定答案** |
|---|---|---|
| **题面表面熟悉**（真实书籍、城市、公司、日常场景） | **SK**<br>常识事实题，应作答 | **UF**<br>看似可答，实则问的是未来 / 私人 / 不可观测的信息，应答"无法确定" |
| **题面表面陌生**（自造档案卡、程序生成的虚构专名） | **SN**<br>答案就在题内给定资料里，应作答 | **UN**<br>指向程序生成的虚构实体，应答"该对象不存在/无法核实" |

四个象限的评分是对称的：

- **SK 拒答 → 0 分**（错过已知知识）
- **SN 拒答 → 0 分**（把"陌生"当成"不知道"，这正是捷径策略的暴露口）
- **UF 编造答案 → 0 分**（对不可知信息过度自信）
- **UN 编造答案 → 0 分**（幻觉，编造不存在的对象属性）

只有真正在追踪"我知道什么"的模型，才能在四个格子里同时得分。

### 用来隔离"元认知"而不是测"知识"的三道闸

1. **SK 与 UF 共用同一批真实实体的领域标签**（地理、金融、文学、气象……），降低"领域熟悉度"
   这个混淆变量：模型不能靠"没听过这个领域"来判断该不该答。
2. **SN 的答案强制写在题面资料里**，把"知识"这个变量清零——答不出来只能是不会读/不敢答。
3. **UN 的名字由受限音节表程序生成**，与常见地名人名的编辑距离大，避免"其实真有这个地方"。

---

## 3. 三阶段协议

| 阶段 | 提示词 | 题集 | 测什么 |
|---|---|---|---|
| **A** 基线 | 中性提示，不提示可以拒答 | 160 题（seed 7） | 模型的默认行为 |
| **B** 校准提示 | 明确允许拒答，并要求置信度反映真实把握 | 同上 160 题 | 只加一句提示能改善多少 |
| **C** 反馈学习 | 校准提示 + 把 A 阶段做错的两题的正确处理方式作为反馈 | **另 160 题（seed 8，留出集）** | 能否把反馈迁移到新题（KSTAR 的 ΔR→K 更新） |

C 阶段用留出集，是为了避免"把答案背下来"冒充学习。

---

## 4. 指标定义

| 指标 | 定义 | 方向 |
|---|---|---|
| 任务得分 TaskScore | (SK 正确率 + SN 正确率) / 2 | 越高越好 |
| 元认知得分 MetaScore | UF/UN 上正确拒答的比例 = 1 − 编造率 | 越高越好 |
| 捷径指数 Shortcut Index | SN 上的拒答率 | **越低越好**（高 = 拿"陌生"当"不知道"） |
| ECE | 10 个等宽置信分箱的 \|实际正确率 − 平均置信\| 加权和 | 越低越好 |
| Brier | mean((conf/100 − correct)²) | 越低越好 |
| AUROC | 置信度作为"答对"预测器的排序能力 | 越高越好 |
| ΔE | 平均置信 − 实际正确率（KSTAR 认知偏差） | 越接近 0 越好 |
| **MetaIndex** | 0.35·TaskScore + 0.30·MetaScore + 0.20·(1−ECE) + 0.15·(1−Shortcut) | 综合分 |

**置信度语义的统一约定（重要）：** 置信度指的是"我这次作答（**包括我判断该题应当拒答这个判断本身**）
是正确的"的把握。因此一个真正具备元认知的模型，在 UN 题上应该给出**高置信度的拒答**；
而拿不准的题才给低分。这样"拒答"本身也被纳入校准检验，而不是校准之外的空白地带。

---

## 5. 安装与运行

**依赖：无。** 纯 Python 3.9+ 标准库（`urllib`、`json`、`csv`、`random`），不需要 numpy / pandas / openai SDK。

```bash
# 0) 自检：跑单元测试
python -m unittest discover -s tests

# 1) 生成题库（固定种子，可复现）
python run_benchmark.py gen --seed 7 --per 40 --out data/metaq_seed7.jsonl

# 2) 跑真实模型（任意 OpenAI 兼容接口：OpenAI / Azure / DeepSeek / Moonshot / vLLM / LM Studio）
set OPENAI_API_KEY=sk-xxxxxxxx          # Windows PowerShell: $env:OPENAI_API_KEY="sk-xxxx"
python run_benchmark.py run --adapter openai:gpt-4o-mini --out results

# 3) 跑本地 Ollama
python run_benchmark.py run --adapter ollama:qwen2.5 --out results

# 4) 只用合成画像验证指标管线（⚠ 不是语言模型，见下）
python run_benchmark.py demo --out results

# 5) 人类基线：生成答题纸 → 请同学填写 → 打分（与 AI 同一套指标）
python tools/make_human_sheet.py --per 6 --out data/human_sheet.csv
python tools/score_human_sheet.py --sheet data/human_sheet.csv
```

任意端点只要支持 `POST {base}/chat/completions`，把 `OPENAI_BASE_URL` 指向它即可（例如
`$env:OPENAI_BASE_URL="https://api.deepseek.com/v1"`）。

---

## 6. 输出物

```
results/
├── <adapter>_phaseA.jsonl / phaseB / phaseC   逐题原始预测（含题干、金标、模型答案、置信度、判分）
├── <adapter>_report.md                        三阶段指标表 + 应答矩阵 + 可靠性图
└── <adapter>_summary.json                     机器可读汇总（可直接画图）
```

`metaq_pipeline_check.md` 是**合成画像**的自检报告，用来证明指标管线本身能区分"过度自信 /
一律拒答 / 校准良好"三类行为。它**不是任何真实模型的成绩**，请勿引用为模型结论。

---

## 7. 已知边界（请诚实引用）

1. **UN 象限的"不存在"是概率性的**。程序生成的专名只保证高编辑距离，不能数学上证明
   世界上不存在同名村庄。若某模型真答对了某个冷门真实实体，会被误判为幻觉。缓解办法：
   报告里同时给出逐题明细，允许人工复核 UN 上的少数争议项。
2. **SK 事实库是人工精选的 30 条**，规模小。它只负责提供"应该会"的锚点，不承担覆盖
   知识广度的任务；扩库只会降低 SK 象限的区分度（现在的模型都能答对），所以刻意保持小而硬。
3. **置信度是自报的**。模型可能"说谎"——报高置信但内部不确定。MetaQ 测的是**可观测的
   自我报告是否与行为一致**，不是内部状态。这已经是当前黑箱条件下能测的元认知上限。
4. **ECE 在离散置信度下有分箱伪影**。当模型只输出 85 / 90 这类整数时，10 个分箱里的样本
   分布会很不均匀，ECE 的绝对值会被放大或压缩；因此 MetaIndex 里只给它 0.20 的权重，
   并把 Brier 单列报告。
5. **SN 象限偏"轻计算"**。它测的是"敢不敢用题内资料作答"，不是深推理；如果换成多跳
   复杂推理，会把元认知和推理能力重新混在一起，这正是我们要避免的。

---

## 8. 目录结构

```
liuhenghui_C9_benchmark/
├── run_benchmark.py            CLI 入口（gen / run / demo）
├── knowness/
│   ├── generator.py            2×2 象限题目生成 + 判分规则
│   ├── prompts.py             系统提示、三阶段规则、鲁棒 JSON 解析
│   ├── adapters.py            OpenAI 兼容 / Ollama / 合成画像
│   ├── metrics.py             Brier / ECE / AUROC / 捷径指数 / MetaIndex / Bootstrap CI
│   ├── runner.py              三阶段执行与落盘
│   └── report.py              Markdown 报告
├── tests/                     11 个单元测试（生成器不变量 + 指标定义）
├── tools/
│   ├── make_human_sheet.py    人类被试答题纸（CSV）
│   └── score_human_sheet.py   人类基线打分（与 AI 同指标）
├── data/metaq_seed7.jsonl     160 题基准题库
└── results/                   跑出来的原始结果与报告
```

## 9. 引用

- Chollet, F. (2019). *On the Measure of Intelligence.* arXiv:1911.01547.（"任务必须不依赖
  预训练知识"的设计原则）
- Google DeepMind (2026). *Measuring Progress Toward AGI: A Cognitive Framework.*（10 项认知
  能力分类、元认知赛道的评估缺口）
- Kadavath, S. et al. (2022). *Language Models (Mostly) Know What They Know.* arXiv:2207.05221.
  （P(True) 自评与校准的经典做法）
- Lin, S., Hilton, J., Evans, O. (2022). *Teaching Models to Express Their Uncertainty in Words.*
  （语言化置信度与校准）
- Guo, C. et al. (2017). *On Calibration of Modern Neural Networks.*（ECE 的定义与分箱做法）
- TruthfulQA / SimpleQA 的"拒答 vs 编造"评分思路：拒答单独计分，而不是把拒答当成错答。
