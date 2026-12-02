# Modern LLM Post-Training Lab (`train_from_scratch`)

一个覆盖 **Modern LLM 架构 + 工业界完整后训练流程（4 周实施计划配套代码）** 的纯 PyTorch 实验项目（原生支持 Apple Silicon MPS / CUDA / CPU）：

- **现代架构 (`model.py`)**: Pre-RMSNorm + SwiGLU + 可选 Sparse MoE + GQA + QK-Norm + RoPE + Tied Embeddings + KV-Cache + 从零实现 LoRA (`LoRALinear` / `merge_lora`) + `RewardModel` & `ActorCritic`
- **优化器与调度 (`optim.py`)**: Muon (Newton-Schulz 正交化) + AdamW 混合优化器、WSD (Warmup-Stable-Decay) 与 Cosine 学习率调度
- **对话与双模模板 (`tokenizer_chat.py`)**: ChatML + `<think>` / `<answer>` / `<tool_call>` + 精确的 Assistant-Only `loss_mask`
- **数据与课程学习 (`data.py`)**: 3 阶段难度递增算术推理课程、SFT Sequence Packing、JSONL 数据集加载与防作弊 Verifier
- **后训练核心损失 (`losses.py`)**:
  - SFT: Prompt-Masked Next-Token CE
  - 偏好对齐: **DPO** (含 label smoothing)、**IPO**、**SimPO** (无 Reference Model)、**ORPO**、**KTO**
  - 经典 RLHF: Bradley-Terry Reward Model + **PPO** (`compute_gae` + clipped policy/value loss)
  - 推理强化学习 (RLVR): **GRPO** / **Dr. GRPO** / **DAPO** / **GSPO** / **CISPO** + Schulman `k3_kl`
  - 知识蒸馏: Teacher-Student Masked `KL + CE`
- **分周进阶模块**:
  - `pipeline.py`: 端到端闭环（Pretrain -> Packed/LoRA SFT -> 偏好对齐 -> 课程化 RLVR -> Checkpoint 保存）
  - `stage_ppo.py`: Bradley-Terry RM 训练 + PPO 强化学习
  - `stage_distill.py`: Teacher -> Student 知识蒸馏
  - `stage_agent_rl.py`: 多轮 `<tool_call>` 工具调用沙盒与 `<tool_response>` 掩码 Agentic RL (CISPO / GRPO)
  - `eval_suite.py`: 跨阶段 **Pass@1 / Pass@k**、`/think` vs `/no_think` 双模长度与准确率对比表
  - `chat_cli.py`: 交互式与单条推理 CLI

## 快速运行 (macOS Apple Silicon + `uv`)

```bash
uv sync
uv run pytest                                  # 运行全套单元测试
uv run python pipeline.py --device mps         # 最小闭环 (Muon+WSD -> Packed SFT -> SimPO -> DAPO)
```

## 按 4 周计划分阶段运行

```bash
# 第 1 周：基础闭环 + LoRA / SimPO / DPO / ORPO / PPO / GRPO 系列消融
bash scripts/week1_ablation.sh

# 第 2–3 周：知识蒸馏 + 多轮 Tool-Use Agentic RL + Sparse MoE
bash scripts/week2_3_advanced.sh

# 第 4 周：跨阶段 Pass@1 / Pass@k / 双模评测与推理验证
bash scripts/week4_eval.sh
```

---
## **4 周落地实施计划**

| 阶段 | 时间 | 核心目标 | 依托项目 / 硬件 | 关键交付与验收指标 |
| --- | --- | --- | --- | --- |
| **第 1 阶段：最小闭环** | 第 1–2 天 | 用 `uv` 配通 PyTorch (MPS)，跑通现代架构 + 后训练全流程 | `pipeline.py`（本地 M5） | 跑通 `Base -> Dual-Mode SFT -> SimPO -> DAPO`，看懂 `loss_mask`、`response_mask` 与跨阶段准确率提升 |
| **第 2 阶段：算法深潜与消融** | 第 3–7 天 | 吃透纯 PyTorch 工业级后训练算法数学细节并做对比消融 | `scripts/week1_ablation.sh` + `train-llm-from-scratch` | 跑通全流程端到端测试，完成 **Full SFT vs LoRA**、**SimPO vs DPO/IPO/ORPO**、**PPO vs GRPO/Dr.GRPO/DAPO/GSPO** 消融 |
| **第 3 阶段：双语、蒸馏与 Agentic RL** | 第 2–3 周 | 切入真实中文/双语小模型、知识蒸馏、Tool Call 与多轮工具 RL | `scripts/week2_3_advanced.sh` + `minimind` | 跑通 Teacher->Student KL 蒸馏、`CISPO`/`GRPO` 及多轮 `Agentic RL` |
| **第 4 阶段：系统评测与工业收尾** | 第 4 周 | 建立规范评测体系，诊断 RL 训练健康度与推理部署 | `eval_suite.py` + `chat_cli.py` | 输出跨阶段指标对比表，监控 **Pass@1 vs Pass@k**、**KL 散度**、**回复长度**与双模推理 |

## 每周关键动作与避坑要点

1. **第 1 周（先闭环，再消融）**
   - **Day 1–2**：执行 `uv sync && uv run python pipeline.py --device mps`，5 分钟内建立从 RoPE/GQA/QK-Norm 到 RLVR 的全局体感。
   - **Day 3–7**：运行 `bash scripts/week1_ablation.sh`；优先用 **SimPO**（省去参考模型，节省 50% 内存）做偏好对齐；在 RLVR 中开启**算术课程学习**（Level 1 -> Level 3），避免小模型因初始准确率全为 0 导致组内梯度消失。
2. **第 2–3 周（工程化与能力跃迁）**
   - 运行 `stage_distill.py` 体验 Teacher->Student 蒸馏（小模型推理能力的关键跃迁手段）以及 `stage_agent_rl.py` 中的多轮 Tool Use RL（重点关注 `<tool_response>` 观察 token 必须设 `mask=0` 不参与策略梯度）。
3. **第 4 周（防作弊与科学评测）**
   - 用 `eval_suite.py` 汇总全阶段得分，重点盯防三类异常：**格式奖励过高引发 Reward Hacking**、**无长度归一化导致错误长回复膨胀**（切 Dr. GRPO）、**组内方差归零**（切 DAPO 的 `clip_high=0.28` + `filter_groups`）。
