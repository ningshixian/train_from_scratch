# Modern LLM Post-Training Lab

一个极简、纯 PyTorch 实现的现代大模型后训练实验沙盒（适配 Apple Silicon MPS / CUDA / CPU）：

- **现代架构 (`model.py`)**: Pre-RMSNorm + SwiGLU + GQA + QK-Norm + RoPE + Tied Embeddings + KV-Cache
- **对话与双模模板 (`tokenizer_chat.py`)**: ChatML + `<think>` / `<answer>` / `<tool_call>` + 精确的 Assistant-Only `loss_mask`
- **后训练核心损失 (`losses.py`)**:
  - SFT: Prompt-Masked Next-Token CE
  - 偏好对齐: DPO (含 label smoothing) & SimPO (无 Reference Model，节省 50% 内存)
  - 奖励建模: Bradley-Terry Pairwise Loss
  - 推理强化学习 (RLVR): GRPO / Dr. GRPO / DAPO / GSPO + Schulman `k3_kl`
- **端到端闭环 (`pipeline.py`)**: Pretrain -> Dual-Mode SFT -> SimPO/DPO -> GRPO/DAPO -> Cross-Stage Eval

## 快速运行 (macOS Apple Silicon + `uv`)

```bash
cd modern_posttrain_lab
uv sync
uv run python pipeline.py --device mps --pref_algo simpo --rl_variant dapo
```

## 切换后训练算法对比实验

```bash
# 对比 GRPO / Dr. GRPO / DAPO / GSPO
uv run python pipeline.py --rl_variant grpo
uv run python pipeline.py --rl_variant dr_grpo
uv run python pipeline.py --rl_variant dapo
uv run python pipeline.py --rl_variant gspo

# 对比 DPO vs SimPO
uv run python pipeline.py --pref_algo dpo
```
---
## **4 周落地实施计划**

| 阶段 | 时间 | 核心目标 | 依托项目 / 硬件 | 关键交付与验收指标 |
| --- | --- | --- | --- | --- |
| **第 1 阶段：最小闭环** | 第 1–2 天 | 用 `uv` 配通 PyTorch (MPS)，跑通现代架构 + 后训练全流程 | [modern_posttrain_lab/](file:///Users/ningshixian/Desktop/%E4%B8%8A%E5%8D%88-%E7%AE%97%E6%B3%95%E5%8E%9F%E7%90%86%E5%AD%A6%E4%B9%A0/train_from_zero/modern_posttrain_lab/pipeline.py)（本地 M5） | 跑通 `Base -> Dual-Mode SFT -> SimPO -> DAPO`，看懂 `loss_mask`、`response_mask` 与跨阶段准确率提升 |
| **第 2 阶段：算法深潜与消融** | 第 3–7 天 | 吃透纯 PyTorch 工业级后训练算法数学细节并做对比消融 | [train-llm-from-scratch✔/](file:///Users/ningshixian/Desktop/%E4%B8%8A%E5%8D%88-%E7%AE%97%E6%B3%95%E5%8E%9F%E7%90%86%E5%AD%A6%E4%B9%A0/train_from_zero/train-llm-from-scratch%E2%9C%94/POST_TRAINING.md)（本地） | 跑通全流程端到端测试，完成 **Full SFT vs LoRA**、**SimPO vs DPO/IPO/ORPO**、**PPO vs GRPO/Dr.GRPO/DAPO/GSPO** 消融 |
| **第 3 阶段：双语、蒸馏与 Agentic RL** | 第 2–3 周 | 切入真实中文/双语小模型、知识蒸馏、Tool Call 与多轮工具 RL | [minimind✔/](file:///Users/ningshixian/Desktop/%E4%B8%8A%E5%8D%88-%E7%AE%97%E6%B3%95%E5%8E%9F%E7%90%86%E5%AD%A6%E4%B9%A0/train_from_zero/minimind%E2%9C%94/README.md)（建议单卡 3090/4090 云服务器） | 跑通 64M Qwen3 对齐模型 Pretrain/SFT、Teacher->Student KL 蒸馏、`CISPO`/`GRPO` 及多轮 `Agentic RL` |
| **第 4 阶段：系统评测与工业收尾** | 第 4 周 | 建立规范评测体系，诊断 RL 训练健康度与推理部署 | `eval_post_training.py` + `SmolLM3` / `nanochat` 局部参考 | 输出跨阶段指标对比表，监控 **Pass@1 vs Pass@8**、**KL 散度**、**回复长度**与 **OpenAI API** 推理服务 |

## 每周关键动作与避坑要点

1. **第 1 周（先闭环，再消融）**

  - **Day 1–2**：先进入 [modern_posttrain_lab/](file:///Users/ningshixian/Desktop/%E4%B8%8A%E5%8D%88-%E7%AE%97%E6%B3%95%E5%8E%9F%E7%90%86%E5%AD%A6%E4%B9%A0/train_from_zero/modern_posttrain_lab/README.md) 执行 `uv sync && uv run python pipeline.py --device mps`，5 分钟内建立从 RoPE/GQA/QK-Norm 到 RLVR 的全局体感。
  - **Day 3–7**：在 [train-llm-from-scratch✔/](file:///Users/ningshixian/Desktop/%E4%B8%8A%E5%8D%88-%E7%AE%97%E6%B3%95%E5%8E%9F%E7%90%86%E5%AD%A6%E4%B9%A0/train_from_zero/train-llm-from-scratch%E2%9C%94/tests/test_pipeline_e2e.py) 上跑通 `E2E_DEVICE=mps pytest tests/test_pipeline_e2e.py -s -k "modern"`；优先用 **SimPO**（省去参考模型，节省 50% 内存）做偏好对齐；在 [scripts/train_grpo.py](file:///Users/ningshixian/Desktop/%E4%B8%8A%E5%8D%88-%E7%AE%97%E6%B3%95%E5%8E%9F%E7%90%86%E5%AD%A6%E4%B9%A0/train_from_zero/train-llm-from-scratch%E2%9C%94/scripts/train_grpo.py) 中开启**算术课程学习**（`--curriculum_iters`），避免小模型因初始准确率全为 0 导致组内梯度消失。

2. **第 2–3 周（工程化与能力跃迁）**

  - 迁移到 [minimind✔/](file:///Users/ningshixian/Desktop/%E4%B8%8A%E5%8D%88-%E7%AE%97%E6%B3%95%E5%8E%9F%E7%90%86%E5%AD%A6%E4%B9%A0/train_from_zero/minimind%E2%9C%94/README.md) 实战中文与工业工程技巧：重点精读 [train_distillation.py](file:///Users/ningshixian/Desktop/%E4%B8%8A%E5%8D%88-%E7%AE%97%E6%B3%95%E5%8E%9F%E7%90%86%E5%AD%A6%E4%B9%A0/train_from_zero/minimind%E2%9C%94/trainer/train_distillation.py)（小模型推理能力的关键跃迁手段）、[train_agent.py](file:///Users/ningshixian/Desktop/%E4%B8%8A%E5%8D%88-%E7%AE%97%E6%B3%95%E5%8E%9F%E7%90%86%E5%AD%A6%E4%B9%A0/train_from_zero/minimind%E2%9C%94/trainer/train_agent.py)（多轮 Tool Use RL）及 [rollout_engine.py](file:///Users/ningshixian/Desktop/%E4%B8%8A%E5%8D%88-%E7%AE%97%E6%B3%95%E5%8E%9F%E7%90%86%E5%AD%A6%E4%B9%A0/train_from_zero/minimind%E2%9C%94/trainer/rollout_engine.py)（训练/推理引擎解耦）。
  - 辅以 [SmolLM3](file:///Users/ningshixian/Desktop/%E4%B8%8A%E5%8D%88-%E7%AE%97%E6%B3%95%E5%8E%9F%E7%90%86%E5%AD%A6%E4%B9%A0/train_from_zero/SmolLM3/smollm/text/README.md) 的 `/think` `/no_think` 数据组织方式与 [nanochat](file:///Users/ningshixian/Desktop/%E4%B8%8A%E5%8D%88-%E7%AE%97%E6%B3%95%E5%8E%9F%E7%90%86%E5%AD%A6%E4%B9%A0/train_from_zero/nanochat/scripts/chat_rl.py) 的 Muon 优化器思路。

3. **第 4 周（防作弊与科学评测）**

  - 用 [eval_post_training.py](file:///Users/ningshixian/Desktop/%E4%B8%8A%E5%8D%88-%E7%AE%97%E6%B3%95%E5%8E%9F%E7%90%86%E5%AD%A6%E4%B9%A0/train_from_zero/train-llm-from-scratch%E2%9C%94/scripts/eval_post_training.py) 汇总全阶段得分，重点盯防三类异常：**格式奖励过高引发 Reward Hacking**、**无长度归一化导致错误长回复膨胀**（切 Dr. GRPO）、**组内方差归零**（切 DAPO 的 `clip_high=0.28` + `filter_groups`）。