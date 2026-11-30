# 交會口主動觀測 v2：較寬的情境與保留測試

2D 篩選器**執行時**讀取 5060 主機 `/home/r14922114/Desktop/isaacsim-workspace/shared-scene-settings-20261129/warehouse/layout.py`（Docker `/workspace/shared-scene-settings-20261129/warehouse/layout.py`），使用其中四個貨架、無人機半徑與移動物體尺寸。可見性射線、碰撞與感測介入在 `env.py`；沒有修改共享 NavRL。`physics_env.py` 與 `run_physics_transfer.py` 是獨立 Isaac Sim 物理驗證；兩者成績要分開看。

相較 v1，此版在**訓練前**固定：高／低風險公開提示（物體出現機率 .70／.02，各占一半）、南北兩種來車方向、速度 .7–1.3 m/s、交會時間 2.7–3.8 s、整體約 64% 無障礙情境，以及貨架開口 x 位移 ±.1 m、橫向位置 ±.05 m。訓練仍在每 episode 重抽。actor 知道風險提示、預期來車方向及靜態開口尺寸，不知道物體是否存在、確切速度、交會時間或遮擋後真值。視野 90°、感測 4 m，速度命令與 yaw 分開控制。沒有「看見」獎勵；yaw 動作有成本。

保留測試的 CPU scenario bank 由 `make_bank(n, seed=20000, split)` 生成，所有方法與規則策略逐 episode 相同：

- `test`：和訓練相同的分布，但亂數情境未見過。
- `timing_holdout`：交會時間集中在 3.25–3.75 s，速度擴至 .6–1.5 m/s。這是較危險的**分布重加權**，並非時間支撐區間外的外推。
- `geometry_holdout`：貨架開口 x 位移絕對值 .15–.35 m，與訓練的 ±.1 m 不重疊；橫向位移 ±.15 m。

研究控制：`forward`、預定側向 `scan`、相同轉頭但遮蔽掃描新增量測 `sham`、依公開高風險提示才掃描的 `conditional_scan` 和對應 sham、`slow`、`blind_wait`。這些都是人工規則，只用 actor 可見資訊和公開提示。它們先確認觀測是否有價值，並提供保守等待的安全／時間對照。

學習方法：feedforward PPO、即時獎勵 GRPO、折扣回報 GR2PO，各 3 seeds。三者同 actor（12→128→128→2）、觀測、動作、獎勵、訓練步數；PPO 多一個 critic。每 seed 180 updates × 90 steps × 256 envs = 4,147,200 transitions。GR2PO 依 [原論文](https://arxiv.org/html/2609.19850v1)實作，非作者程式。

評估除三組情境，還測 `transparent`（只移除貨架對動態目標的遮擋）、`panoramic`（動態感測不受貨架/FOV 限制）、`no_early`、`no_side`、`fixed_yaw`；它們是對已訓練 policy 的介入，具有分布轉移。記錄每 episode 的成功、碰撞、逾時、時間、盲角前 yaw/掃描步數、首次看見時間及第一次減速時的距離。保留測試的成功率必須和 yaw 是否依公開風險而變一起看。

在 Docker 執行：

```bash
cd /workspace/junction-v2-20261130
/isaac-sim/python.sh test_protocol.py
/isaac-sim/python.sh run_rules.py
for method in ppo grpo gr2po; do
  for seed in 0 1 2; do
    /isaac-sim/python.sh train.py train --method "$method" --seed "$seed" --iters 180 --envs 256
    /isaac-sim/python.sh train.py eval --method "$method" --seed "$seed" --episodes 1024 --device cpu
  done
done
/isaac-sim/python.sh analyze.py
/isaac-sim/python.sh train_gate_context.py train --seed 0
/isaac-sim/python.sh train_gate_context.py eval --seed 0
/isaac-sim/python.sh run_calibrated_proxy.py
```

`train_gate_context.py` 用成對的掃描／不掃描任務回報訓練只有兩個 logit 的高層策略，低層控制器固定；部署只看公開風險提示。這與連續動作 PPO 分開，不能稱為端到端訓練。`train_gate.py` 是線上二元 PPO，`train_gate_paired.py` 是共享 MLP 的成對回報訓練，用作較大 gate 的失敗對照。三種 gate 均無看見獎勵。

`calibrate_hummingbird.py` 讀取 `/workspace/warehouse-probe-20261129` 凍結版本，用真實 Hummingbird／Lee 控制器測量外廓、停止距離與 yaw 延遲，輸出 `calibration.json`。`run_calibrated_proxy.py` 將這些值代入簡化 2D 動力模型；它仍不是物理模擬。`run_physics_transfer.py` 在 Isaac Sim 中用相同共用貨架座標、90° 感測器、Hummingbird／Lee 控制器及成對情境跑規則策略與實際載入的 context gate checkpoint；需先有 `/workspace/warehouse-probe-20261129` 凍結版本與 context gate checkpoint：

```bash
cd /workspace/junction-v2-20261130
/isaac-sim/python.sh calibrate_hummingbird.py
/isaac-sim/python.sh run_physics_transfer.py
```

成績及限制見 `RESULTS.md`。`results/analysis.json` 有完整 2D 統計；`physical_results/episodes.csv` 與每 episode JSON 有物理模擬資料。
