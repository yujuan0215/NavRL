# 主動觀測交會口篩選實驗（2026-11-30）

這是可重現的 **2D kinematic 篩選實驗**，用來檢驗「提早看」是否能改變通過交會口的決策。它在執行時直接讀取指定的共用場景設定：

`/home/r14922114/Desktop/isaacsim-workspace/shared-scene-settings-20261129/warehouse/layout.py`

Docker 對應路徑是 `/workspace/shared-scene-settings-20261129/warehouse/layout.py`。程式找不到它會直接報錯。使用其中 x=-4、0 m 與 y=±1.3 m 的 **四個原有貨架**、`DRONE_RADIUS=.20`、`OBSTACLE_WIDTH=.44`；其 SHA-256 寫在結果中。這裡的起終點是共用地圖中央走道的一小段 x=-4.4→-.5 m，交會口 x=-2 m；並非共用多貨架實驗的 13 m 完整任務。

無人機沿中央走道行進，速度上限 1.2 m/s，加速度上限 .5 m/s²，速度和相機 yaw 分開控制。每步 .1 s、最多 80 步。相機水平 FOV 90°、距離 4 m，目標被貨架擋住時，位置和速度在 actor 輸入全部清零。另一個物體沿 x=-2 m 走道由北向南移動，分四類相位：相遇衝突、較晚穿越、已通過、不穿越；各類起始 y 有 ±.25 m 擾動。物體軌跡在 reset 時決定，不依照無人機行為生成。

四貨架用共用 `layout.py` 的實際矩形做 line-of-sight；碰撞用連續相對運動與半徑膨脹判定。無人機固定在 y=0，沒有 3D 飛控、貨架實體碰撞、感測雜訊或影像模型。這個幾何和運動模型不能當作 Isaac Sim 物理驗證。

## 規則對照

`forward` 只朝前看；`scan` 在路口前執行預定向側面轉頭，觀測後用碰撞時間判斷通行或煞車；`sham` 執行**相同的預定轉頭**，但遮掉轉頭時新增的觀測；`slow` 是保守慢行；`blind_wait` 固定先等 2 秒。五種規則使用相同的 256 個評估情境。`scan` 是人工設計的資訊策略，並非 RL 自發學成。

## 學習對照

三方法使用相同 9 維 actor 觀測、連續 `(forward_speed, yaw_rate)` 動作、任務獎勵、128×128 MLP、每步環境、256 個平行環境、80 步 rollout、100 updates（每 seed 2,048,000 transitions）、4 epochs、2048 minibatch、lr=3e-4、3 個 seeds。獎勵是 `2*forward_progress-.025-.005*yaw_action²+10*success-10*collision-2*timeout`，沒有額外「看見」獎勵。

- PPO：actor + learned critic，GAE λ=.95，γ=.99。
- GRPO：無 critic，同時間步的平行環境即時獎勵標準化。
- GR2PO：無 critic，先算 episode-boundary 截斷的折扣回報，再同時間步跨環境標準化；標準化 advantage 截到 ±5，policy ratio 截到 1±.2。這是依 [Wang et al. 的 GR2PO 論文](https://arxiv.org/html/2609.19850v1) 公式 3–8 所寫的獨立實作，不是作者發布的程式或超參數複製。論文的 `G_{T-1}=0` 與其遞迴式在最後一步有記號歧義；此處採用「rollout **之後** 的 tail=0」，保留最後一步獎勵。

評估每方法每 seed 256 個配對情境，含正常遮擋 (`opaque`)、感測穿透貨架 (`transparent`)、禁止提早看 (`no_early`)、只遮掉側看觀測 (`no_side`)、鎖定 yaw (`fixed_yaw`)，以及更寬的障礙起始時間擾動 (`stress_timing`，±.75 m 而非訓練的 ±.25 m)。後五項是對已訓練策略的介入或分布轉移，不能單獨證實「主動觀測」。分析應同時看任務成功、碰撞、耗時及盲角前 yaw。尤其要排除策略只是依固定時間表盲目等待。

## 執行（5060 Docker）

```bash
cd /workspace/junction-probe-20261130
/isaac-sim/python.sh test_protocol.py
/isaac-sim/python.sh run_rules.py
for method in ppo grpo gr2po; do
  for seed in 0 1 2; do
    /isaac-sim/python.sh train.py train --method "$method" --seed "$seed" --iters 100 --envs 256
    /isaac-sim/python.sh train.py eval --method "$method" --seed "$seed" --episodes 256 --device cpu
  done
done
/isaac-sim/python.sh analyze.py
```

結果在 `results/`，包含每 episode CSV、三方法的 checkpoints 與訓練記錄。這是**先驗證資訊價值，再比較學習演算法**的第一輪。情境只含一個交會口及預定四類相位，因此結果不能直接外推到多貨架、隨機地圖或真實四旋翼。
