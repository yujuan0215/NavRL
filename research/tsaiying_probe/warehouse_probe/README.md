# 多貨架 NavRL 物理環境比較

本次比較使用 **Isaac Sim 5.1 + NavRL／OmniDrones 的 Hummingbird 四旋翼動力學與 Lee velocity controller**。不是前一次固定高度的 kinematic benchmark。

## 場景

- 4 排、每排 3 組，共 12 個實心貨架，尺寸 2.4 × 1.0 × 2.6 m。
- 兩條 x=-2／2 m 的橫向走道，與中央導航走道交會。
- 起點 (-6.5,0,1.2)、終點 (6.5,0,1.2)，相距 13 m。
- 5 個運動物體：兩個跨走道往返、一個中央走道迎面移動、兩個外側走道移動。物體為 .44 m 方塊，帶小幅垂直運動。
- 貨架在同一個 ground terrain mesh 裡，參與 PhysX 碰撞、LiDAR 和動態目標遮擋判定。貨架是幾何抽象，尚未建立真實空架、棧板或相機偵測模型。
- actor 的動態量測限制 4 m、水平 160° 與原垂直視角；對所有靜態 mesh raycast 後，先篩可見性，再選最近的目標。被遮擋的欄位全部清零。

動態障礙採指定運動軌跡，由 kinematic bodies 執行；不是各自學習或會互相讓路的 agent。目標速度是理想量測，沒有 tracker 噪音。貨架地形以 .1 m 網格量化。

## 控制器

| 名稱 | 決策方式 |
|---|---|
| Direct | 沿目標方向前進，忽略障礙量測 |
| Reactive DWA | DWA 式簡化速度採樣：從候選平面速度挑選進度較佳且預測風險較低的指令；使用當前可見動態量測及 LiDAR 點雲 |
| Slow DWA | 相同決策，候選速度降為 65%，檢查保守慢行的效果 |
| Fixed peek + DWA | 人工指定交會口前的側移視點，再用同樣 DWA；不是自主學會探測 |
| NavRL pretrained PPO | 原 repository 的 `quick-demos/ckpts/navrl_checkpoint.pt`，嚴格匹配全部模型權重，不作倉儲微調 |
| NavRL finetuned PPO | 從同一 checkpoint 開始，在本場景微調 65,536 transitions、128 updates、seed 0 |

所有控制器都經同一 Lee 飛控轉成馬達命令，四旋翼由物理模擬推進；沒有用指定座標重放無人機軌跡。規則控制器使用 ego pose 和 actor 可見量測，不接收隱藏障礙真值。固定探頭另有人工設計的靜態地圖視點先驗。速度採樣預測使用簡化直線運動，未實作完整動態窗口的加速度可達性約束，因此不保證安全。本次沒有接入 ROS 部署或額外 safety shield。

規則控制器追蹤 1.2 m 高度；PPO 可輸出三維速度，z 在 .35–2.2 m 外會失敗。規則前進速度最高 1.1 m/s、PPO 每軸動作上限 1.2 m/s。因此這是控制器行為比較，不是嚴格相同策略類別／速度約束的資訊價值因果實驗。

## PPO 訓練

沿用 NavRL CNN＋動態特徵 MLP＋Beta actor，沒有增加 GRU 或 world model，也沒有資訊獎勵。

reward 為 `4*goal_progress - .005 - .01*(z-1.2)^2 + 20*success - 20*collision - 2*timeout`。到達會終止 episode；這也修正原始任務只有記錄 reach_goal、未因到達而終止的行為。

8 個四旋翼有獨立 collision groups，採 64-step rollout、4 epochs、4 minibatches，lr=1e-4。它們共享同一個外生障礙運動過程，因此訓練 experience 有相關性。訓練起點在中央走道上隨機化，評估起點固定；這是距離 curriculum，未隨機化地圖。

本次只跑一個微調 seed 和有限預算，不能宣稱策略已收斂。訓練所有 loss 檢查為有限數，最終 checkpoint 保存於 `results/finetuned_s0/policy.pt`。

## 評估與有效性

六個控制器各測同一批 12 個隨機運動情境，scenario seeds 10000–10011。相位、頻率不同，地圖、起終點固定。每次測試前重設四旋翼姿態、速度、障礙初始狀態；程式檢查起點，分析腳本再檢查各方法初始狀態配對。

成功：距離終點 < .4 m 且未碰撞。碰撞／安全失敗：四旋翼物理軌跡穿過膨脹 .20 m 的貨架／動態方塊幾何，或超出空間／高度界線。使用 swept segment，不依賴可見性；它是保守幾何安全判定，並非接觸感測器標註。逾時：1600 physics steps。實際 physics dt 從 Isaac runtime 讀取，本次約 1/62 s，不能把設定的 .016 當作精確 dt。

早期部分評估被配對檢查判定不合格：TorchRL wrapper 的 `.eval()` 沒有切換基底環境的隨機起點邏輯。這批已隔離到 `results/invalid_random_start_eval`，不納入比較或影片。修正後使用獨立 `warehouse_training` flag，並明確切換 base env eval。

## 檔案與重跑

- Mac：`/Users/lintsaiying/Desktop/RPL/RPL_FP/warehouse_probe`
- Ubuntu：`/home/r14922114/Desktop/isaacsim-workspace/warehouse-probe-20261129`
- Docker：`/workspace/warehouse-probe-20261129`

source scripts/config 在 `snapshot`，來源檔案雜湊在 `source_manifest.json`。沒有改寫共用 NavRL；OmniDrones/assets 依賴目前仍引用共用安裝。

在容器內，以新結果目錄／副本執行，避免覆寫本次結果：

```bash
cd /workspace/warehouse-probe-20261129
/isaac-sim/python.sh test_protocol.py
/isaac-sim/python.sh -u run_physics.py train --frames 65536 --envs 8 --seed 0
/isaac-sim/python.sh -u run_physics.py eval --episodes 12 --checkpoint results/finetuned_s0/policy.pt
/isaac-sim/python.sh analyze.py
```

原始每個 episode 的數據在 `results/eval_opaque/episodes.csv`；JSON 保存實際飛行軌跡、當時可見旗標、障礙真值與速度命令。影片固定使用 episode 0，不按成敗挑選；它是物理軌跡的俯視重繪，非 Isaac RGB 畫面。`isaac_warehouse.png` 才是實際 Isaac renderer 畫面。

圖示：藍色為無人機、灰色為貨架、綠色星星為終點；紅色實心方塊為看得見的物體，紅色虛線方塊為僅供觀眾理解的隱藏真值，綠色虛線連接可見量測。每格標示控制器、時間、高度與終止狀態；已終止的格子會停住。

這一輪回答「在更接近目標的多貨架物理場景，各控制器與 PPO 的導航表現如何」，尚不能證明主動探測的必要性。後續仍需同動作、不同資訊的對照及透明感測介入、多個訓練 seeds、未見地圖，才能區分探測、繞路與避障。
