# 第一輪結果與研究判斷

日期：2026-11-29。這是可執行原型的第一輪實驗，不是完成的研究結論。

## 已跑完的比較

三個 PPO 版本，各三個 training seeds，每 seed 1,048,576 transitions。每個版本的每個 seed 都測試同一批 128 情境，各跑 opaque／transparent／unhelpful 三種感測條件。另有五種規則基準，共 **5,376 次完整測試 episode**。

### 遮擋條件下的學習策略

以下為三個訓練 seeds 的平均成功率 ± sample SD。使用 deterministic mean action，未挑最好 seed 或最好 checkpoint。

| 方法 | 成功率 |
|---|---:|
| PPO，目前觀測 | 16.1% ± 5.9% |
| PPO + GRU | 8.1% ± 6.3% |
| PPO + GRU + 資訊代理獎勵 | 33.9% ± 30.0% |

資訊版本變異很大，不能宣稱穩定優勢。三者都未達到足以分析成熟策略的表現。訓練探索不足、收斂程度、deterministic 與 stochastic 行為差異都需後續診斷；本輪無法把 GRU 的失敗歸因於記憶沒有價值。

### 場景驗收：資訊有沒有用？

| 規則方法 | Opaque 成功率 | 成功 episode 平均耗時 |
|---|---:|---:|
| 直接前進，不使用目標感測 | 70.3% | 3.90 s |
| 依目前可見目標預測碰撞並等待 | 96.9% | 4.25 s |
| 固定側移探頭，再依可見資訊等待／通過 | 100.0% | 5.87 s |
| 相同固定 waypoint，但不使用目標感測 | 61.7% | 5.00 s |
| 不看目標，直接繞遠路 | 94.5% | 5.70 s |

固定探頭結合可見量測比只走 waypoint 好。在取消提早看見機會的 unhelpful 條件，它從 100% 降到 76.6%，支持「提前取得資訊在這個規則控制器下有用」。但這包含指定視點和 TTC 等待規則，不是學習結果，也不證明側移是唯一方式。

更重要的是，只依目前可見量測就已有 96.9%，且比固定探頭快約 1.6 秒。**第一版場景能展示資訊有用，尚未讓主動側移成為有競爭力的必要選擇。** 若直接訓練大模型，可能只學到等一下或繞遠路。

## 反事實測試的解讀

透明條件中，三種學習方法平均成功率為 10.7%、4.4%、35.4%；unhelpful 為 .5%、15.4%、21.1%。介入有分布差異，policy 尚未收斂，不能拿這些反直覺數字當作 active perception 已成立或不成立的證據。

資訊版本在 opaque／transparent 的平均 `peek_steps` 為 20.66／19.40，差距很小，且單純位置代理無法分辨避障和探測。沒有足夠證據說它在「不用看」時停止探頭。

## Isaac Sim 與 NavRL 證據

- 真實 PhysX 射線：位置 `(-1,0,1)` 先打到 `/World/Shelf`；側移至 `(-1,-2,1)` 後先打到 `/World/MovingObstacle`。保存 JSON 與 USD。
- 獨立 NavRL 可見性快照完成短評估，程序 exit code 0。
- 獨立 NavRL 最小物理場景完成短評估，使用一架 Hummingbird 與原 Lee controller，程序 exit code 0。
- 最小 NavRL 場景另完成 512 frames、16 次 PPO update，保存 checkpoint；最後 actor/critic loss 為 -0.02838／0.00317，程序 exit code 0。這只驗證訓練路徑，未驗證任務學會。
- 實際 actor audit：起點 `(-2.2,0,1)`、目標 `(1,1.5,1)` 被 ground mesh 中的貨架遮擋，十維 dynamic actor slot 全為零；不是只做離線示意。
- 五個 protocol tests 檢查幾何、隱藏資訊反事實、透明條件碰撞不變、隱藏碰撞仍成立，以及 NavRL 可見性先於 nearest-K／隱藏欄位完整清零。

## 可交付物

- `results/eval/episodes.csv`：逐 episode 指標。
- `results/eval/summary.csv`：各 controller／感測條件結果。
- `results/eval/aggregate.csv`：三個訓練 seed 的平均與 SD。
- `results/eval/*_traces.json`：所有測試軌跡，可重查失敗原因。
- `results/*_s*/policy.pt`：九個策略 checkpoint。
- `results/figures/success_comparison.png`、`training_curves.png`。
- `results/figures/comparison_episode0.mp4`：固定 episode 0、training seed 0，沒有按結果挑影片。
- `results/isaac_scene/check.json`、`scene.usda`：實際幾何檢查。

## 下一個有價值的實驗

優先調整「資訊值得主動取得」的場景，再增加訓練預算：

1. 在固定動作重放下量測最後可見時刻到交會的時間與最短煞停時間，確認危險來自過晚觀測。
2. 增加交會風險、限制免費遠路或給合理時間成本，使「等到障礙自己出現」不總能快速安全通過。每次改場景都重新比較規則基準。
3. 要求「感測探頭相較無探頭的安全／時間取捨」有可量測改善；保留可能永遠不值得探測的情境作對照。
4. 用同一測試集評估 stochastic 與 deterministic 策略，先釐清 PPO 表現低的原因，再增加預算或加入 curriculum。
5. 穩定後把 GRU 與資訊獎勵接入最小 NavRL 物理環境，再談 world model 與三維飛行。

建議 RQ：**遮擋多久、障礙多快、取得新視角要花多少時間時，主動重新觀測才比等待或保守繞行更划算？RL 能否學出這個取捨？**

這讓研究有明確、可能得到負面結果的判準，也能利用本輪發現，避免把側移影片誤認為主動探測的證明。
