# 主動探測實驗：2026-11-29

目標：檢查具有記憶的導航策略，能否為取得遮擋後的資訊而付出側移成本，以及資訊獎勵是否改善這個取捨。

**已完成可執行的實驗原型與第一輪比較，尚未證明 RL 學會主動探測。** 請先讀 [RESULTS.md](RESULTS.md)。

## 工作目錄與分層

- Mac：`/Users/lintsaiying/Desktop/RPL/RPL_FP/active_probe`
- Ubuntu：`/home/r14922114/Desktop/isaacsim-workspace/active-probe-20261129`
- Docker：`/workspace/active-probe-20261129`，容器 `isaac-sim-gui`

本工作未改寫共用 `NavRL`；其程式在工作期間另有更新，兩個快照各自保存來源 SHA256。快照的 OmniDrones 以 symlink 引用共用依賴，故不是完全封存的獨立環境。不要把本快照整包覆蓋回共用 repo。

| 層次 | 入口 | 已驗證的範圍 |
|---|---|---|
| 固定高度速度控制 benchmark | `env.py`, `ppo.py`, `evaluate.py` | 三種 PPO、三個訓練 seeds、固定測試、反事實感測條件 |
| Isaac Sim 幾何檢查 | `isaac_scene_check.py` | 真實 PhysX 射線先碰貨架、側移後先碰目標；USD 場景 |
| NavRL 可見性快照 | `prepare_navrl.py`, `navrl_visibility.py` | 真實 actor TensorDict 過濾、短評估 |
| NavRL 最小物理場景 | `prepare_navrl.py --minimal` | 一架 Hummingbird、一個貨架、一個動態方塊、起終點、原 Lee controller |

**三方法的比較數據來自第一層，不能當作 Isaac Sim 或完整四旋翼的訓練成果。** 第二層的 DroneProxy 是顯示球體。第四層使用真實 NavRL 四旋翼，但只作短流程驗證，未做收斂或 GRU 的物理環境比較。

## 場景與觀測定義

第一層使用公尺、秒，`dt=0.1`，最多 120 步，固定高度。起點 `(-2.2,0)`、終點 `(2.6,0)`，貨架矩形 `x=[-.35,.35], y=[.4,2.6]`。無人機以二維速度指令移動，速度上限每軸 1.2 m/s，含簡單一階速度滯後，非飛行動力學。碰撞使用 swept segment、半徑 .18 m 的無人機與半徑 .22 m 的動態目標；Isaac 的動態目標則為 .44 m 方塊，因此兩層幾何不是逐點等價。

障礙沿 y 方向正弦穿越，隨機化初始 phase、方向、頻率、振幅及 x 位置。未直接輸入 phase 或真實隱藏狀態。不是每個 episode 都有先看到再遮擋的序列；`reacquisitions` 記錄符合此條件的事件。

actor 有 26 維輸入：ego 位置、目標相對位置、速度、13 束靜態 LiDAR、當前可見旗標、可見目標相對位置與速度、目標距離及 episode 時間。目標感測範圍 5 m、水平 FOV 160°，用中心點射線判斷遮擋。隱藏目標的位置與速度全部清零。GRU 自己保留觀測歷史；reactive PPO 沒有歷史記憶。目標速度是理想量測，未模擬真實 tracker 誤差。

三個測試感測條件：

- `opaque`：實際貨架遮擋。
- `transparent`：只讓動態目標的感測射線忽略貨架，保留靜態 LiDAR 與碰撞幾何。
- `unhelpful`：額外限制，抵達 `x>=.55` 前無法看到目標，取消提早側移取得資訊的機會。

後兩者是對 opaque 訓練策略的測試時介入，具有 distribution shift。它們不能單獨證明學得的側移具有資訊目的。

## 訓練與評估

三方法：`reactive`、`gru`、`gru_info`。共同使用 PPO、64 步 rollout、128 個 vector envs、4 epochs、4 個 sequence minibatches、gamma=.99、GAE lambda=.95、lr=3e-4。GRU 使用連續序列 minibatch，episode boundary 清空 hidden state；time-limit 的 terminal observation bootstrap，碰撞與到達不 bootstrap。

每方法 seeds 0/1/2，各 **1,048,576 transitions**；共 9,437,184 transitions。運算使用容器的 PyTorch CPU 路徑，避免在小型 kinematic benchmark 上產生 GPU dispatch 負擔。Docker GPU 已確認可用，NavRL smoke 使用 CUDA。

共同任務 reward：`2*goal_progress - .025 - .002*action_squared + 12*success - 12*collision - 2*timeout`。資訊版本額外加入最高 .5 的重新取得可見量測 bonus，依離開可見狀態的時間加權，上限 2 秒、只在 crossing 前給予。這是 age-based proxy，**不是 entropy 或校準過的不確定度**；仍可能鼓勵不必要的重複觀測。

評估每個 controller、每個感測條件 128 episodes，eval seed=10000。所有方法使用完全相同的初始情境。三個訓練 seed 的測試情境重複使用，不能當作 384 個獨立場景。學習策略使用 deterministic `tanh(mean)`，訓練曲線則是 stochastic rollout；兩者不可直接比較。

規則基準：直接前進、依可見量測預測碰撞後等待、固定探頭 waypoint 加相同感測規則、不看目標的固定 waypoint、不看目標的遠路繞行。heuristic 的避障量只來自 `observe()` 的可見欄位。

輸出含每個 episode 的 success/collision/timeout、成功時耗時、首次可見時間、重新可見次數、路徑長、側向移動距離及探頭區域停留步數。`peek_steps` 只是位置代理，不能解讀為證實的探測行為。未看到目標的首次可見時間記為 12 秒（右設限）。推論延遲與不確定度校準尚未量測。

## 重跑小型比較

在 Ubuntu host 執行以下命令。預設會覆寫 `results` 下同名實驗；如要保留本次結果，先複製本專案到新目錄並在該目錄執行。

```bash
docker exec -it isaac-sim-gui bash
cd /workspace/active-probe-20261129
PYTHON_BIN=/isaac-sim/python.sh bash run_suite.sh
/isaac-sim/python.sh render_results.py
```

只重跑評估與輸出圖片影片：

```bash
cd /workspace/active-probe-20261129
/isaac-sim/python.sh evaluate.py --checkpoint results/*_s*/policy.pt --episodes 128 --out results/eval
/isaac-sim/python.sh render_results.py
```

本機需要 Python、torch、numpy、matplotlib、imageio-ffmpeg。測試：`python tests/test_protocol.py`。不需要安裝 Isaac 即可執行第一層。

## Isaac／NavRL 重現

在容器內執行：

```bash
cd /workspace/active-probe-20261129
/isaac-sim/python.sh isaac_scene_check.py
```

`results/isaac_scene/check.json` 保存實際射線結果，`scene.usda` 可在 Isaac Sim 開啟。建立新快照時使用新 target，腳本會拒絕覆寫既有快照：

```bash
/isaac-sim/python.sh prepare_navrl.py --minimal --target navrl_minimal_NEW/isaac-training
```

已建立的最小場景短評估：

```bash
cd /workspace/active-probe-20261129/navrl_minimal/isaac-training
PROBE_AUDIT_LOG=1 PYTHONPATH=third_party/OmniDrones \
/isaac-sim/python.sh training/scripts/eval.py \
  headless=True eval_zero_velocity=True max_frame_num=32 \
  env.num_envs=1 env.num_obstacles=1 env_dyn.num_obstacles=1 \
  algo.feature_extractor.dyn_obs_num=1 env.max_episode_length=64 \
  algo.training_frame_num=32 wm.enable=False wandb.mode=disabled record_eval_video=False
```

短 PPO 訓練指令（512 frames 只驗證流程，不代表學會）：

```bash
PYTHONPATH=third_party/OmniDrones /isaac-sim/python.sh training/scripts/train.py \
  headless=True max_frame_num=512 env.num_envs=1 env.num_obstacles=1 \
  env_dyn.num_obstacles=1 algo.feature_extractor.dyn_obs_num=1 \
  env.max_episode_length=120 algo.training_frame_num=32 wm.enable=False \
  wandb.mode=offline wandb.name=probe_minimal_smoke \
  eval_interval=10000 save_interval=8 record_eval_video=False
```

NavRL adapter 使用實際姿態、FOV、垂直視角及註冊靜態 mesh 的 Warp raycast，再選最近的可見目標，完整清零 hidden slots；原先 reward/collision 不使用 actor 過濾後的值。可見性 mask 另外留作 audit metadata，沒有修改既有網路輸入維度。尚未替 NavRL 的 actor 加入 GRU。

**整合其他貨架場景時，必須把那些貨架加入感測與可見性使用的 mesh；adapter 不會自動發現場景裡所有新增的獨立 prim。** 本次最小場景把貨架直接寫入 ground terrain mesh，因此實際的 LiDAR、Warp occlusion、PhysX collision 都有這個貨架。安全層與完整 warehouse 所有資訊路徑尚未完成稽核。

最小 NavRL 場景目前是固定 trajectory，尚未隨機化訓練/測試。地形有 .1 m 網格量化，也未重寫 NavRL 原始 reward 和 termination，不能與 kinematic benchmark 的分數直接比較。
