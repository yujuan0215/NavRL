# RQ1 S1 checkpoints（2026-12-21）

場景 S1（`warehouse_single`），Isaac Sim 5.1。訓練：`integrate/rq1-shared-v1` 的 `research/rq1_active_obs/isaac_train/train_s1.py`。
每個 run 都是 N = 512、1600 次迭代、可轉頭（rq1_yaw：yaw 上限 0.3 rad，head_unlock (100, 200)）、隨機起點 + 逾時懲罰 −10（rq1_train rstp）。
「種子」指訓練用的隨機種子。

- **檔案內容**：只有 `state`、`cfg`、`obs_dim`（133）、`act_dim`（4）、`cond`，沒有 optimizer 等訓練狀態，所以沒有另存精簡版。每個檔 1.99 MB，496,137 個參數。
- **評估 summary**：每個 .pt 都附上原本的評估 summary。
  - `*_eval_summary.json`：`eval_s1.py`，200 個 held-out 評估種子（含 no_look）和 12 個共同評估種子，不加安全濾波器。
  - `*_fs_eval_summary.json`：同上，評估時加完整安全濾波器。
  - `*_shared_summary.json` / `*_fs_shared_summary.json`：共用 mission runner，12 個種子，不加 / 加濾波器。
  - 7.17、7.18.2 的模型訓練時就開濾波器，它們的 `_eval` / `_shared` 本身就是加濾波器的結果。
- **held-out 成功率**：200 個 held-out 評估種子（20000–20199），從 B01 出發，條件 normal。

| 檔案 | RESULTS 章節 | 高度 | 種子 | 訓練設定 | held-out 成功率：不加 / 加濾波器 | 共用 runner（12） | 訓練 commit | 來源路徑 | sha256 |
|---|---|---|---|---|---|---|---|---|---|
| `7.19.1_h044_seed0.pt` | 7.19.1 | h044 | 0 | final setting (rstp, no filter in training), 1600 it | 100.0% / 100.0% | 12/12 / 12/12 | `7dea4ff3c05d1f4bf3d061c3845e829893275018`（research_dirty 0） | `research/rq1_active_obs/isaac_train/runs_final/s1_yaw_h044_rstp_s0/s1_yaw_h044_rstp_s0/policy.pt` | `bb44342fe10df3c908a4ccb5dcb0b37058620b4b57a522b78e20bd808a42704c` |
| `7.19.1_h044_seed1.pt` | 7.19.1 | h044 | 1 | final setting (rstp, no filter in training), 1600 it | 100.0% / 100.0% | 12/12 / 12/12 | `7dea4ff3c05d1f4bf3d061c3845e829893275018`（research_dirty 0） | `research/rq1_active_obs/isaac_train/runs_final/s1_yaw_h044_rstp_s1/s1_yaw_h044_rstp_s1/policy.pt` | `6646a226266bd7428aa772bd4c26f635394ff6d92684e021237d78d5a51611ed` |
| `7.19.1_h044_seed2.pt` | 7.19.1 | h044 | 2 | final setting (rstp, no filter in training), 1600 it | 100.0% / 100.0% | 12/12 / 12/12 | `7dea4ff3c05d1f4bf3d061c3845e829893275018`（research_dirty 0） | `research/rq1_active_obs/isaac_train/runs_final/s1_yaw_h044_rstp_s2/s1_yaw_h044_rstp_s2/policy.pt` | `6b2852c225ac32b98d501e350509530ff160417669e1a01ba6ddacd9f67f8969` |
| `7.18.4_h240_seed0.pt` | 7.18.4 | h240 | 0 | rstp, no safety filter in training, 1600 it | 92.0% / 94.5% | 11/12 / 11/12 | `e4ecae8d400ae5a76c377145dceb6212a9492b72`（research_dirty 0） | `research/rq1_active_obs/isaac_train/runs_best/s1_yaw_h240_rstp_nofilter_s0/s1_yaw_h240_rstp_s0/policy.pt` | `08deedc953f8ce952838de74033ededfe79b6003059a6b019502be2e796af142` |
| `7.18.4_h240_seed1.pt` | 7.18.4 | h240 | 1 | rstp, no safety filter in training, 1600 it | 91.0% / 91.0% | 12/12 / 12/12 | `e4ecae8d400ae5a76c377145dceb6212a9492b72`（research_dirty 0） | `research/rq1_active_obs/isaac_train/runs_best/s1_yaw_h240_rstp_nofilter_s1/s1_yaw_h240_rstp_s1/policy.pt` | `e6ed56fed6632497005bc18223484f447936e7c87a59c672d9dcc024214224f6` |
| `7.18.4_h240_seed2.pt` | 7.18.4 | h240 | 2 | rstp, no safety filter in training, 1600 it | 92.5% / 96.5% | 12/12 / 12/12 | `e4ecae8d400ae5a76c377145dceb6212a9492b72`（research_dirty 0） | `research/rq1_active_obs/isaac_train/runs_best/s1_yaw_h240_rstp_nofilter_s2/s1_yaw_h240_rstp_s2/policy.pt` | `d57fb5b69361ff7ed9a0fbdac51d709ce5f5a88e8af4a4e51ae5616d8c7a1f49` |
| `7.17_h240_seed0.pt` | 7.17 | h240 | 0 | rstp + full safety filter in training and evaluation, 1600 it | — / 95.5%（訓練時就開濾波器） | 12/12（加濾波器） | `cef8416d8a6f4badc35099b85e431297f70d0e8a`（research_dirty 0） | `research/rq1_active_obs/isaac_train/runs_best/s1_yaw_h240_rstp_safe_s0/s1_yaw_h240_rstp_safe_s0/policy.pt` | `26992d8d7332c1a70cd3e9f9bcd164bda61dec3d6501035f06a8d11290aba6bc` |
| `7.18.2_h100_seed0.pt` | 7.18.2 | h100 | 0 | rstp + full safety filter in training and evaluation, 1600 it | — / 100.0%（訓練時就開濾波器） | 12/12（加濾波器） | `e4ecae8d400ae5a76c377145dceb6212a9492b72`（research_dirty 0） | `research/rq1_active_obs/isaac_train/runs_best/s1_yaw_h100_rstp_safe_s0/s1_yaw_h100_rstp_safe_s0/policy.pt` | `1e43c650a58d12e25b0d610648c43f4c9aa0bb9ae4d606940b397d450286fa4c` |
| `7.18.2_h100_seed2.pt` | 7.18.2 | h100 | 2 | rstp + full safety filter in training and evaluation, 1600 it | — / 100.0%（訓練時就開濾波器） | 12/12（加濾波器） | `e4ecae8d400ae5a76c377145dceb6212a9492b72`（research_dirty 0） | `research/rq1_active_obs/isaac_train/runs_best/s1_yaw_h100_rstp_safe_s2/s1_yaw_h100_rstp_safe_s2/policy.pt` | `8bb6a080d6f87eff91be86f683798e362723e8d3df89c856211808a2f00e6d61` |

來源路徑相對於 `integrate/rq1-shared-v1` 的 worktree（伺服器上是 `/home/rpl_guest/yujuan/wt/rq1-integ`）。`runs_*` 目錄不在 git 裡。

## 載入方式
用 `integrate/rq1-shared-v1` 的 `research/rq1_active_obs/isaac_train/run_s1_shared.py`，以共用 mission runner 評估。
它在 Isaac 容器裡執行，透過 `isaac_train/run_train.sh` 啟動，這個腳本會 stage 程式並掛載 checkpoint：

```bash
cd research/rq1_active_obs/isaac_train
export RQ1_STAGE=<一個暫存目錄>
export RQ1_INPUTS=<放 .pt 的目錄>     # 唯讀掛載到容器的 /inputs
export RQ1_OUT_ROOT=<輸出目錄>
bash run_train.sh <輸出名稱> run_s1_shared.py eval --checkpoint /inputs/7.18.4_h240_seed0.pt              # 不加濾波器
bash run_train.sh <輸出名稱> run_s1_shared.py eval --checkpoint /inputs/7.18.4_h240_seed0.pt --full-safety  # 加濾波器
```

- 方塊高度（h044 / h100 / h240）由 checkpoint 的 `cfg.obsheight` 決定，runner 會換成對應的方塊。
- 要評估 200 個 held-out 種子（含 no_look）：`run_train.sh <名稱> eval_s1.py eval --checkpoint /inputs/<檔案> --seeds shared,heldout --no-look-too [--full-safety]`。
- 在 Python 裡直接載入：`s1_adapter.load_policy(path, device)`（`isaac_train/s1_adapter.py`，`strict=True`）。
  - 它在 `s1_adapter.py` 旁邊找 `train.py`，也就是 run_train.sh stage 之後的配置：`isaac_train/*.py` + `rq1_active_obs/train.py` + `isaac_bridge/rq1_adapter.py` 放在同一個目錄，再加上共用的 `benchmark/`（`sensor.py`）。
  - 9 個檔案都用這個方式在主機上 strict 載入成功（2026-12-21）。
