# NavRL Ubuntu 24.04 / Isaac Sim 5.1 交接說明

更新日期：2026-11-17（Docker GPU／掛載驗證更新）

## 目的與範圍

這份文件讓組員在另一台 Ubuntu 電腦重建目前的 Isaac Sim + Isaac Lab 執行環境。已驗證組態為 Isaac Sim 5.1.0、Isaac Lab v2.3.2、Python 3.11；套件版本依 2026-11-17 的 runtime snapshot 記錄。Host workspace 為 `$HOME/Desktop/isaacsim-workspace`，容器內固定掛載為 `/workspace`。完整相容性檔案在 [`package-compat/isaacsim-5.1/`](package-compat/isaacsim-5.1/)。

目前 NavRL 根目錄的工作樹包含 PPO、評估、地形診斷和推力實驗，不要把那批混合差異直接推上 GitHub。本交接包的 overlay 是從 `main` 原始基線獨立製作，只包含套件／API 相容修改，保留基線的訓練參數。

## 已確認的版本指紋

| 項目 | 目前記錄 | 來源／備註 |
|---|---|---|
| Host OS | Ubuntu 24.04 | 本機工作環境 |
| Isaac Sim | 5.1.0 | `/isaac-sim/python.sh` 與 Python 3.11 Kit stack trace |
| Docker image | `isaac-sim-5.1-omnidrones:gui-navrl` | 由既有 `isaac-sim-gui` 容器 commit 保存套件環境；本機 image tag，不會因 GitHub clone 自動取得 |
| 成功驗證容器 | `isaac-sim-gui-desktop4` | 使用 `--gpus all`、`--group-add 2000`，掛載 `$HOME/Desktop/isaacsim-workspace:/workspace` |
| Workspace 群組 | GID `2000` (`isaac-workspace`) | Host 目錄群組可寫；容器使用 supplementary group 2000，已驗證雙向檔案存取 |
| Python | 3.11 | `/isaac-sim/kit/python/lib/python3.11` |
| Isaac Lab | v2.3.2，commit `37ddf626871758333d6ed89cf64ad702aef127d0` | 外部掛載的 `/workspace/IsaacLab`，`VERSION=2.3.2` |
| Isaac Lab extension | 0.54.2 | Extension `package.version`，與 `VERSION` 標籤不同用途 |
| PyTorch | 2.7.0+cu128 | Isaac Sim Python 執行環境 |
| TorchRL / TensorDict | 0.10.0 / 0.10.0 | W&B runtime snapshot |
| NumPy | 1.26.0 | W&B runtime snapshot；不是舊 `setup.sh` pin 的 1.26.4 |
| W&B | 0.31.0 | W&B runtime snapshot |
| MoviePy / imageio-ffmpeg | 2.2.1 / 0.8.1 | 容器 runtime；舊 `setup.sh` 則 pin MoviePy 1.0.3 / imageio-ffmpeg 0.4.9 |
| NavRL baseline commit | `795618e27cb7ca00fe539172fe382323236272b2` | overlay 的基準版本 |

完整記錄見 [`package-compat/isaacsim-5.1/runtime-versions.txt`](package-compat/isaacsim-5.1/runtime-versions.txt) 和 `requirements-observed-2026-11-17.txt`。後者是稽核快照，不可直接整份 pip 安裝，尤其不要用它覆蓋 Isaac Sim 內建 PyTorch/CUDA。

## 舊安裝文件和目前容器路徑的差異

Repo 原始 [`isaac-training/setup.sh`](isaac-training/setup.sh) / README 是為 Isaac Sim 2023.1.0-hotfix.1、Conda Python 3.10、舊 Orbit API 編寫，並固定 NumPy 1.26.4、MoviePy 1.0.3、imageio-ffmpeg 0.4.9、`pydantic<2`。目前測試則透過 Docker 內的 `/isaac-sim/python.sh`、Python 3.11、Isaac Lab v2.3.2 執行。這兩條安裝路徑不同；重建本次測試時不要在 Isaac Sim 5.1 runtime 裡直接照舊 `setup.sh` 建立另一套 Conda/PyTorch 組合。

Isaac Sim 5.1.0 官方文件目前標示該版已停止支援；這裡仍固定使用 5.1.0 是為了重現現有 NavRL/Isaac Lab 相容層。不要自行改成其他 Isaac Sim 版號，除非同步更新並重新驗證相容修改。

NVIDIA Isaac Sim 官方 5.1 container guide 使用 `nvcr.io/nvidia/isaac-sim:5.1.0`，並要求 Linux Docker、NVIDIA Container Toolkit 及 GPU passthrough。Isaac Lab v2.3 系列對應 Isaac Sim 5.1；我們目前把 source 固定在 v2.3.2。

## 新電腦安裝流程

### 1. Host Ubuntu 與 NVIDIA Docker

1. 安裝支援這張 GPU 的 NVIDIA Linux driver，重開機後確認 `nvidia-smi`。Isaac Sim 5.1 官方需求頁列 Ubuntu 22.04/24.04、建議至少 32 GB RAM 和 16 GB VRAM；實際需求依顯示模式和環境數量增加。
2. 安裝 Docker Engine 和 NVIDIA Container Toolkit，設定 Docker runtime：

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker run --rm --gpus all ubuntu nvidia-smi
```

3. 拉取固定的基底 image：

```bash
docker pull nvcr.io/nvidia/isaac-sim:5.1.0
```

第一次執行需接受 NVIDIA EULA。參考 NVIDIA 官方 [Isaac Sim 5.1 Container Installation](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_container.html) 和 [System Requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)。

### 2. 取得固定 source

在 Host 上建立共用工作目錄並取得專案：

```bash
mkdir -p "$HOME/Desktop/isaacsim-workspace"
cd "$HOME/Desktop/isaacsim-workspace"
git clone https://github.com/yujuan0215/NavRL.git NavRL
git clone --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git IsaacLab
```

套用並推送相容分支後，NavRL checkout 到該分支：

```bash
cd "$HOME/Desktop/isaacsim-workspace/NavRL"
git fetch origin
git switch --track origin/compat/isaacsim-5.1
cd ..
```

進入 Isaac Lab source 後記錄 commit；重現目前工作區時應為 `37ddf626871758333d6ed89cf64ad702aef127d0`：

```bash
cd IsaacLab
git rev-parse HEAD
cat VERSION
```

### 3. 使用已驗證的 Docker image 並掛載 source

目前成功執行的 image `isaac-sim-5.1-omnidrones:gui-navrl` 是從本機既有容器保存的 image，包含該容器安裝的 Python 套件；它不會隨 GitHub repository 自動傳送。若組員需要完全相同的套件環境，先在目前電腦匯出 image，再把 tar 檔傳給組員：

```bash
sudo docker save isaac-sim-5.1-omnidrones:gui-navrl -o "$HOME/isaac-sim-5.1-omnidrones-gui-navrl.tar"
sha256sum "$HOME/isaac-sim-5.1-omnidrones-gui-navrl.tar"
```

組員收到檔案後載入：

```bash
sudo docker load -i "$HOME/isaac-sim-5.1-omnidrones-gui-navrl.tar"
```

若選擇從官方基底重新安裝，需另外重建容器套件環境；runtime snapshot 僅供盤點，不可整份 `pip install -r`，尤其不要覆蓋 Isaac Sim 內建 PyTorch/CUDA。

以下建立的容器保留目前驗證過的 GPU、GUI 與 workspace mount 設定。workspace 群組使用目錄自身的 Host GID，讓不同電腦可使用各自的群組編號：

```bash
cd "$HOME/Desktop/isaacsim-workspace"
WORKSPACE_GID="$(stat -c '%g' "$PWD")"
sudo docker create -it --name isaac-sim-gui \
  --gpus all --user isaac-sim --group-add "$WORKSPACE_GID" \
  --network host --shm-size=64m \
  -e DISPLAY=:1 -e XAUTHORITY=/tmp/.Xauthority \
  -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json \
  -e OMNI_SERVER=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1 \
  -e MIN_DRIVER_VERSION=570.169 \
  -v "$PWD:/workspace" \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v /tmp/isaac-sim.xauth:/tmp/.Xauthority:ro \
  --entrypoint /bin/bash \
  isaac-sim-5.1-omnidrones:gui-navrl
sudo docker start -ai isaac-sim-gui
```

新主機需先確認 `nvidia-smi` 正常、Docker 支援 `--gpus all`，且 X11/Xauthority 路徑符合該主機。批次 headless 執行可移除 GUI mount 和相關環境變數。

### 4. 安裝 Isaac Lab source extensions

在 container 內：

```bash
cd /workspace/IsaacLab
ln -sfn /isaac-sim _isaac_sim
./isaaclab.sh --install
```

`isaaclab.sh` 是 `/workspace/IsaacLab` 裡的腳本；`/isaac-sim` 是 Isaac Sim container 內的執行環境。安裝後檢查核心 import 和版本：

```bash
/isaac-sim/python.sh -c 'import torch, torchrl, tensordict, isaaclab; print(torch.__version__, torchrl.__version__, tensordict.__version__)'
/isaac-sim/python.sh -m pip freeze > /workspace/NavRL/runtime-pip-freeze.txt
```

### 5. 套用純相容 overlay

請在**乾淨的 NavRL checkout 或獨立 Git worktree**執行，避免覆蓋目前工作樹的 PPO/訓練實驗：

```bash
cd /workspace/NavRL
cp -a package-compat/isaacsim-5.1/overlay/. /workspace/NavRL/
```

overlay 保留訓練設定預設值。`train.yaml` 不在 overlay 內；基線 PPO 數值維持 learning rate `5e-4`、rollout frame `32`、epoch `4`、minibatch `16`，環境預設 `2` 架 drone、350 靜態障礙、80 動態障礙。

## 相容性變更清單

- Orbit imports 改用 Isaac Lab (`isaaclab.sim/assets/terrains/sensors`)；舊 `range` 障礙高度採自訂 generator，保留基線的 `(1.0, 1.5, 2.0, 4.0, 6.0)` 高度區間與 `(0.1, 0.15, 0.20, 0.55)` 權重。
- Isaac Sim 5.1 views 使用新 base-class `initialize` / SimulationManager API，並更新 pose API 參數。
- `omni.isaac.debug_draw` 改成 `isaacsim.util.debug_draw`。
- Python 3.11 dataclass mutable defaults 改成 `field(default_factory=...)`。
- `tensordict.nn.make_functional` 改用 `torch.func.functional_call`。
- W&B 0.31 使用 `wandb.sdk.lib.runid.generate_id`，OmegaConf config 先轉為一般 Python dict。
- 容器沒有 Nucleus ground USD 和 debug marker USD；overlay 使用 TerrainImporter 的地面，關閉只影響 marker 的 `debug_vis`。

主要入口檔案位於 overlay 的 repository-relative 路徑：[`train.py`](package-compat/isaacsim-5.1/overlay/isaac-training/training/scripts/train.py)、[`eval.py`](package-compat/isaacsim-5.1/overlay/isaac-training/training/scripts/eval.py)、[`multirotor.py`](package-compat/isaacsim-5.1/overlay/isaac-training/third_party/OmniDrones/omni_drones/robots/drone/multirotor.py)。前兩者只包含 W&B 0.31 API/config 序列化相容變更；`multirotor.py` 只遷移 TensorDict functional API。這些檔案不修改 PPO 訓練超參數或 hover/thrust 實驗。

## 本次不放入 package-only overlay 的修改

PPO 更新／log-prob 修正、額外 checkpoint / zero-velocity flags、攝影機跟隨、debug hover trace、獨立評估重置、影片輸出 gate、根部 thrust/torque 實驗、W&B 路徑整理、任何 smoke-test frame/interval override，都不在 overlay 內。原始 `train.yaml` 和 PPO 設定保留不動。


