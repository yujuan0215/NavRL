"""Generate the Chinese pilot report only from verified completed results."""
import csv
import json
from pathlib import Path

root=Path(__file__).resolve().parent
results=root/'results'
verification=json.loads((results/'verification.json').read_text())
assert verification['passed'] and verification['episodes']==72
summary=list(csv.DictReader((results/'summary.csv').open()))
episodes=list(csv.DictReader((results/'eval_opaque/episodes.csv').open()))
labels={'direct':'直接前進','reactive_dwa':'反應式速度規劃','slow_dwa':'保守慢行速度規劃',
        'peek_dwa':'固定探頭＋速度規劃','ppo_pretrained':'NavRL 預訓練 PPO','ppo_finetuned':'NavRL 倉儲微調 PPO'}
lines=['# 多貨架物理環境：第一輪控制器比較','',
       '使用 Isaac Sim／NavRL Hummingbird 的真實四旋翼動力學與 Lee 底層飛控。12 組貨架、兩條橫向交會走道、5 個移動障礙、13 m 起終點距離。',
       '', '六個控制器各測同一批 12 個情境，總計 72 episodes，初始位置及障礙狀態通過配對檢查。固定一張地圖，障礙相位與頻率隨 scenario seed 改變。',
       '', 'PPO 微調從原 repo 的 pretrained checkpoint 開始，完成 65,536 transitions、128 updates，只有 training seed 0。沒有增加 GRU、world model 或資訊獎勵。',
       '', '## 結果','', '| 控制器 | 成功 | 碰撞／界線失敗 | 逾時 | 成功時平均耗時 |', '|---|---:|---:|---:|---:|']
for r in summary:
    duration=f"{float(r['mean_success_time_s']):.2f} s" if r['mean_success_time_s'] else '—'
    lines.append(f"| {labels[r['controller']]} | {r['successes']}/12 | {r['collisions']}/12 | {r['timeouts']}/12 | {duration} |")
lines+=['', '碰撞／安全失敗使用實際物理軌跡的 swept 幾何判定（.20 m drone safety radius），包含超出高度／空間界線；不是相機看見的碰撞，也不是接觸感測器事件。成功時耗時僅計成功 episodes，須與成功數一起閱讀。',
        '', '## 同一情境的改變','']
for a,b in [('reactive_dwa','peek_dwa'),('ppo_pretrained','ppo_finetuned')]:
    first={int(r['episode']):int(r['success']) for r in episodes if r['controller']==a}
    second={int(r['episode']):int(r['success']) for r in episodes if r['controller']==b}
    rescued=sum(not first[i] and second[i] for i in first)
    broken=sum(first[i] and not second[i] for i in first)
    lines.append(f"- {labels[b]}相較{labels[a]}：救回 {rescued} 個失敗情境，但有 {broken} 個原本成功的情境改為失敗。")
lines+=['','## 如何解讀','',
        '這輪是更接近倉儲目標的物理環境初步比較，不是主動探測必要性的因果證明。固定探頭包含人工指定的視點；它的路線、移動時間也不同，不能把成敗差異全部歸因於資訊。',
        '', 'PPO 本次預算有限且只跑一個 seed；結果不能代表 NavRL 原論文或完整部署系統的表現。規則方法固定追蹤 1.2 m 高度，PPO 輸出三維速度；動作限制細節見 README。',
        '', '下一個實驗可固定本物理場景，對反應式、探頭與 PPO 分別介入「動態感測透明」和「側移後仍看不到」，並保持物體碰撞幾何不變。另需比較相同側移動作下提供／遮蔽新量測的結果，才能檢查側移的資訊價值。',
        '', '## 影片與檔案','',
        '- `results/figures/six_controllers_episode0.mp4`：固定情境 seed 10000，六個方法的物理軌跡俯視重繪，沒有按結果挑案例。',
        '- `results/isaac_warehouse.png`：實際 Isaac renderer 場景畫面。',
        '- `results/figures/comparison.png`：全部 12 個情境的結果。',
        '- `results/summary.csv`、`results/eval_opaque/episodes.csv`：彙整與逐 episode 數據。',
        '- `results/eval_opaque/*.json`：全部有效測試的實際軌跡與可見性。',
        '- `results/finetuned_s0/policy.pt`：微調後 PPO。',
        '', '影片中藍色為無人機，灰色為貨架，綠色星星為終點；紅色實心為可見物體，紅色虛線為僅供觀眾理解的隱藏真值，綠色點線代表可見量測。每格的 z 表示實際高度；俯視投影重疊不一定是三維碰撞。終止的格子會停住。',
        '', '早期使用隨機起點的部分測試已隔離、作廢，不包含在本報告、CSV 或影片內。操作方式與限制詳見 README。','']
(root/'RESULTS.md').write_text('\n'.join(lines))
print('Wrote RESULTS.md from verified 72-episode comparison')
