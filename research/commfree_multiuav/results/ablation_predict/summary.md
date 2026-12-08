# Predict-source ablation (same decision rule)

Modes: none / position / trajectory / gru


|method|condition|n|success|completion|switches|ABA|dup_s|coll_s|seconds|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|ablation_gru|normal|15|26.7%|92.8%|7.3|1.5|227.3|53.6|111.0|
|ablation_gru|dynamic|15|26.7%|88.3%|11.6|1.9|208.4|56.0|109.1|
|ablation_none|normal|15|0.0%|56.7%|0.0|0.0|284.9|87.8|119.8|
|ablation_none|dynamic|15|0.0%|26.1%|0.0|0.0|309.1|89.7|119.8|
|ablation_position|normal|15|6.7%|89.4%|1.7|0.1|230.7|63.5|115.8|
|ablation_position|dynamic|15|6.7%|75.0%|3.9|0.1|215.5|73.0|118.3|
|ablation_trajectory|normal|15|13.3%|92.2%|6.3|0.7|239.3|48.5|110.5|
|ablation_trajectory|dynamic|15|13.3%|75.6%|10.7|0.6|226.9|54.4|116.1|
