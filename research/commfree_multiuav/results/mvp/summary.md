# World Model coordination MVP

Group B decision metrics (prediction metrics are in predict_metrics / holdout_predict_metrics).

|method|condition|n|success|completion|switches|ABA|dup_s|coll_s|seconds|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|nearest|normal|15|0.0%|56.1%|0.0|0.0|288.9|87.9|119.8|
|nearest|dynamic|15|0.0%|25.6%|0.0|0.0|313.4|90.7|119.8|
|position|normal|15|13.3%|87.2%|1.7|0.2|228.1|68.4|113.6|
|position|dynamic|15|0.0%|74.4%|3.5|0.0|208.8|74.0|119.8|
|trajectory|normal|15|26.7%|90.6%|2.5|0.5|224.7|68.3|111.0|
|trajectory|dynamic|15|6.7%|77.2%|5.9|1.1|223.5|71.9|118.8|
|world_model|normal|15|0.0%|90.0%|18.1|3.7|252.1|44.8|119.8|
|world_model|dynamic|15|33.3%|93.3%|29.9|3.8|209.9|28.4|108.9|
