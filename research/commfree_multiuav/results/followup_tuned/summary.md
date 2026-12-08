# Follow-up: Conflict P/R + tuned World Model

## Group A conflict (job-station geometry)

|metric|precision|recall|f1|tp|fp|fn|
|---|---:|---:|---:|---:|---:|---:|
|approach_station|0.997|0.983|0.990|16556|54|282|
|terminal_same_job|0.969|0.980|0.974|15725|503|328|

samples=54243, radius=1.0, seeds=12000-12009

## Group B decision (same seeds as MVP)

|method|condition|n|success|completion|switches|ABA|dup_s|coll_s|seconds|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|nearest|normal|15|0.0%|56.1%|0.0|0.0|288.9|87.9|119.8|
|nearest|dynamic|15|0.0%|25.6%|0.0|0.0|313.4|90.7|119.8|
|position|normal|15|13.3%|87.2%|1.7|0.2|228.1|68.4|113.6|
|position|dynamic|15|0.0%|74.4%|3.5|0.0|208.8|74.0|119.8|
|trajectory|normal|15|26.7%|90.6%|2.5|0.5|224.7|68.3|111.0|
|trajectory|dynamic|15|6.7%|77.2%|5.9|1.1|223.5|71.9|118.8|
|world_model|normal|15|0.0%|68.3%|0.2|0.0|263.3|82.7|119.8|
|world_model|dynamic|15|0.0%|43.9%|0.4|0.0|260.9|84.2|119.8|

