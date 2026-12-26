# 5060: (1) comparison runs of body.pt one at a time next to the resumed training, (2) all scenes for the resumed policy, two at a time
cd ~/tsaiying-nav-alloc; export BASE=$PWD WM_CKPT=/ckpt/world_model.pt; S=stage/research/tsaiying_nav/run_rq1_multi_docker.sh
one() { ALLOC=${4:-random} bash $S $PWD/out/$1 $2 $3 > out/$1.log 2>&1 || echo "FAILED $1" >> out/failed3; }
while docker ps --format '{{.Names}}' | grep -q '^tsaiying-eval-'; do sleep 20; done
( export BODY=1; for al in partition gru random; do one b_warehouse12_$al body.pt warehouse12 $al; done
  for al in partition gru; do one b_open12_$al body.pt open12 $al; done; echo DONE > out/status2 ) &
T=~/tsaiying-nav-final/out/mission_s1r
while ! ls $T/run/s1*/policy.pt >/dev/null 2>&1; do
  docker ps --format '{{.Names}}' | grep -q '^tsaiying-final-' || { sleep 60; ls $T/run/s1*/policy.pt >/dev/null 2>&1 || { echo "FAILED training stopped" > out/status3; exit 1; }; }
  sleep 30
done
wait; sleep 30; cp $T/run/s1*/policy.pt ckpt/mission.pt; chmod a+r ckpt/mission.pt
run2() { one "$1" mission.pt $2 ${3:-} & sleep 8; one "$4" mission.pt $5 ${6:-} & wait; }
run2 m_s0official s0official "" m_s0 s0
run2 m_s1 s1 "" m_s1nomid s1nomid
run2 m_open12_random open12 random m_warehouse12_random warehouse12 random
run2 m_open12_partition open12 partition m_warehouse12_partition warehouse12 partition
run2 m_open12_gru open12 gru m_warehouse12_gru warehouse12 gru
echo DONE > out/status3
