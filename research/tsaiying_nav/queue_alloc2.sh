# 5060: second round. The open-scene allocators again (A* distances), and the previous heading policy (body.pt) for comparison.
cd ~/tsaiying-nav-alloc; export BASE=$PWD WM_CKPT=/ckpt/world_model.pt; S=stage/research/tsaiying_nav/run_rq1_multi_docker.sh
one() { ALLOC=$4 bash $S $PWD/out/$1 $2 $3 > out/$1.log 2>&1 || echo "FAILED $1" >> out/failed2; }
for al in gru partition nearest; do one f0b_open12_$al final_s0.pt open12 $al & sleep 8; done; wait
export BODY=1
one b_open12_partition body.pt open12 partition & sleep 8
one b_warehouse12_partition body.pt warehouse12 partition & sleep 8
one b_warehouse12_random body.pt warehouse12 random & wait
one b_open12_gru body.pt open12 gru & sleep 8
one b_warehouse12_gru body.pt warehouse12 gru & wait
echo DONE > out/status2
