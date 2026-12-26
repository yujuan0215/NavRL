# 5060: after the seed-0 evaluation is done and the GPU has room (shared), run the allocator trials one after another.
cd ~/tsaiying-nav-alloc; export BASE=$PWD BODY=1
while [ ! -f ~/tsaiying-nav-final/out/eval_s0_done ]; do sleep 60; done
while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 6000 ]; do sleep 60; done
S=stage/research/tsaiying_nav/run_alloc_docker.sh
# one short check first: stop here if the integration does not even run
bash $S $PWD/out/check body.pt open --override 'evaluation.seeds=[10000]' > out/check.log 2>&1 || { echo "FAILED check" > out/status; exit 1; }
for mode in gru none; do for sc in open warehouse; do
  echo "running $mode $sc" > out/status
  ALLOC_MODE=$mode bash $S $PWD/out/${mode}_$sc body.pt $sc > out/${mode}_$sc.log 2>&1 || echo "FAILED $mode $sc" >> out/failed
done; done
echo DONE > out/status
