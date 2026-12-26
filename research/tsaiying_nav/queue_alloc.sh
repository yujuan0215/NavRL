# 5060: after the seed-0 evaluation, when the shared GPU has room: scenes without the middle cube and the official 12-station S2/S3
# under several station assignments, for the new seed-0 policy.
cd ~/tsaiying-nav-alloc; export BASE=$PWD WM_CKPT=/ckpt/world_model.pt
while [ ! -f ~/tsaiying-nav-final/out/eval_s0_done ]; do sleep 60; done
cp ~/tsaiying-nav-final/ckpt/final_s0.pt ckpt/ || { echo "FAILED no seed-0 policy" > out/status; exit 1; }; chmod a+r ckpt/*
one() {  # NAME SCENE [ALLOC]
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 6000 ]; do sleep 60; done
  echo "running $1" > out/status
  ALLOC=${3:-random} bash stage/research/tsaiying_nav/run_rq1_multi_docker.sh $PWD/out/$1 final_s0.pt $2 > out/$1.log 2>&1 || echo "FAILED $1" >> out/failed
}
for sc in s0official s0nomid s1nomid; do one f0_$sc $sc; done
for al in gru random partition nearest; do for sc in open12 warehouse12; do one f0_${sc}_$al $sc $al; done; done
echo DONE > out/status
