# 5060: mission.pt with the world model on top of the common opening schedule, and on seeds never used before (30000+)
cd ~/tsaiying-nav-alloc; export BASE=$PWD WM_CKPT=/ckpt/world_model.pt; S=stage/research/tsaiying_nav/run_rq1_multi_docker.sh
H=evaluation.seeds=[$(seq -s, 30000 30029)]
one() { N=$1 SC=$2 AL=$3; shift 3; ALLOC=$AL bash $S $PWD/out/$N mission.pt $SC "$@" > out/$N.log 2>&1 || echo "FAILED $N" >> out/failed4; }
one m_open12_grupart open12 grupart & sleep 8; one m_warehouse12_grupart warehouse12 grupart & sleep 8
one m_s0_new s0 random --override "$H" & wait
one m_open12_random_new open12 random --override "$H" & sleep 8; one m_warehouse12_random_new warehouse12 random --override "$H" & wait
echo DONE > out/status4
