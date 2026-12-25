cd /workspace/xinti-wm-fix-20261223
while kill -0 983904 2>/dev/null; do sleep 30; done
E5_ENV=open bash e5_run_l5.sh /workspace/xinti-wm-fix-20261223/e5/abl20 "ppsf" "30000 30001 30002 30003 30004 30005 30006 30007 30008 30009 30010 30011 30012 30013 30014 30015 30016 30017 30018 30019" "D+L"
NAVRL_MEM_CKPT=/workspace/xinti-wm-fix-20261223/mem/cons/both_c2_s0/best.pt E5_ENV=open bash e5_run_l5.sh /workspace/xinti-wm-fix-20261223/e5/abl20 "ppsm" "30000 30001 30002 30003 30004 30005 30006 30007 30008 30009 30010 30011 30012 30013 30014 30015 30016 30017 30018 30019" "D+L"
