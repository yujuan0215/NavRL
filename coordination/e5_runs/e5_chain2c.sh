cd /workspace/xinti-wm-fix-20261223
while kill -0 982037 2>/dev/null; do sleep 30; done
NAVRL_MV_R=2.5 NAVRL_MV_HALF_FOV=180 E5_PROFILE=research_360 E5_ENV=warehouse E5_METHOD=coordination.goal_controller_v2:create bash e5_run_l4.sh /workspace/xinti-wm-fix-20261223/e5/e1_360_wh "mvfe filte" "30000 30001 30002 30003 30004 30005 30006 30007 30008 30009 30010 30011 30012 30013 30014 30015 30016 30017 30018 30019" "D+L"
