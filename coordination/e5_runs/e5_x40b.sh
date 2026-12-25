cd /workspace/xinti-wm-fix-20261223
while kill -0 1051713 2>/dev/null; do sleep 30; done
E5_ENV=open bash e5_run_l5.sh /workspace/xinti-wm-fix-20261223/e5/x40 "ppsf pspe" "30020 30021 30022 30023 30024 30025 30026 30027 30028 30029 30030 30031 30032 30033 30034 30035 30036 30037 30038 30039" "D+L"
