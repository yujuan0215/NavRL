# Scene and allocator arguments; sourced by run_rq1_multi.sh (5070) and run_rq1_multi_docker.sh (5060). Sets array A from SC.
#   open | warehouse      old simplified S2/S3: 4 stations, 0 s service, UAV k -> station k
#   open12 | warehouse12  official S2/S3 size: 12 stations with service times (coordination group's candidate list). ALLOC =
#       random     shuffled 3-station routes per seed            nearest    coordination rules, no prediction, no opening plan
#       partition  their common opening schedule                  gru        their GRU world model (needs WM_CKPT);
#       grupart    the world model on top of the common opening schedule
#   s0 | s1 | s0nomid | s1nomid   5 cubes in the open / warehouse scene; nomid = without the cube in the middle aisle
#   s0official             open_single without cubes
C=method.coordination; NO_MID=0
case $SC in
  open|warehouse) A=(--scenario ${SC}_multi --override scenario.num_stations=4 --override "scenario.station_service_durations_s=[0,0,0,0]" --allocator research.tsaiying_nav.fixed_assignment:create);;
  open12|warehouse12)
    A=(--scenario ${SC%12}_multi --override "scenario.station_service_durations_s=[7,3,5,5,3,3,7,3,7,7,5,5]")
    if [[ ${ALLOC:=random} == random ]]; then A+=(--allocator research.tsaiying_nav.random_assignment:create); else
      A+=(--allocator coordination.allocator:create --override $C.frequency_hz=62 --override $C.deadline_s=120
          --override $C.log_dir=${ALLOC_LOG:-/outputs/allocator_logs} --override $C.early_return=log_only --override $C.team_size=4)
      # A* distances also in the open scene: their default grid distance has no router there and fails in _return_check
      A+=(--override information.map_prior=true --override $C.distance=nominal_astar)
      case $ALLOC in
        nearest) A+=(--override $C.mode=none --override $C.opening=none);;
        partition) A+=(--override $C.mode=none --override $C.opening=partition);;
        gru|grupart) O=none; [[ $ALLOC == grupart ]] && O=partition
             A+=(--override $C.mode=gru --override $C.opening=$O --override $C.checkpoint=${WM_CKPT:?} --override $C.device=cpu
                 --override $C.checkpoint_sha256=b24dbca9f51086c3f7960191dcdb4485f19a5521a81da11f58c9e3e62c959577);;
        *) echo "unknown ALLOC $ALLOC" >&2; exit 2;;
      esac
    fi;;
  s0official) A=(--scenario open_single);;
  s0) A=(--scenario open_single --override scenario.num_scripted_obstacles=5);;
  s0nomid) A=(--scenario open_single --override scenario.num_scripted_obstacles=5); NO_MID=1;;
  s1) A=(--scenario warehouse_single);;
  s1nomid) A=(--scenario warehouse_single); NO_MID=1;;
  *) echo "unknown scene $SC" >&2; exit 2;;
esac
export NO_MID
