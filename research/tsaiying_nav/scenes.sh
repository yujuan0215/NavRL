# Scene and allocator arguments; sourced by run_rq1_multi.sh (5070) and run_rq1_multi_docker.sh (5060). Sets array A from SC.
#   open | warehouse      old simplified S2/S3: 4 stations, 0 s service, UAV k -> station k
#   open12 | warehouse12  official S2/S3 size: 12 stations with service times (coordination group's candidate list). ALLOC =
#       random     shuffled 3-station routes per seed            nearest    coordination rules, no prediction, no opening plan
#       partition  their common opening schedule                  gru        their GRU world model (needs WM_CKPT)
#   s0 | s1 | s0nomid | s1nomid   5 cubes in the open / warehouse scene; nomid = without the cube in the middle aisle
#   s0official             open_single without cubes
C=method.coordination
NOMID=(--override "scenario.center=[[-2,0,1.2],[2,0,1.2],[0,40,1.2],[-2,3,1.2],[2,3,1.2]]"
       --override "scenario.amplitude=[[0,3.1,0.1],[0,3.1,0.1],[0,0,0],[0,0.7,0.1],[0,0.7,0.1]]")
case $SC in
  open|warehouse) A=(--scenario ${SC}_multi --override scenario.num_stations=4 --override "scenario.station_service_durations_s=[0,0,0,0]" --allocator research.tsaiying_nav.fixed_assignment:create);;
  open12|warehouse12)
    A=(--scenario ${SC%12}_multi --override "scenario.station_service_durations_s=[7,3,5,5,3,3,7,3,7,7,5,5]")
    if [[ ${ALLOC:=random} == random ]]; then A+=(--allocator research.tsaiying_nav.random_assignment:create); else
      A+=(--allocator coordination.allocator:create --override $C.frequency_hz=62 --override $C.deadline_s=120
          --override $C.early_return=log_only --override $C.team_size=4)
      [[ $SC == warehouse12 ]] && A+=(--override information.map_prior=true --override $C.distance=nominal_astar)
      case $ALLOC in
        nearest) A+=(--override $C.mode=none --override $C.opening=none);;
        partition) A+=(--override $C.mode=none --override $C.opening=partition);;
        gru) A+=(--override $C.mode=gru --override $C.opening=none --override $C.checkpoint=${WM_CKPT:?} --override $C.device=cpu
                 --override $C.checkpoint_sha256=b24dbca9f51086c3f7960191dcdb4485f19a5521a81da11f58c9e3e62c959577);;
        *) echo "unknown ALLOC $ALLOC" >&2; exit 2;;
      esac
    fi;;
  s0official) A=(--scenario open_single);;
  s0) A=(--scenario open_single --override scenario.num_scripted_obstacles=5);;
  s0nomid) A=(--scenario open_single --override scenario.num_scripted_obstacles=5 "${NOMID[@]}");;
  s1) A=(--scenario warehouse_single);;
  s1nomid) A=(--scenario warehouse_single "${NOMID[@]}");;
  *) echo "unknown scene $SC" >&2; exit 2;;
esac
