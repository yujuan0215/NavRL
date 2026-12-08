#!/usr/bin/env bash
# Sourced by administrator validators. No work is performed at source time.

docker_local() { docker --host unix:///run/docker.sock "$@"; }

validation_driver_is_supported() {
    case "$1" in
        580.178.04|580.196.07) return 0 ;;
        *) return 1 ;;
    esac
}

# Set access and inheritance on a newly created run or bind-mount directory.
# Both project accounts are members of rpl_shared.
prepare_validation_directory() {
    local directory="$1" group_access="$2"
    chgrp rpl_shared "$directory"
    setfacl --set "u::rwx,g::$group_access,o::---,d:u::rwx,d:g::$group_access,d:o::---" -- "$directory"
    chmod g+s "$directory"
}

bounded_container() (
    local name="$1" seconds="$2" logfile="$3" statusfile="$4"
    shift 4
    local -a statuses
    # Invoked by the EXIT trap.
    # shellcheck disable=SC2329
    cleanup_validation_container() {
        local result=$? remaining=""
        trap - EXIT
        if ! remaining="$(timeout 10s docker --host unix:///run/docker.sock ps -a --filter "name=^/$name$" --format "{{.Names}}")"; then
            printf 'cleanup=UNVERIFIED\n' >> "$statusfile"
            (( result != 0 )) || result=1
        elif [[ -n "$remaining" ]]; then
            if timeout --kill-after=5s 20s docker --host unix:///run/docker.sock rm -f "$name" >> "$statusfile" 2>&1; then
                printf 'cleanup=PASS\n' >> "$statusfile"
            else
                printf 'cleanup=FAIL\n' >> "$statusfile"
                (( result != 0 )) || result=1
            fi
        else
            printf 'cleanup=PASS\n' >> "$statusfile"
        fi
        exit "$result"
    }
    trap cleanup_validation_container EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM HUP
    printf 'container=%s\ntimeout_seconds=%s\n' "$name" "$seconds" >> "$statusfile"
    set +e
    timeout --kill-after=10s "${seconds}s" docker --host unix:///run/docker.sock run \
        --name "$name" --sig-proxy=false "$@" 2>&1 | tee "$logfile"
    statuses=("${PIPESTATUS[@]}")
    set -e
    printf 'process_exit=%s\nlog_capture_exit=%s\n' "${statuses[@]}" | tee -a "$statusfile"
    if (( statuses[0] == 124 || statuses[0] == 137 )); then
        {
            echo 'Container state and process wait channels before cleanup:'
            timeout 10s docker --host unix:///run/docker.sock inspect --format '{{json .State}}' "$name" || true
            timeout 10s docker --host unix:///run/docker.sock top "$name" -eLo pid,ppid,tid,stat,wchan:24,comm || true
        } >> "$logfile" 2>&1
    fi
    if (( statuses[1] != 0 )); then exit 1; fi
    exit "${statuses[0]}"
)
