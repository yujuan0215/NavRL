#!/usr/bin/env bash
# Review before running in an administrator terminal. Neither script reboots.
set -Eeuo pipefail
umask 077
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
export LC_ALL=C

readonly recovery=/home/navrl-driver-recovery-615.71.09
readonly kernel=7.0.0-31-generic
readonly version615=615.71.09-0ubuntu0.24.04.2
readonly version580=580.178.04-0ubuntu0.24.04.1
readonly linux_base=4.5ubuntu9+24.04.1
readonly -a driver_packages=(libnvidia-cfg1 libnvidia-common libnvidia-compute libnvidia-decode
    libnvidia-encode libnvidia-extra libnvidia-fbc1 libnvidia-gl nvidia-compute-utils
    nvidia-kernel-common nvidia-utils xserver-xorg-video-nvidia)

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

package_set() {
    local branch="$1" version="$version615" firmware=615.71.09 name
    if [[ "$branch" == 580 ]]; then version="$version580"; firmware=580.178.04; fi
    for name in "${driver_packages[@]}"; do
        printf '%s-%s=%s\n' "$name" "$branch" "$version"
    done
    printf '%s=%s\n' "nvidia-dkms-$branch-open" "$version" "nvidia-driver-$branch-open" "$version" \
        "nvidia-kernel-source-$branch-open" "$version" "nvidia-firmware-$branch-$firmware" "$version"
}

host_preflight() {
    (( EUID == 0 )) || die 'Use a trusted administrator terminal and authenticate sudo there.'
    . /etc/os-release
    [[ "$ID" == ubuntu && "$VERSION_ID" == 24.04 && "$(dpkg --print-architecture)" == amd64 &&
       "$(uname -r)" == "$kernel" ]] || die 'Unexpected OS, architecture, or running kernel. Review before proceeding.'
    [[ "$(findmnt -nr -T /home -o TARGET)" == /home &&
       "$(findmnt -nr -T /home -o MAJ:MIN)" != "$(findmnt -nr -T / -o MAJ:MIN)" ]] ||
        die 'Expected /home on a separate filesystem.'
    [[ -e "/lib/modules/$kernel/build/Makefile" &&
       "$(dpkg-query -W -f='${Version}' linux-base)" == "$linux_base" ]] ||
        die 'Kernel headers or the reviewed linux-base version are unavailable.'
    lspci -Dn -d 10de:2c05 | grep -q '10de:2c05' || die 'Expected the workstation RTX 5070 Ti (PCI 10de:2c05).'
    local free
    df -h / /boot /home
    free="$(df -B1 --output=avail / | tail -1)"
    (( free >= 4 * 1024 ** 3 )) || die 'Less than 4 GiB free on /. Review space before building DKMS.'
}

lock_recovery() {
    exec 9>/run/lock/navrl-nvidia-driver.lock
    flock -n 9 || die 'Another NavRL driver operation is in progress.'
}

require_private_dir() {
    [[ -d "$1" && ! -L "$1" && "$(stat -c '%u:%g:%a' "$1")" == 0:0:700 ]] ||
        die "Expected a root-owned 0700 directory at $1."
}

deb_spec() {
    local package version architecture
    package="$(dpkg-deb -f "$1" Package)"
    version="$(dpkg-deb -f "$1" Version)"
    architecture="$(dpkg-deb -f "$1" Architecture)"
    [[ "$architecture" == amd64 || "$architecture" == all ]] || return 1
    printf '%s=%s\n' "$package" "$version"
}

validate_set() {
    local branch="$1" dir="$2" deb spec
    local -a files=("$dir"/*.deb)
    [[ -f "${files[0]}" && "${#files[@]}" == 16 ]] || die "Expected 16 driver debs in $dir."
    diff -u <(package_set "$branch" | sort) <(
        for deb in "${files[@]}"; do
            [[ -f "$deb" && ! -L "$deb" ]] || exit 1
            spec="$(deb_spec "$deb")" || exit 1
            printf '%s\n' "$spec"
        done | sort
    ) || die "Package set differs from the pinned R$branch inventory."
}

verify_staged() {
    local branch="$1" dir="$recovery/r$1"
    require_private_dir "$recovery"
    require_private_dir "$dir"
    [[ -f "$dir/SHA256SUMS" && ! -L "$dir/SHA256SUMS" ]] || die "Missing R$branch staged checksum manifest."
    (cd "$dir"; sha256sum --strict --check SHA256SUMS)
    [[ -f "$dir/Packages" ]] || die "Missing local APT index source for R$branch."
    validate_set "$branch" "$dir"
}

stage_set() {
    local branch="$1" source_dir="$2/r$1" dest="$recovery/r$1" tmp deb spec digest
    if [[ -e "$dest" || -L "$dest" ]]; then
        verify_staged "$branch"
        return
    fi
    validate_set "$branch" "$source_dir"
    tmp="$(mktemp -d "$recovery/.r$branch.XXXXXXXX")"
    for deb in "$source_dir"/*.deb; do
        install -m 0600 -- "$deb" "$tmp/"
        spec="$(deb_spec "$tmp/$(basename "$deb")")" || die 'Cannot inspect staged deb.'
        digest="$(sha256sum "$tmp/$(basename "$deb")")"
        digest="${digest%% *}"
        # A source-side checksums file is useful for transport. Verify trust against APT's package indexes.
        apt-cache show "$spec" | awk -v sha="$digest" '
            $1 == "SHA256:" && $2 == sha { found=1 }
            END { exit !found }
        ' || die "No matching APT archive checksum for $spec."
    done
    validate_set "$branch" "$tmp"
    (cd "$tmp"; dpkg-scanpackages --multiversion . /dev/null > Packages
        sha256sum -- Packages *.deb > SHA256SUMS)
    mv -T -- "$tmp" "$dest"
    verify_staged "$branch"
}

driver_apt() {
    local branch="$1"
    shift
    apt-get -c "$recovery/apt-local.conf" \
        -o "Dir::Etc::sourcelist=$recovery/r$branch.list" -o Dir::Etc::sourceparts=- \
        -o "Dir::State::lists=$recovery/lists-r$branch" \
        -o "Dir::Cache::archives=$recovery/r$branch" \
        -o Dir::Cache::pkgcache= -o Dir::Cache::srcpkgcache= \
        -o APT::Sandbox::User=root -o APT::Keep-Downloaded-Packages=true "$@"
}

index_set() {
    local branch="$1"
    install -d -m 0700 "$recovery/lists-r$branch/partial"
    printf 'deb [trusted=yes] file:%s/r%s ./\n' "$recovery" "$branch" > "$recovery/r$branch.list"
    cat > "$recovery/apt-local.conf" <<'APT_LOCAL'
#clear APT::Update::Pre-Invoke;
#clear APT::Update::Post-Invoke;
#clear APT::Update::Post-Invoke-Success;
APT_LOCAL
    driver_apt "$branch" update
}

install_set() {
    local branch="$1"
    shift
    local -a specs
    mapfile -t specs < <(package_set "$branch")
    driver_apt "$branch" "$@" --no-download --no-install-recommends install \
        "${specs[@]}" "linux-base=$linux_base"
}

review_transaction() {
    local target="$1" previous=615 plan allowed_install allowed_remove
    if [[ "$target" == 615 ]]; then previous=580; fi
    allowed_install="$(package_set "$target" | cut -d= -f1)"
    allowed_remove="$(package_set "$previous" | cut -d= -f1)"
    plan="$(install_set "$target" -s)"
    printf '%s\n' "$plan"
    awk -v installs="$allowed_install" -v removes="$allowed_remove" '
        BEGIN {
            n=split(installs, names, "\n"); for (i=1; i<=n; i++) install[names[i]]=1
            n=split(removes, names, "\n"); for (i=1; i<=n; i++) remove[names[i]]=1
        }
        $1 == "Inst" || $1 == "Conf" || $1 == "Remv" {
            name=$2; sub(/:.*/, "", name)
            if (($1 == "Remv" && !remove[name]) || ($1 != "Remv" && !install[name])) {
                print "Unexpected APT action: " $0 > "/dev/stderr"; bad=1
            }
        }
        END { exit bad }
    ' <<< "$plan" || die 'APT proposes unrelated changes. Stop and review.'
}

verify_module() {
    local version="$1" status
    status="$(dkms status -m nvidia -v "$version" -k "$kernel")"
    printf '%s\n' "$status"
    grep -Eq ': installed([[:space:]]|$)' <<< "$status" || die "DKMS did not install NVIDIA $version for $kernel. Do not reboot."
    [[ "$(modinfo -k "$kernel" -F version nvidia)" == "$version" ]] ||
        die "The on-disk NVIDIA module is not $version. Do not reboot."
    [[ "$(modinfo -k "$kernel" -F license nvidia)" == 'Dual MIT/GPL' ]] ||
        die 'The on-disk module did not identify as the NVIDIA open kernel module. Do not reboot.'
}

run_rollback() {
    case "${1:-}" in
        --help|-h) echo "Usage: sudo bash $0 --stage PREPARATION_DIR | --check | --apply"; return ;;
        --stage) [[ $# == 2 ]] || die 'Supply the preparation directory.' ;;
        --check|--apply) [[ $# == 1 ]] || die 'Unexpected arguments.' ;;
        *) die 'Choose --stage PREPARATION_DIR, --check, or --apply.' ;;
    esac
    host_preflight
    lock_recovery
    case "$1" in
        --stage)
            [[ -d "$2/r615" && -d "$2/r580" ]] || die 'Both preparation package directories are required.'
            if [[ ! -e "$recovery" && ! -L "$recovery" ]]; then mkdir -m 0700 -- "$recovery"; fi
            require_private_dir "$recovery"
            stage_set 615 "$2"
            stage_set 580 "$2"
            index_set 615
            index_set 580
            review_transaction 615
            review_transaction 580
            printf 'Both exact driver sets staged in %s. No packages were installed.\n' "$recovery"
            ;;
        --check) verify_staged 615; review_transaction 615 ;;
        --apply)
            verify_staged 615
            review_transaction 615
            read -r -p 'From a local recovery console, type RESTORE-615 to proceed: ' answer </dev/tty
            [[ "$answer" == RESTORE-615 ]] || die 'Rollback cancelled.'
            dpkg --audit
            install_set 615
            verify_module 615.71.09
            update-initramfs -u -k "$kernel"
            echo 'R615 is installed on disk. Use a manual reboot, then verify the host driver and CUDA.'
            ;;
    esac
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    trap 'printf "Driver recovery stopped at line %s. If packages changed, do not reboot until the on-disk module is verified.\n" "$LINENO" >&2' ERR
    run_rollback "$@"
fi
