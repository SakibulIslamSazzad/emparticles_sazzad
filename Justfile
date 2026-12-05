# `just`        builds everything: data/dataset.db, figures/, tensors, results/results.json, results/report.pdf
# `just check`  audits the tensors (no leakage, folds, idempotency, loading)
#
# "$PWD" is an absolute path (a relative `.` fails on some macOS/podman setups) and
# label=disable keeps SELinux (Fedora, RHEL) from blocking the bind mount of the repository.
podman := 'podman run --rm --security-opt label=disable -v "$PWD":/work -w /work $(podman build -q .)'

default:
    {{podman}} make all

check:
    {{podman}} make check
