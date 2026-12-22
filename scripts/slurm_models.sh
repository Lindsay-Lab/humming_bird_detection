# Resolve the released v1 weights for the SLURM scripts (sourced, not run).
#
# The released files (hbd_*_v1_*.pt) come from `hbd models download` or a copy
# of dist/models. A cluster checkout that trained the models itself has the
# training-run files instead, with the same weights:
#   detector  models/YOLO/bird_detector_<arch>_s<seed>_<stamp>.pt
#             (released copy: class renamed from 'item' to 'bird'; the
#             pipeline and the miner use class 0 either way)
#   classifier models/hummingbird_classifier_20260702_155236.pt
#             (byte-identical to hbd_hummingbird_classifier_v1.pt)
# Each function prints the path relative to the repository root, preferring the
# released file, and fails with a message when neither exists.
#
#   source scripts/slurm_models.sh
#   DETECTORS=$(hbd_detectors yolo11m 3) || exit 1
#   CLASSIFIER=$(hbd_classifier_v1) || exit 1

V1_CLASSIFIER_RUN=hummingbird_classifier_20260702_155236.pt

# hbd_detectors ARCH N: N seed files (seeds 0..N-1), space-separated.
hbd_detectors() {
    local arch=$1 n=${2:-3} out=() seed f
    for ((seed = 0; seed < n; seed++)); do
        f=models/YOLO/hbd_bird_detector_v1_${arch}_s${seed}.pt
        if [ ! -f "$f" ]; then
            # newest training run of this architecture and seed
            f=$(ls -1 models/YOLO/bird_detector_${arch}_s${seed}_*.pt 2>/dev/null | sort | tail -n 1)
        fi
        if [ -z "$f" ] || [ ! -f "$f" ]; then
            echo "slurm_models: no ${arch} seed ${seed} detector in models/YOLO/" \
                 "(hbd_bird_detector_v1_${arch}_s${seed}.pt or bird_detector_${arch}_s${seed}_*.pt)" >&2
            return 1
        fi
        out+=("$f")
    done
    echo "${out[*]}"
}

# hbd_classifier_v1: the released v1 classifier.
hbd_classifier_v1() {
    local f
    for f in models/hbd_hummingbird_classifier_v1.pt models/$V1_CLASSIFIER_RUN; do
        if [ -f "$f" ]; then echo "$f"; return 0; fi
    done
    echo "slurm_models: no v1 classifier in models/" \
         "(hbd_hummingbird_classifier_v1.pt or $V1_CLASSIFIER_RUN)" >&2
    return 1
}
