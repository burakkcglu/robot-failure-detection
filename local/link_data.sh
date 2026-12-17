#!/usr/bin/env bash
# Yerel kurulum (Ubuntu / WSL2): Colab notebook'undaki symlink adımının karşılığı.
#
# FAIL-Detect veri setlerini third_party/FAIL-Detect/data/robomimic altında, çıktılarını
# third_party/FAIL-Detect/data/outputs altında bekliyor (config'teki dataset_path ve
# save_data.py'deki yollar). Bu script ikisini projenin kendi klasörlerine bağlar:
#   third_party/FAIL-Detect/data/robomimic -> data/robomimic
#   third_party/FAIL-Detect/data/outputs   -> results/fd_outputs
# Böylece veri ve çıktılar Colab'daki düzenle aynı yerde durur ve git'e girmez
# (data/ ve results/ .gitignore'da; submodule için .gitmodules'ta ignore = untracked).
#
# Kullanım (proje kökünden): bash local/link_data.sh
# Yeniden çalıştırılabilir. Yerelde henüz denenmedi.
set -Eeuo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FD_DIR="${PROJECT_DIR}/third_party/FAIL-Detect"

die() { echo "HATA: $*"; exit 1; }

[ -f "${FD_DIR}/train.py" ] \
    || die "${FD_DIR} boş. Repoyu --recurse-submodules ile klonlayın ya da: git submodule update --init"

mkdir -p "${PROJECT_DIR}/data/robomimic/datasets" "${PROJECT_DIR}/results/fd_outputs" "${FD_DIR}/data"

link() {
    local target="$1" link_path="$2"
    if [ -e "${link_path}" ] && [ ! -L "${link_path}" ]; then
        die "${link_path} symlink değil, gerçek bir klasör/dosya. Üzerine yazmıyorum; içeriğini kontrol edip taşıyın."
    fi
    ln -sfn "${target}" "${link_path}"
    echo "${link_path} -> $(readlink "${link_path}")"
}

link "${PROJECT_DIR}/data/robomimic" "${FD_DIR}/data/robomimic"
link "${PROJECT_DIR}/results/fd_outputs" "${FD_DIR}/data/outputs"

for t in can square; do
    f="${PROJECT_DIR}/data/robomimic/datasets/${t}/ph/image_abs.hdf5"
    if [ -f "${f}" ]; then echo "Veri seti var: ${f}"; else echo "Veri seti YOK: ${f}"; fi
done
