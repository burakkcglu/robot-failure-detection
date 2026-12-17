#!/usr/bin/env bash
# Can ve Square için robomimic ph image_abs.hdf5 veri setlerini hazırlar.
# Hedef: data/robomimic/datasets/{can,square}/ph/image_abs.hdf5
# (data/ Drive'a bağlı olduğu için dosyalar oturumlar arasında korunur.)
# Dosya zaten varsa o görev atlanır.
#
# Kullanım (proje kökünden, setup.sh'tan sonra):
#   bash colab/download_data.sh            # can ve square
#   bash colab/download_data.sh can        # sadece can
#
# Kaynak araştırması:
#   - Diffusion Policy README'sinde image_abs.hdf5 için doğrudan bir indirme komutu yok.
#   - Proje sitesindeki eğitim verisi listesinde robomimic_image.zip var (78 GB):
#     https://diffusion-policy.cs.columbia.edu/data/training/robomimic_image.zip
#   - FAIL-Detect'teki diffusion_policy/scripts/robomimic_dataset_conversion.py,
#     robomimic image.hdf5 dosyasını mutlak aksiyonlu image_abs.hdf5'e çeviriyor.
#
# Yollar:
#   Birincil: robomimic 0.2.0'ın download_datasets.py'si ile ph/image.hdf5 indirilir,
#             sonra dönüştürülür. Colab'da çalıştı (Can 1.9 GB, Square 2.5 GB).
#   Yedek:    remotezip ile 78 GB'lık zip'ten yalnızca ilgili image_abs.hdf5 çıkarılır.
#             (doğrulanmadı: sunucunun HTTP range desteği ve zip içindeki yollar)
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FD_DIR="${PROJECT_DIR}/third_party/FAIL-Detect"
DATA_ROOT="${PROJECT_DIR}/data/robomimic/datasets"
# İndirme ve dönüştürme yerel diskte yapılır, sonra data/ altına (Colab'da Drive) taşınır.
if [ -d /content ] && [ -w /content ]; then WORK_DIR="/content/fd_download"; else WORK_DIR="${HOME}/fd_download"; fi
WORK_DIR="${FD_WORK_DIR:-${WORK_DIR}}"
ZIP_URL="https://diffusion-policy.cs.columbia.edu/data/training/robomimic_image.zip"
RUN="bash ${PROJECT_DIR}/colab/run.sh"

TASKS=("$@")
if [ ${#TASKS[@]} -eq 0 ]; then TASKS=(can square); fi

mkdir -p "${WORK_DIR}"

# hdf5 dosyası açılabiliyor ve en az bir demo içeriyor mu? Yarım inen dosyalar
# genellikle açılamaz; bu kontrol onları yakalar.
hdf5_ok() {
    local path="$1"
    [ -f "${path}" ] || return 1
    ${RUN} python - "${path}" <<'PY'
import sys, h5py
try:
    with h5py.File(sys.argv[1], "r") as f:
        n = len(f["data"].keys())
except Exception as exc:
    print(f"Bozuk ya da yarım: {sys.argv[1]} ({type(exc).__name__}: {exc})")
    sys.exit(1)
print(f"Sağlam: {sys.argv[1]} ({n} demo)")
sys.exit(0 if n > 0 else 1)
PY
}

download_robomimic() {
    local task="$1"
    local raw="${WORK_DIR}/${task}/ph/image.hdf5"
    # Önceki denemeden kalan dosya: sağlamsa yeniden indirme, değilse sil.
    # robomimic'in indirme aracı dosya varsa "Overwrite? y/n" diye soruyor;
    # Colab'da bu soru cevapsız kalıp script'i takılı bırakıyordu.
    if [ -f "${raw}" ]; then
        if hdf5_ok "${raw}"; then
            echo "Yerel image.hdf5 sağlam, indirme atlanıyor."
            return 0
        fi
        echo "Yerel image.hdf5 siliniyor, yeniden indirilecek."
        rm -f "${raw}"
    fi
    local script
    script="$(${RUN} python -c 'import os, robomimic; print(os.path.join(os.path.dirname(robomimic.__file__), "scripts", "download_datasets.py"))' </dev/null)"
    # Çıktı düzeni: <download_dir>/<task>/ph/image.hdf5 (Colab çıktısıyla doğrulandı).
    # </dev/null: araç yine de soru sorarsa takılmak yerine hata versin.
    ${RUN} python "${script}" --download_dir "${WORK_DIR}" \
        --tasks "${task}" --dataset_types ph --hdf5_types image </dev/null
    hdf5_ok "${raw}"
}

convert_to_abs() {
    local task="$1"
    local out="${WORK_DIR}/${task}/ph/image_abs.hdf5"
    rm -f "${out}"
    # Script ortam oluşturur ama render etmez (robomimic_util.py:26-37, render_offscreen=False).
    # Çıktı dosyası girdinin tam kopyasıdır; yerel diskte iki kat yer gerekir.
    (cd "${FD_DIR}" && ${RUN} python diffusion_policy/scripts/robomimic_dataset_conversion.py \
        -i "${WORK_DIR}/${task}/ph/image.hdf5" -o "${out}" -n "$(nproc)" </dev/null)
    hdf5_ok "${out}"
}

extract_from_zip() {
    local task="$1"
    ${RUN} pip install -q remotezip
    ${RUN} python - "${ZIP_URL}" "${task}" "${WORK_DIR}" <<'PY'
import sys
from remotezip import RemoteZip
url, task, work = sys.argv[1:4]
suffix = f"{task}/ph/image_abs.hdf5"
with RemoteZip(url) as z:
    names = [n for n in z.namelist() if n.endswith(suffix)]
    print("Eşleşen dosyalar:", names)
    if len(names) != 1:
        sys.exit(f"Zip içinde tek bir '{suffix}' bulunamadı")
    path = z.extract(names[0], f"{work}/zip_extract")
    print("Çıkarıldı:", path)
PY
    local found
    found="$(find "${WORK_DIR}/zip_extract" -path "*${task}/ph/image_abs.hdf5" | head -n1)"
    [ -n "${found}" ] || return 1
    mkdir -p "${WORK_DIR}/${task}/ph"
    mv "${found}" "${WORK_DIR}/${task}/ph/image_abs.hdf5"
}

for task in "${TASKS[@]}"; do
    target="${DATA_ROOT}/${task}/ph/image_abs.hdf5"
    echo
    echo ">>> ${task}"
    if [ -f "${target}" ]; then
        echo "Mevcut, atlanıyor: ${target}"
        continue
    fi

    if download_robomimic "${task}" && convert_to_abs "${task}"; then
        echo "Birincil yol başarılı (robomimic indirme + dönüştürme)."
    else
        echo "Birincil yol başarısız, yedek yol deneniyor (remotezip)."
        if ! extract_from_zip "${task}" </dev/null || ! hdf5_ok "${WORK_DIR}/${task}/ph/image_abs.hdf5"; then
            echo
            echo "############################################################"
            echo "HATA: ${task} veri seti hazırlanamadı. İki yol da başarısız oldu:"
            echo "  1) robomimic indirme + dönüştürme"
            echo "  2) remotezip ile 78 GB'lık zip'ten çıkarma"
            echo "  Ayrıntılar yukarıda. Sonraki görevlere geçilmedi."
            echo "############################################################"
            exit 1
        fi
    fi

    mkdir -p "$(dirname "${target}")"
    # Önce geçici adla kopyala, sonra yeniden adlandır: yarım kalan kopya "mevcut" sayılmasın.
    cp "${WORK_DIR}/${task}/ph/image_abs.hdf5" "${target}.tmp"
    mv "${target}.tmp" "${target}"
    echo "Kaydedildi: ${target} ($(du -h "${target}" | cut -f1))"
    rm -rf "${WORK_DIR:?}/${task}"
done

echo
echo "Veri setleri hazır."
