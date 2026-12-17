#!/usr/bin/env bash
# Faz 2: Square flow policy eğitimi. Asıl iş colab/train_policy.py'de (yamaların açıklaması orada).
#
# Kullanım (proje kökünden, setup.sh'tan sonra):
#   bash colab/train_policy.sh timing            # 3-5 epoch ölçüm -> results/phase2_epoch_timing.json
#   RESUME_CHECK=1 bash colab/train_policy.sh timing   # + resume testi (2 epoch, dur, 1 epoch devam)
#   bash colab/train_policy.sh train             # TARGET_EPOCHS'a kadar eğit; kopunca aynı komutla devam
#
# Ayarlar (ortam değişkeni):
#   SEED=42             training.seed (sabit)
#   TARGET_EPOCHS       hedef epoch; LR eğrisi buna göre. train modunda ZORUNLU, timing'de
#                       verilmezse 300 (sadece LR yamasının kontrolü için; bütçe ölçümden sonra seçilir)
#   TIMING_EPOCHS=4     timing modunda koşulacak epoch (3-5)
#   KEEP_EVERY=50       kalıcı checkpoints/epoch=XXXX.ckpt aralığı (timing ölçümüne göre seçin)
#   LATEST_EVERY=5      latest.ckpt (resume noktası) aralığı
#   MAX_EPOCHS_SESSION=0  train: bu oturumda en fazla bu kadar epoch (0: sınırsız)
#   ROLLOUT_EVERY=0     0: eğitim içi rollout kapalı (yalnız epoch 0'da 1 ortam/8 adım, repo zorunlu kılıyor)
#   N_TEST=4            ROLLOUT_EVERY>0 iken rollout sayısı (sadece izleme)
#   NUM_WORKERS=4       dataloader işçileri
#   RUN_NAME            train çıktısı: results/phase2/train_seed${SEED} (varsayılan)
# Ek Hydra override'ları komutun sonuna eklenebilir:  bash colab/train_policy.sh train training.max_train_steps=10
set -Eeuo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN="bash ${PROJECT_DIR}/colab/run.sh"
MODE="${1:-}"; shift || true

SEED="${SEED:-42}"
TIMING_EPOCHS="${TIMING_EPOCHS:-4}"
KEEP_EVERY="${KEEP_EVERY:-50}"
LATEST_EVERY="${LATEST_EVERY:-5}"
MAX_EPOCHS_SESSION="${MAX_EPOCHS_SESSION:-0}"
ROLLOUT_EVERY="${ROLLOUT_EVERY:-0}"
N_TEST="${N_TEST:-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"
RESUME_CHECK="${RESUME_CHECK:-0}"

on_error() {
    local code=$? line=$1 cmd=$2
    echo
    echo "############################################################"
    echo "HATA: train_policy.sh (${MODE}) durdu. Satır ${line}, çıkış kodu ${code}"
    echo "  Komut: ${cmd}"
    echo "############################################################"
    exit "${code}"
}
trap 'on_error ${LINENO} "${BASH_COMMAND}"' ERR

[ -f "${PROJECT_DIR}/colab/env.sh" ] || { echo "HATA: önce bash colab/setup.sh"; exit 1; }
[ -d "${PROJECT_DIR}/results" ] || { echo "HATA: results/ yok (Drive bağlı mı? setup notebook'unun 2. hücresi)"; exit 1; }

common_args() {
    echo --seed "${SEED}" --num_workers "${NUM_WORKERS}" \
        --rollout_every "${ROLLOUT_EVERY}" --n_test "${N_TEST}"
}

gpu_slug() {
    nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr -c 'A-Za-z0-9\n' '_' | tr -d '\n' || echo nogpu
}

case "${MODE}" in
    timing)
        TARGET_EPOCHS="${TARGET_EPOCHS:-300}"
        STAMP="$(gpu_slug)_$(date +%Y%m%d_%H%M%S)"
        TDIR="${PROJECT_DIR}/results/phase2/timing/${STAMP}"
        echo ">>> Timing: ${TIMING_EPOCHS} epoch, LR hedefi ${TARGET_EPOCHS} epoch, dizin ${TDIR}"
        ${RUN} python "${PROJECT_DIR}/colab/train_policy.py" --mode timing --run_dir "${TDIR}" \
            --target_epochs "${TARGET_EPOCHS}" --num_epochs "${TIMING_EPOCHS}" \
            $(common_args) "$@" </dev/null
        if [ "${RESUME_CHECK}" = "1" ]; then
            RDIR="${TDIR}_resume_check"
            echo ">>> Resume testi: 2 epoch, dur, 1 epoch devam (${RDIR})"
            ${RUN} python "${PROJECT_DIR}/colab/train_policy.py" --mode train --run_dir "${RDIR}" \
                --target_epochs "${TARGET_EPOCHS}" --max_epochs_session 2 \
                --keep_every 1000000 --latest_every 1 $(common_args) "$@" </dev/null
            ${RUN} python "${PROJECT_DIR}/colab/train_policy.py" --mode train --run_dir "${RDIR}" \
                --target_epochs "${TARGET_EPOCHS}" --max_epochs_session 1 \
                --keep_every 1000000 --latest_every 1 $(common_args) "$@" </dev/null
            grep -q '"epoch": 3' "${RDIR}/checkpoints/latest.json" \
                || { echo "HATA: resume testi: latest.json epoch 3 değil"; exit 1; }
            echo "Resume testi TAMAM: ikinci oturum epoch 3'ü koştu, LR ve kanca kontrolleri geçti."
            echo "  (ayrıntı: ${RDIR}/phase2_sessions.jsonl; bu dizin silinebilir)"
        fi
        ;;
    train)
        [ -n "${TARGET_EPOCHS:-}" ] || { echo "HATA: TARGET_EPOCHS verilmedi (timing ölçümünden sonra seçin)"; exit 1; }
        RUN_NAME="${RUN_NAME:-train_seed${SEED}}"
        RDIR="${PROJECT_DIR}/results/phase2/${RUN_NAME}"
        echo ">>> Eğitim: hedef ${TARGET_EPOCHS} epoch, dizin ${RDIR}"
        ${RUN} python "${PROJECT_DIR}/colab/train_policy.py" --mode train --run_dir "${RDIR}" \
            --target_epochs "${TARGET_EPOCHS}" --max_epochs_session "${MAX_EPOCHS_SESSION}" \
            --keep_every "${KEEP_EVERY}" --latest_every "${LATEST_EVERY}" \
            $(common_args) "$@" </dev/null
        ls -l "${RDIR}/checkpoints"
        ;;
    *)
        echo "Kullanım: bash colab/train_policy.sh timing|train [hydra override'ları]"; exit 1 ;;
esac
trap - ERR
