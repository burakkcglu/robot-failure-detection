#!/usr/bin/env bash
# Faz 1 duman testi (Can): zincirin baştan sona bir kez çalıştığını görmek ve verimi ölçmek.
# Amaç iyi bir policy elde etmek DEĞİL; her aşama kısaltılmış ayarlarla çalışır.
#
# Aşamalar:
#   train   : flow policy'yi birkaç kısa epoch eğit (repodaki train.py, ayarlar komut satırından)
#   save    : save_data.py ile demo verisinden (X, Y) çıkar -> data/outputs/can_data_flow.pt
#   logpzo  : orijinal logpZO'yu birkaç epoch eğit (colab/smoke_logpzo.py)
#   rollout : birkaç rollout, sorgu başına logpZO skoru, rollout/saat (colab/smoke_rollout.py)
#   calib_check : repodaki FunctionalPredictor'ın (conformal band) faildetect ortamında import
#             edilip rollout skorları üzerinde hata vermeden çalıştığını kontrol eder
#             (colab/smoke_calib_check.py). Sadece bağımlılık kontrolü; sonuç anlamlı değil,
#             gerçek kalibrasyon Faz 7'de. Mevcut results/smoke/rollout_*/scores.npz
#             dosyalarını kullanır, testi baştan koşmayı gerektirmez.
#
# Kullanım (proje kökünden, setup.sh'tan sonra):
#   bash colab/smoke_test.sh                 # bütün aşamalar
#   bash colab/smoke_test.sh rollout         # tek aşama
#   bash colab/smoke_test.sh calib_check     # sadece FunctionalPredictor kontrolü
#   N_ENVS=4 N_ROLLOUTS=8 bash colab/smoke_test.sh rollout   # farklı paralellikle verim ölçümü
#
# Not: Eğitim çıktısı repodaki standart yola yazılır
#   third_party/FAIL-Detect/data/outputs/train_flow_unet_visual_can_image/ (Drive'daki results/fd_outputs)
# çünkü save_data.py checkpoint yolunu sabit yazıyor. Can yalnızca kurulum/duman testi görevi
# olduğu için bu sorun değil. Square için ileride ayrı bir dizin düşünülmeli.
#
# Hiçbir aşama Colab'da henüz çalıştırılmadı; süreler bilinmiyor.
set -Eeuo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FD_DIR="${PROJECT_DIR}/third_party/FAIL-Detect"
RUN="bash ${PROJECT_DIR}/colab/run.sh"
TASK="can"
CONFIG="image_${TASK}_ph_visual_flow_policy_cnn.yaml"
# train.py ve save_data.py, @hydra.main'de ana config klasörü olarak diffusion_policy/config
# veriyor; bu klasör FAIL-Detect'te yok (sadece configs_robomimic var). README'deki
# --config-dir yalnızca EK bir arama klasörü ekliyor, Hydra ise ana klasör yoksa duruyor
# ("Primary config directory not found", Colab'da görüldü). --config-path ana klasörün
# yerine geçer. Mutlak yol veriliyor, çünkü göreli yol Python dosyasına göre çözülüyor.
CONFIG_PATH="${FD_DIR}/diffusion_policy/configs_robomimic"

# Duman testi ayarları (ortam değişkeniyle değiştirilebilir)
POLICY_EPOCHS="${POLICY_EPOCHS:-2}"          # config: 800
POLICY_STEPS="${POLICY_STEPS:-100}"          # epoch başına en fazla batch (config: sınırsız)
LOGPZO_EPOCHS="${LOGPZO_EPOCHS:-5}"          # repo: 200
N_ROLLOUTS="${N_ROLLOUTS:-4}"
N_ENVS="${N_ENVS:-2}"
NUM_WORKERS="${NUM_WORKERS:-2}"              # config: 4; Colab'ın CPU sayısı az

CURRENT_STEP="başlangıç"
on_error() {
    local code=$? line=$1 cmd=$2
    echo
    echo "############################################################"
    echo "HATA: duman testi '${CURRENT_STEP}' aşamasında durdu."
    echo "  Satır ${line}, çıkış kodu ${code}"
    echo "  Komut: ${cmd}"
    echo "  Sonraki aşamalar çalıştırılmadı."
    echo "############################################################"
    exit "${code}"
}
trap 'on_error ${LINENO} "${BASH_COMMAND}"' ERR

[ -f "${PROJECT_DIR}/colab/env.sh" ] || { echo "HATA: önce bash colab/setup.sh"; exit 1; }
[ -f "${PROJECT_DIR}/data/robomimic/datasets/${TASK}/ph/image_abs.hdf5" ] \
    || { echo "HATA: ${TASK} veri seti yok. Önce bash colab/download_data.sh ${TASK}"; exit 1; }

STAGES=("$@")
if [ ${#STAGES[@]} -eq 0 ]; then STAGES=(train save logpzo rollout calib_check); fi

stage_train() {
    # Ayarlar hydra override'ları olarak verilir; config dosyası değiştirilmez.
    #   logging.mode=offline        : wandb hesabı gerektirmesin
    #   rollout ayarları            : eğitim sırasında epoch 0'da yapılan rollout kısa sürsün
    #   training.resume=False       : önceki bir duman testinin checkpoint'inden devam etmesin
    #   checkpoint_every=rollout_every=1 : en iyi checkpoint seçimi test_mean_score'a bakıyor ve
    #       bu skor sadece rollout yapılan epoch'ta var. Checkpoint epoch'u rollout epoch'una
    #       denk gelmezse KeyError: 'test_mean_score' (Colab'da görüldü).
    # Not: ilk çalıştırmada veri seti zarr önbelleğine çevrilir
    #   (image_abs.hdf5.zarr.zip, Drive'da veri setinin yanına yazılır; süresi bilinmiyor).
    (trap - ERR; cd "${FD_DIR}" && ${RUN} python train.py \
        --config-path="${CONFIG_PATH}" --config-name="${CONFIG}" \
        training.seed=1103 training.device=cuda:0 \
        'hydra.run.dir=data/outputs/${name}_${task_name}' \
        training.resume=False \
        training.num_epochs="${POLICY_EPOCHS}" \
        training.max_train_steps="${POLICY_STEPS}" \
        training.max_val_steps=5 \
        training.checkpoint_every=1 \
        training.rollout_every=1 \
        logging.mode=offline \
        dataloader.num_workers="${NUM_WORKERS}" val_dataloader.num_workers="${NUM_WORKERS}" \
        task.env_runner.n_train=0 task.env_runner.n_train_vis=0 \
        task.env_runner.n_test=1 task.env_runner.n_test_vis=0 \
        task.env_runner.n_envs=1 task.env_runner.max_steps=40 </dev/null)
    local ckpt="${FD_DIR}/data/outputs/train_flow_unet_visual_${TASK}_image/checkpoints/latest.ckpt"
    [ -f "${ckpt}" ] || { echo "HATA: eğitim bitti ama checkpoint yok: ${ckpt}"; return 1; }
    echo "Checkpoint: ${ckpt}"
}

stage_save() {
    # save_data.py checkpoint yolunu ve çıktı yolunu kendisi sabitliyor (save_data.py:30-42).
    # hydra.run.dir ayrı tutulur ki eğitim dizinindeki .hydra/ kayıtlarının üzerine yazılmasın.
    # save_data, kullanmadığı halde bir rollout ortamı kuruyor; onu en küçük boyuta indiriyoruz.
    (trap - ERR; cd "${FD_DIR}" && ${RUN} python save_data.py \
        --config-path="${CONFIG_PATH}" --config-name="${CONFIG}" \
        training.seed=1103 training.device=cuda:0 \
        'hydra.run.dir=data/outputs/save_data_${task_name}' \
        dataloader.num_workers="${NUM_WORKERS}" \
        task.env_runner.n_train=0 task.env_runner.n_train_vis=0 \
        task.env_runner.n_test=1 task.env_runner.n_test_vis=0 \
        task.env_runner.n_envs=1 </dev/null)
    local out="${FD_DIR}/data/outputs/${TASK}_data_flow.pt"
    [ -f "${out}" ] || { echo "HATA: save_data bitti ama çıktı yok: ${out}"; return 1; }
    echo "Özellik dosyası: ${out}"
}

stage_logpzo() {
    ${RUN} python "${PROJECT_DIR}/colab/smoke_logpzo.py" --task "${TASK}" --epochs "${LOGPZO_EPOCHS}" </dev/null
}

stage_rollout() {
    ${RUN} python "${PROJECT_DIR}/colab/smoke_rollout.py" --task "${TASK}" \
        --n_rollouts "${N_ROLLOUTS}" --n_envs "${N_ENVS}" </dev/null
}

stage_calib_check() {
    ${RUN} python "${PROJECT_DIR}/colab/smoke_calib_check.py" </dev/null
}

for s in "${STAGES[@]}"; do
    CURRENT_STEP="${s}"
    echo
    echo ">>> Duman testi: ${s} ($(date +%H:%M:%S))"
    T0=$(date +%s)
    case "${s}" in
        train)   stage_train ;;
        save)    stage_save ;;
        logpzo)  stage_logpzo ;;
        rollout) stage_rollout ;;
        calib_check) stage_calib_check ;;
        *) echo "HATA: bilinmeyen aşama '${s}' (train|save|logpzo|rollout|calib_check)"; exit 1 ;;
    esac
    echo "<<< ${s} bitti: $(( $(date +%s) - T0 )) s"
done

trap - ERR
echo
echo "===== Duman testi bitti ====="
