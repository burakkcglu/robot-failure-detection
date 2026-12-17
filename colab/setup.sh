#!/usr/bin/env bash
# Colab Pro kurulum script'i: FAIL-Detect ortamı (micromamba), sistem paketleri,
# MuJoCo 2.1, mujoco-py derlemesi ve headless rendering ayarı.
#
# Hedef: Colab'ın şu anki imajı, Ubuntu 24.04 (noble).
#
# Kullanım (proje kökünden):  bash colab/setup.sh
# Yeniden çalıştırılabilir: kurulu olan adımlar atlanır.
# Bir adım başarısız olursa script o adımda açık bir hata mesajıyla durur,
# sonraki adımlara geçmez.
#
# Opsiyonel ortam değişkenleri:
#   FD_ENV_CACHE=/content/drive/MyDrive/.../faildetect_env.tar.gz
#       Ayarlıysa ve dosya varsa ortam bu arşivden açılır. Dosya yoksa kurulumdan
#       sonra bu arşiv yazılır. Boşsa önbellek kullanılmaz.
#   FD_FORCE_RENDER=egl|osmesa
#       Render arka ucunu otomatik denemek yerine zorla seçer.
#   FD_MAMBA_DIR, FD_MAMBA_ROOT
#       micromamba'nın ve conda ortamlarının kurulacağı yerler. Varsayılan: Colab'da
#       /content/micromamba ve /content/mamba, başka yerde ~/fd_micromamba ve ~/fd_mamba.
#
# Yerel kurulum (Ubuntu / WSL2): aynı script kullanılır, bkz. SETUP_LOCAL.md.
# Root değilseniz apt komutları sudo ile çalışır (şifre sorabilir).
#
# Durum: Colab'da (Ubuntu 24.04, T4) baştan sona çalıştı; render OSMesa.
# Yerelde (WSL2) henüz denenmedi.

set -Eeuo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FD_DIR="${PROJECT_DIR}/third_party/FAIL-Detect"
ENV_NAME="faildetect"
if [ -d /content ] && [ -w /content ]; then
    DEFAULT_MAMBA_DIR="/content/micromamba"; DEFAULT_MAMBA_ROOT="/content/mamba"
else
    DEFAULT_MAMBA_DIR="${HOME}/fd_micromamba"; DEFAULT_MAMBA_ROOT="${HOME}/fd_mamba"
fi
FD_MAMBA_DIR="${FD_MAMBA_DIR:-${DEFAULT_MAMBA_DIR}}"
MAMBA_BIN_DIR="${FD_MAMBA_DIR}/bin"
export MAMBA_ROOT_PREFIX="${FD_MAMBA_ROOT:-${DEFAULT_MAMBA_ROOT}}"
# Colab'da root'uz; yerelde apt için sudo gerekir.
if [ "$(id -u)" -eq 0 ]; then SUDO=""; else SUDO="sudo"; fi
ENV_PREFIX="${MAMBA_ROOT_PREFIX}/envs/${ENV_NAME}"
ENV_DONE_MARKER="${ENV_PREFIX}/.fd_env_complete"
MUJOCO_DIR="${HOME}/.mujoco/mujoco210"
MUJOCO_URL="https://github.com/deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz"
ENV_FILE="${PROJECT_DIR}/colab/env.sh"
LOG_FILE="${PROJECT_DIR}/colab/setup.log"
FD_ENV_CACHE="${FD_ENV_CACHE:-}"
FD_FORCE_RENDER="${FD_FORCE_RENDER:-}"

# Bütün çıktı hem ekrana hem log dosyasına gider.
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "===== setup.sh başladı: $(date) ====="

CURRENT_STEP="başlangıç"
step() { CURRENT_STEP="$*"; echo; echo ">>> $*"; }

# Beklenmeyen her hatada hangi adımda, hangi komutta durduğumuzu yaz.
on_error() {
    local code=$? line=$1 cmd=$2
    echo
    echo "############################################################"
    echo "HATA: '${CURRENT_STEP}' adımı başarısız oldu."
    echo "  Satır ${line}, çıkış kodu ${code}"
    echo "  Komut: ${cmd}"
    echo "  Ayrıntılar yukarıda ve ${LOG_FILE} içinde."
    echo "  Sonraki adımlar çalıştırılmadı."
    echo "############################################################"
    exit "${code}"
}
trap 'on_error ${LINENO} "${BASH_COMMAND}"' ERR

# Bilinen bir nedenle durmak için: açık mesaj, çıkış kodu 1.
die() {
    trap - ERR
    echo
    echo "############################################################"
    echo "HATA: '${CURRENT_STEP}' adımı başarısız oldu."
    echo "  $*"
    echo "  Sonraki adımlar çalıştırılmadı."
    echo "############################################################"
    exit 1
}

[ -f "${FD_DIR}/conda_environment.yaml" ] \
    || die "${FD_DIR}/conda_environment.yaml bulunamadı. Önce FAIL-Detect'i klonlayın."

if [ -r /etc/os-release ]; then
    # shellcheck disable=SC1091
    . /etc/os-release
    echo "İşletim sistemi: ${PRETTY_NAME:-?}"
fi

# ---------------------------------------------------------------------------
# 1. Sistem paketleri
# ---------------------------------------------------------------------------
step "1/7 Sistem paketleri"
# Her satır bir ihtiyaç; boşlukla ayrılmış adlar sırayla denenen alternatiflerdir.
# noble'da libgl1-mesa-glx kaldırıldı. Yerine libgl1 (GLVND) + libglx-mesa0 kullanılır.
#   libgl1 libglx-mesa0       : OpenGL çalışma zamanı (eski libgl1-mesa-glx'in karşılığı)
#   libegl1                   : EGL çalışma zamanı (GPU üzerinde ekransız render)
#   libgl-dev, libegl-dev     : mujoco-py derlemesi için GL/EGL başlıkları ve libGL.so
#   libglew-dev               : mujoco-py'nin GPU derleme tipi GLEW istiyor
#   libosmesa6-dev            : OSMesa (CPU üzerinde ekransız render) ve mujoco-py'nin CPU derleme tipi
#   libglfw3, patchelf        : Diffusion Policy README'sindeki liste
#   build-essential           : mujoco-py'nin C eklentisini derlemek için gcc
REQUIREMENTS=(
    "libgl1"
    "libglx-mesa0"
    "libegl1"
    "libgl-dev libgl1-mesa-dev"
    "libegl-dev libegl1-mesa-dev"
    "libglew-dev"
    "libosmesa6-dev"
    "libglfw3 libglfw3t64"
    "patchelf"
    "build-essential"
    "curl"
    "bzip2"
)

is_installed() { dpkg-query -W -f='${Status}' "$1" 2>/dev/null | grep -q "install ok installed"; }
has_candidate() {
    local c
    c="$(apt-cache policy "$1" 2>/dev/null | awk '/Candidate:/ {print $2}')"
    [ -n "${c}" ] && [ "${c}" != "(none)" ]
}

UNMET=()
for req in "${REQUIREMENTS[@]}"; do
    met=0
    for p in ${req}; do
        if is_installed "${p}"; then met=1; break; fi
    done
    [ "${met}" -eq 1 ] || UNMET+=("${req}")
done

if [ ${#UNMET[@]} -eq 0 ]; then
    echo "Hepsi kurulu, atlanıyor."
else
    echo "Eksik ihtiyaçlar: $(printf '[%s] ' "${UNMET[@]}")"
    # Colab'a sonradan eklenmiş üçüncü taraf depolar (ör. r2u) uyarı verebilir;
    # uyarılar zararsız, ama update gerçekten başarısız olursa durulur.
    if [ -n "${SUDO}" ]; then
        command -v sudo >/dev/null || die "Root değilsiniz ve sudo yok; eksik paketler kurulamıyor."
        echo "apt için sudo kullanılacak (şifre sorabilir)."
    fi
    ${SUDO} apt-get update -qq || die "apt-get update başarısız."
    TO_INSTALL=()
    for req in "${UNMET[@]}"; do
        chosen=""
        for p in ${req}; do
            if has_candidate "${p}"; then chosen="${p}"; break; fi
        done
        [ -n "${chosen}" ] || die "Şu paketlerin hiçbiri apt deposunda yok: ${req} (${PRETTY_NAME:-?})"
        TO_INSTALL+=("${chosen}")
    done
    echo "Kurulacak: ${TO_INSTALL[*]}"
    ${SUDO} env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${TO_INSTALL[@]}" \
        || die "apt-get install başarısız: ${TO_INSTALL[*]}"
fi
command -v gcc >/dev/null || die "gcc bulunamadı (build-essential kurulmuş olmalıydı)."
echo "gcc: $(gcc --version | head -n1)"

# ---------------------------------------------------------------------------
# 2. MuJoCo 2.1 binary'leri (free-mujoco-py 2.1.6 bunları ~/.mujoco/mujoco210 altında bekler)
# ---------------------------------------------------------------------------
step "2/7 MuJoCo 2.1"
if [ -f "${MUJOCO_DIR}/bin/libmujoco210.so" ]; then
    echo "${MUJOCO_DIR} mevcut, atlanıyor."
else
    # Yarım kalan açma "kurulu" sayılmasın diye önce geçici dizine aç, sonra taşı.
    TMP_MJ="$(mktemp -d)"
    curl -fsSL "${MUJOCO_URL}" | tar -xz -C "${TMP_MJ}" \
        || die "MuJoCo 2.1 indirilemedi ya da açılamadı: ${MUJOCO_URL}"
    [ -f "${TMP_MJ}/mujoco210/bin/libmujoco210.so" ] \
        || die "Arşivde beklenen mujoco210/bin/libmujoco210.so yok."
    mkdir -p "${HOME}/.mujoco"
    rm -rf "${MUJOCO_DIR}"
    mv "${TMP_MJ}/mujoco210" "${MUJOCO_DIR}"
    rm -rf "${TMP_MJ}"
    echo "MuJoCo 2.1 ${MUJOCO_DIR} altına açıldı."
fi

# ---------------------------------------------------------------------------
# 3. micromamba
# ---------------------------------------------------------------------------
step "3/7 micromamba"
if [ -x "${MAMBA_BIN_DIR}/micromamba" ]; then
    echo "micromamba mevcut, atlanıyor."
else
    mkdir -p "${FD_MAMBA_DIR}"
    curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest \
        | tar -xj -C "${FD_MAMBA_DIR}" bin/micromamba \
        || die "micromamba indirilemedi."
fi
export PATH="${MAMBA_BIN_DIR}:${PATH}"
micromamba --version

# ---------------------------------------------------------------------------
# 4. FAIL-Detect conda ortamı (Python 3.9, PyTorch 1.12.1, cudatoolkit 11.6)
# ---------------------------------------------------------------------------
step "4/7 Conda ortamı: ${ENV_NAME}"
if [ -f "${ENV_DONE_MARKER}" ]; then
    echo "Ortam mevcut, atlanıyor."
else
    if [ -d "${ENV_PREFIX}" ]; then
        # İşaret dosyası yoksa önceki kurulum yarıda kalmış demektir: temizle, baştan kur.
        echo "Yarım kalmış ortam bulundu, siliniyor: ${ENV_PREFIX}"
        rm -rf "${ENV_PREFIX}"
    fi
    if [ -n "${FD_ENV_CACHE}" ] && [ -f "${FD_ENV_CACHE}" ]; then
        echo "Ortam önbellekten açılıyor: ${FD_ENV_CACHE}"
        mkdir -p "${MAMBA_ROOT_PREFIX}/envs"
        tar -xzf "${FD_ENV_CACHE}" -C "${MAMBA_ROOT_PREFIX}/envs" \
            || die "Önbellek arşivi açılamadı: ${FD_ENV_CACHE}"
    else
        # micromamba, yaml'daki pip bölümünü de kurar. Süre ve pip bölümünün
        # sorunsuz kurulduğu doğrulanmadı.
        # Çıktı ayrıca kendi log dosyasına yazılır; hata olursa ilgili satırlar
        # hata kutusunda gösterilir (notebook çıktısında kaybolmasınlar diye).
        MM_LOG="${PROJECT_DIR}/colab/micromamba_create.log"
        # yaml'ın pip bölümü için sürüm sabitlemeleri (yaml'a dokunmadan).
        # Gerekçeler colab/pip_constraints.txt içinde.
        export PIP_CONSTRAINT="${PROJECT_DIR}/colab/pip_constraints.txt"
        [ -f "${PIP_CONSTRAINT}" ] || die "${PIP_CONSTRAINT} bulunamadı."
        # Bu paketler asla kaynaktan derlenmez; pip sadece hazır wheel'li sürümleri dikkate alır.
        export PIP_ONLY_BINARY="mujoco"
        echo "pip kısıtları: $(grep -v -E '^\s*(#|$)' "${PIP_CONSTRAINT}" | tr '\n' ' ')"
        echo "Sadece wheel'den kurulacaklar: ${PIP_ONLY_BINARY}"
        if ! micromamba create -y -n "${ENV_NAME}" -f "${FD_DIR}/conda_environment.yaml" 2>&1 | tee "${MM_LOG}"; then
            ERR_LINES="$(grep -n -i -E 'error|conflict|cannot|could not|nothing provides|failed|unsatisf|requires|no matching' "${MM_LOG}" | tail -n 25 || true)"
            die "micromamba create başarısız. Tam çıktı: ${MM_LOG}
  --- Hata içeren satırlar (son 25) ---
${ERR_LINES:-  (eşleşen satır yok)}
  --- Log'un son 20 satırı ---
$(tail -n 20 "${MM_LOG}")"
        fi
    fi
    [ -x "${ENV_PREFIX}/bin/python" ] || die "Ortamda python yok: ${ENV_PREFIX}/bin/python"
    touch "${ENV_DONE_MARKER}"
fi

# ---------------------------------------------------------------------------
# 5. Derleme ön koşulları: Cython < 3 ve derleyici
# ---------------------------------------------------------------------------
step "5/7 mujoco-py derleme ön koşulları"
PY="${ENV_PREFIX}/bin/python"
# mujoco-py 2.1.x Cython 3 ile derlenmiyor; yaml cython=0.29.32 sabitliyor.
# pip bölümü sürümü yükseltmiş olabilir, burada kontrol edip gerekirse düzeltiyoruz.
CYTHON_VER="$("${PY}" -c 'import Cython; print(Cython.__version__)' 2>/dev/null || echo yok)"
echo "Cython: ${CYTHON_VER}"
case "${CYTHON_VER}" in
    0.*) ;;
    *)
        echo "Cython < 3 kuruluyor."
        micromamba run -n "${ENV_NAME}" pip install -q "cython<3" || die "cython<3 kurulamadı."
        CYTHON_VER="$("${PY}" -c 'import Cython; print(Cython.__version__)')"
        case "${CYTHON_VER}" in 0.*) ;; *) die "Cython hâlâ ${CYTHON_VER}, mujoco-py derlenemez." ;; esac
        ;;
esac

# conda-forge Python'u eklentileri kendi derleyicisiyle (x86_64-conda-linux-gnu-cc)
# derlemeye çalışır. Bu derleyici ortamda yoksa sistem gcc'si kullanılır.
PY_CC="$("${PY}" -c 'import sysconfig; print((sysconfig.get_config_var("CC") or "gcc").split()[0])')"
if command -v "${PY_CC}" >/dev/null 2>&1 || [ -x "${ENV_PREFIX}/bin/${PY_CC}" ]; then
    USE_SYSTEM_GCC=0
    echo "Python'un derleyicisi mevcut: ${PY_CC}"
else
    USE_SYSTEM_GCC=1
    echo "Python'un derleyicisi (${PY_CC}) yok, sistem gcc'si kullanılacak."
fi

# ---------------------------------------------------------------------------
# 6. Ortam değişkenleri, mujoco-py derlemesi ve render arka ucu
# ---------------------------------------------------------------------------
step "6/7 mujoco-py derlemesi ve rendering"

write_env_file() {
    local backend="$1"
    cat > "${ENV_FILE}" <<EOF
# setup.sh tarafından üretildi ($(date)). Elle düzenlemeyin, setup.sh'ı yeniden çalıştırın.
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX}"
export PATH="${MAMBA_BIN_DIR}:\${PATH}"
export MUJOCO_PY_MUJOCO_PATH="${MUJOCO_DIR}"
# /usr/lib/nvidia, /usr/lib64-nvidia (Colab) ve /usr/lib/wsl/lib (WSL2): NVIDIA kütüphaneleri
# için olası yerler. Hangisinin mujoco-py'ye gerçekten yaradığı doğrulanmadı; olmayan yollar zararsız.
export LD_LIBRARY_PATH="${MUJOCO_DIR}/bin:/usr/lib/nvidia:/usr/lib64-nvidia:/usr/lib/wsl/lib:\${LD_LIBRARY_PATH:-}"
# gcc 13 (noble), Cython 0.29'un ürettiği kodda bazı uyarıları veriyor. Yeni gcc
# sürümlerinde hata sayılan uyarıları uyarı olarak bırakıyoruz. Bu bayrakların
# derleme için gerekli olup olmadığı doğrulanmadı; zararsızlar.
export CFLAGS="\${CFLAGS:-} -Wno-error=incompatible-pointer-types -Wno-error=int-conversion -Wno-error=implicit-function-declaration"
export FD_RENDER_BACKEND="${backend}"
EOF
    if [ "${USE_SYSTEM_GCC}" -eq 1 ]; then
        cat >> "${ENV_FILE}" <<'EOF'
# conda Python'unun beklediği derleyici yok; eklentiler sistem gcc'siyle derlenir.
export CC=gcc
export LDSHARED="gcc -pthread -shared"
EOF
    fi
    if [ "${backend}" = "egl" ]; then
        cat >> "${ENV_FILE}" <<'EOF'
# EGL: GPU üzerinde ekransız render. Bu ayarın Colab'da mujoco-py ile çalıştığı doğrulanmadı.
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
# mujoco-py GPU derlemesinde sık gereken GLEW önyüklemesi (doğrulanmadı).
if [ -f /usr/lib/x86_64-linux-gnu/libGLEW.so ]; then
    export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libGLEW.so${LD_PRELOAD:+:$LD_PRELOAD}"
fi
EOF
    else
        cat >> "${ENV_FILE}" <<'EOF'
# OSMesa: CPU üzerinde yazılımla render. Daha yavaş ama GPU sürücüsüne bağlı değil.
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
EOF
    fi
}

RENDER_TIMEOUT_S=300

render_test() {
    # Alt kabukta çalışır, böylece env.sh'taki değişkenler bu script'e sızmaz.
    # Süre sınırı: render bir arka uçta takılırsa (Colab'da EGL denemesinde oldu)
    # sonsuza kadar beklemek yerine başarısız sayılır. 124 = timeout'a takıldı.
    (
        # shellcheck disable=SC1090
        source "${ENV_FILE}"
        # timeout ortamın içinde, doğrudan python'u sarar; böylece süre dolunca
        # python süreci de öldürülür, arkada asılı kalmaz.
        micromamba run -n "${ENV_NAME}" timeout --kill-after=15 "${RENDER_TIMEOUT_S}" \
            python "${PROJECT_DIR}/colab/check_env.py" --only render
    )
    local rc=$?
    if [ "${rc}" -eq 124 ] || [ "${rc}" -eq 137 ]; then
        echo "Render testi ${RENDER_TIMEOUT_S} s içinde bitmedi, durduruldu."
    fi
    return "${rc}"
}

if [ -f "${ENV_FILE}" ] && [ -z "${FD_FORCE_RENDER}" ] && grep -q "FD_RENDER_OK=1" "${ENV_FILE}"; then
    echo "Render ayarı daha önce doğrulanmış ($(grep FD_RENDER_BACKEND= "${ENV_FILE}")), atlanıyor."
else
    # 6a. mujoco-py derlemesi. Derleme tipi (GPU/CPU) mujoco-py tarafından derleme
    # anında otomatik seçilir, render değişkenleri bunu etkilemez. Derleme başarısız
    # olursa iki render arka ucu da işe yaramaz, bu yüzden burada durulur.
    # Derleme sırasında env.sh nötr (osmesa) ayarla yazılır; GLEW önyüklemesi yok.
    write_env_file osmesa
    echo "mujoco-py derleniyor (ilk import, birkaç dakika sürebilir)..."
    (
        # shellcheck disable=SC1090
        source "${ENV_FILE}"
        micromamba run -n "${ENV_NAME}" python -c \
            "import mujoco_py, pathlib; print('mujoco_py', mujoco_py.__version__, pathlib.Path(mujoco_py.cymj.__file__).name)"
    ) || die "mujoco-py derlenemedi ya da import edilemedi. Yukarıdaki gcc/Cython çıktısına bakın.
  Sık nedenler: Cython 3 (bu adımda < 3 olduğu kontrol edildi), eksik GL/GLEW/OSMesa başlıkları,
  conda derleyicisi ile sistem gcc'si uyumsuzluğu."

    # Derlenen eklentinin adı derleme tipini gösteriyor (Colab'daki çıktıda görüldü:
    # cymj_..._linuxcpuextensionbuilder_39.so). CPU derlemesi OSMesa ile render eder;
    # EGL yalnızca GPU derlemesinde anlamlı. Colab'da EGL'yi CPU derlemesiyle denemek
    # render testini takılı bıraktı.
    CYMJ_NAME="$(
        # shellcheck disable=SC1090
        source "${ENV_FILE}"
        micromamba run -n "${ENV_NAME}" python -c \
            "import mujoco_py, pathlib; print(pathlib.Path(mujoco_py.cymj.__file__).name)" | tail -n1
    )" || die "Derlenen mujoco-py eklentisinin adı okunamadı."
    case "${CYMJ_NAME}" in
        *gpuextensionbuilder*) MJ_BUILD=gpu ;;
        *cpuextensionbuilder*) MJ_BUILD=cpu ;;
        *) MJ_BUILD=bilinmiyor ;;
    esac
    echo "mujoco-py derleme tipi: ${MJ_BUILD} (${CYMJ_NAME})"

    # 6b. Render arka ucu.
    #   GPU derlemesi: önce EGL, olmazsa OSMesa.
    #   CPU derlemesi: sadece OSMesa.
    # Tek bir arka ucun kalması beklenen bir durum; hepsi kalırsa durulur.
    CHOSEN=""
    case "${MJ_BUILD}" in
        cpu) CANDIDATES=(osmesa) ;;
        *)   CANDIDATES=(egl osmesa) ;;
    esac
    if [ -n "${FD_FORCE_RENDER}" ]; then
        if [ "${FD_FORCE_RENDER}" = "egl" ] && [ "${MJ_BUILD}" = "cpu" ]; then
            die "FD_FORCE_RENDER=egl verildi ama mujoco-py CPU (OSMesa) olarak derlendi; EGL kullanılamaz."
        fi
        CANDIDATES=("${FD_FORCE_RENDER}")
    fi
    echo "Denenecek render arka uçları: ${CANDIDATES[*]}"
    for backend in "${CANDIDATES[@]}"; do
        echo "Render arka ucu deneniyor: ${backend}"
        write_env_file "${backend}"
        if render_test; then
            CHOSEN="${backend}"
            break
        fi
        echo "${backend} render testini geçemedi."
    done
    [ -n "${CHOSEN}" ] || die "Hiçbir render arka ucu (${CANDIDATES[*]}) render testini geçemedi.
  Ayrıntı için: bash colab/run.sh python colab/check_env.py"
    echo "export FD_RENDER_OK=1" >> "${ENV_FILE}"
    echo "Seçilen render arka ucu: ${CHOSEN}"
fi

# ---------------------------------------------------------------------------
# 7. Opsiyonel: ortamı Drive'a önbelleğe al
# ---------------------------------------------------------------------------
step "7/7 Ortam önbelleği"
if [ -z "${FD_ENV_CACHE}" ]; then
    echo "FD_ENV_CACHE ayarlı değil, atlanıyor."
elif [ -f "${FD_ENV_CACHE}" ]; then
    echo "Önbellek zaten var: ${FD_ENV_CACHE}"
else
    # Arşiv, derlenmiş mujoco-py eklentisini de içerir (site-packages içinde).
    # Boyutu birkaç GB olabilir (doğrulanmadı).
    mkdir -p "$(dirname "${FD_ENV_CACHE}")"
    tar -czf "${FD_ENV_CACHE}.tmp" -C "${MAMBA_ROOT_PREFIX}/envs" "${ENV_NAME}" \
        || die "Önbellek arşivi yazılamadı: ${FD_ENV_CACHE}"
    mv "${FD_ENV_CACHE}.tmp" "${FD_ENV_CACHE}"
    echo "Önbellek yazıldı: ${FD_ENV_CACHE}"
fi

trap - ERR
echo
echo "===== setup.sh başarıyla bitti: $(date) ====="
echo "Komut çalıştırmak için: bash colab/run.sh python <script>"
