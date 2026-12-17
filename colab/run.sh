#!/usr/bin/env bash
# FAIL-Detect ortamında komut çalıştırır: env.sh'ı yükler, sonra micromamba run.
# Colab'da her "!" hücresi yeni bir kabuk açtığı için ortam değişkenleri burada
# her seferinde yeniden yüklenir.
#
# Kullanım:  bash colab/run.sh python colab/check_env.py
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${PROJECT_DIR}/colab/env.sh"
if [ ! -f "${ENV_FILE}" ]; then
    echo "HATA: ${ENV_FILE} yok. Önce: bash colab/setup.sh"
    exit 1
fi
# shellcheck disable=SC1090
source "${ENV_FILE}"
exec micromamba run -n faildetect "$@"
