# Yerel kurulum: Windows + NVIDIA GPU (WSL2)

Bu belge, kendi bilgisayarında NVIDIA GPU'su olan ekip üyelerinin projeyi Colab yerine yerelde çalıştırması içindir. Amaç iki sayı ölçmek: **rollout/saat** ve **policy eğitiminin GPU'da çalışıp çalışmadığı**. Bu sayılar ROADMAP Faz 1'deki "Platform kararı"na girer.

> **Durum: Bu adımların hiçbiri yerelde denenmedi.** Aynı script'ler Colab'da (Ubuntu 24.04, Tesla T4) baştan sona çalıştı. Yerelde farklı bir şey çıkarsa hata mesajını ve üstündeki birkaç satırı ekiple paylaşın.

Neden WSL2: FAIL-Detect'in ortamı Windows'ta çalışmaz. mujoco-py Linux kütüphaneleri istiyor ve paralel ortamlar `fork` kullanıyor, Windows'ta `fork` yok. WSL2, Windows içinde gerçek bir Ubuntu çalıştırır ve GPU'yu da görür.

---

## 0. GPU uyumluluğu (önce bunu kontrol edin)

Ortam **PyTorch 1.12.1 + CUDA 11.6** kullanıyor ve bu sürüm eski. Yeni kartlar desteklenmeyebilir.

1. PowerShell'de çalıştırın: `nvidia-smi`. Tablonun üstünde kartın adı yazar.
2. Kartınıza göre:
   - **RTX 50 serisi (5060, 5070, 5080, 5090):** **Desteklenmiyor.** PyTorch 1.12 bu kartları tanımıyor. Bu belgeyle devam etmeyin; Colab kullanın.
   - **RTX 40 serisi (4060, 4070, 4080, 4090):** **Önce test edilmeli.** Bu sürümle çalışıp çalışmadığı doğrulanmadı. Kurulumu yapın; 5. adımdaki GPU testi kalırsa bu kartla eğitim yapılamaz. Rollout ölçümü yine de anlamlı olabilir, çünkü rollout'ta darboğaz CPU.
   - **RTX 20 / 30 serisi, GTX 16 serisi:** Sorun beklenmiyor (doğrulanmadı).
   - Daha eski kartlar: 5. adımdaki GPU testine bakın.
3. Bilgisayarın **çekirdek sayısını** da not edin (Görev Yöneticisi → Performans → CPU → "Mantıksal işlemciler"). Rollout hızını asıl bu belirliyor.

## 1. NVIDIA sürücüsü (Windows tarafında)

- Sürücü **sadece Windows'a** kurulur. WSL'in içine NVIDIA sürücüsü kurmayın; WSL, Windows'taki sürücüyü kullanır.
- NVIDIA'nın sitesinden ya da GeForce Experience / NVIDIA App'ten güncel sürücüyü kurun. Kurduktan sonra bilgisayarı yeniden başlatın.

## 2. WSL2 ve Ubuntu

1. PowerShell'i **yönetici olarak** açın ve çalıştırın:
   ```
   wsl --install -d Ubuntu-24.04
   ```
   Colab da Ubuntu 24.04 kullanıyor; script'ler bu sürümde denendi. 22.04 de muhtemelen çalışır (doğrulanmadı).
2. Bilgisayarı yeniden başlatın. Ubuntu ilk açılışta bir kullanıcı adı ve şifre ister. Bu şifreyi unutmayın, kurulumda `sudo` için sorulacak.
3. Ubuntu terminalinde GPU'nun göründüğünü kontrol edin:
   ```
   nvidia-smi
   ```
   Kartınızın adı görünmeli. Görünmüyorsa Windows sürücüsünü güncelleyin; `wsl --update` komutunu PowerShell'de çalıştırıp tekrar deneyin.
4. **Bellek ve çekirdek:** WSL varsayılan olarak bilgisayarın belleğinin yarısını kullanır. 8 paralel ortam için en az 16 GB önerilir (doğrulanmadı). Gerekirse Windows'ta `C:\Users\<kullanıcı>\.wslconfig` dosyası oluşturun:
   ```
   [wsl2]
   memory=24GB
   processors=16
   ```
   Değerleri kendi makinenize göre ayarlayın, sonra PowerShell'de `wsl --shutdown` çalıştırıp Ubuntu'yu yeniden açın. Ubuntu içinde `nproc` komutu WSL'in gördüğü çekirdek sayısını verir.

## 3. Repoyu klonlama

Bundan sonraki her şey **Ubuntu terminalinde** yapılır.

Repoyu WSL'in kendi dosya sistemine (`~`) klonlayın, **`/mnt/c/...` altına değil**. Windows diskine WSL'den erişim çok yavaştır ve symlink'lerde sorun çıkar.

```
sudo apt-get update && sudo apt-get install -y git
cd ~
git clone --recurse-submodules https://github.com/burakkcglu/robot-failure-detection.git
cd robot-failure-detection
```

- `--recurse-submodules`, FAIL-Detect'i de `third_party/FAIL-Detect` altına, sabitlenmiş commit'te (`b758e55`) indirir.
- Bu bayrağı unuttuysanız: `git submodule update --init`.
- Repo gizliyse GitHub erişim izni gerekir; Burak'tan isteyin. Şifre sorulursa GitHub şifresi değil, bir personal access token girilir.

## 4. Kurulum

```
bash colab/setup.sh
bash local/link_data.sh
```

- `setup.sh`, Colab'daki kurulumun aynısıdır. Yerelde farklı olanlar: apt komutları `sudo` ile çalışır (Ubuntu şifrenizi sorar), micromamba ve ortam `~/fd_micromamba` ve `~/fd_mamba` altına kurulur.
- 7 adım var. İlk çalıştırma uzun sürer (ortam indirmesi). Bir adım kalırsa script hangi adımda durduğunu yazar; tekrar çalıştırdığınızda kurulu adımlar atlanır.
- 6. adımın çıktısındaki iki satırı not edin:
  - `mujoco-py derleme tipi: gpu` ya da `cpu`
  - `Seçilen render arka ucu: egl` ya da `osmesa`
- `link_data.sh`, FAIL-Detect'in beklediği `data/robomimic` ve `data/outputs` klasörlerini projenin `data/` ve `results/` klasörlerine bağlar.

## 5. Veri setleri

Veri setleri GitHub'da yok (toplam 4.4 GB); kurulumdan sonra ayrıca indirilir.

**a) Kendiniz indirmek (önerilen):**
```
bash colab/download_data.sh
```
Can ve Square'i robomimic'ten indirip FAIL-Detect'in beklediği `image_abs.hdf5` biçimine dönüştürür ve `data/robomimic/datasets/<görev>/ph/` altına koyar. Colab'da çalıştı; yerelde denenmedi. İnternet hızına göre bir süre alır. Dosya zaten varsa atlar, yarıda kalırsa tekrar çalıştırılabilir.

**b) Yedek: Enes'in Drive'ından kopyalamak.** İndirme bir sebeple çalışmazsa, Enes'ten `robotic_project/data/robomimic/datasets` klasörünü sizinle paylaşmasını isteyin. İki dosya gerekiyor:
- `can/ph/image_abs.hdf5` (1.9 GB)
- `square/ph/image_abs.hdf5` (2.5 GB)

Tarayıcıdan Windows'a indirin, sonra Ubuntu'da doğru yere kopyalayın (`<kullanıcı>` Windows kullanıcı adınız):
```
mkdir -p data/robomimic/datasets/can/ph data/robomimic/datasets/square/ph
cp "/mnt/c/Users/<kullanıcı>/Downloads/image_abs.hdf5" data/robomimic/datasets/can/ph/
```
Square için aynısını yapın. Drive iki dosyayı aynı adla indirdiği için birini indirip kopyaladıktan sonra diğerine geçin. Aynı klasörde `image_abs.hdf5.zarr.zip` varsa onu da kopyalayın; ilk eğitimdeki önbellek oluşturma adımını atlatır.

Kontrol için `bash local/link_data.sh` komutunu tekrar çalıştırın: iki dosya için de "Veri seti var" yazmalı.

## 6. Ortam testi

```
bash colab/run.sh python colab/check_env.py
```

Dört test de `GEÇTİ` olmalı: `gpu`, `mujoco`, `can_env`, `render`. `gpu` testi kalırsa (özellikle RTX 40'ta) bu kartla PyTorch 1.12 çalışmıyor demektir; çıktıyı ekiple paylaşın.

## 7. Duman testi

```
bash colab/smoke_test.sh
```

Kısa bir policy eğitimi, `save_data`, logpZO eğitimi, 4 rollout ve FunctionalPredictor kontrolü yapar. Policy kötü olacak, rollout'ların başarısız olması beklenen bir durum. En sonda `===== Duman testi bitti =====` görünmeli.

Her aşama `<<< train bitti: N s` gibi bir satırla biter. Bu satırları not edin.

## 8. Verim ölçümü

Rollout aşamasını farklı paralel ortam sayılarıyla çalıştırın: 1, 2, 4, 8 ve `nproc`'un verdiği sayı.

```
N_ENVS=1 N_ROLLOUTS=2 bash colab/smoke_test.sh rollout
for n in 2 4 8 $(nproc); do N_ENVS=$n N_ROLLOUTS=$n bash colab/smoke_test.sh rollout; done
```

- `nproc` 8 ise son ölçüm tekrar eder; sorun değil.
- `nproc` çok büyükse (ör. 32) ve bellek yetmezse o ölçüm kalabilir. Hata mesajını not edip bir alt sayıyla deneyin.
- Her ölçüm yaklaşık 3–4 dakika sürer (Colab'daki süre).

## 9. EGL denemesi

Colab'da mujoco-py CPU sürümü olarak derlendi ve render OSMesa ile, yani CPU'da yapılıyor. Yerelde GPU ile render (EGL) çalışırsa rollout hızlanabilir.

- `setup.sh`, mujoco-py GPU sürümü olarak derlenmişse **EGL'yi kendiliğinden dener**. 4. adımda not ettiğiniz satırlar sonucu söyler.
- Derleme tipi `cpu` çıktıysa EGL bu kurulumla denenemez (`FD_FORCE_RENDER=egl` bu durumda bilerek hata verir). Bunu not etmeniz yeterli.
- Derleme tipi `gpu` ama seçilen arka uç `osmesa` ise EGL denendi ve kaldı. EGL'yi tekrar zorlamak için:
  ```
  rm colab/env.sh
  FD_FORCE_RENDER=egl bash colab/setup.sh
  ```
  Kalırsa `rm colab/env.sh && bash colab/setup.sh` ile OSMesa'ya dönün.
- WSL2'de EGL'nin NVIDIA ile çalışıp çalışmadığı doğrulanmadı.

## 10. Sonuçları gönderme

Şu komutun çıktısını ekip kanalına gönderin:

```
nvidia-smi --query-gpu=name --format=csv,noheader; nproc; free -g | head -2
for f in results/smoke/rollout_*/summary.json; do echo "== $f"; cat "$f"; echo; done
```

Ayrıca şunları ekleyin:
- 7. adımdaki `<<< ... bitti: N s` satırları
- 4. adımdaki derleme tipi ve render arka ucu
- `check_env.py`'nin özet satırları

Bu sonuçlar ROADMAP Faz 1'deki "Platform kararı" listesine yazılır.

## Sık karşılaşılabilecek durumlar

- **Uyku modu:** Uzun işler (rollout toplama, eğitim) sırasında bilgisayar uykuya geçerse iş durur. Windows güç ayarlarında uykuyu kapatın.
- **WSL'in kapanması:** Ubuntu terminalini kapatmak, içinde çalışan işi de bitirebilir. Uzun işler için `tmux` kullanın: `sudo apt-get install -y tmux`, sonra `tmux` içinde komutu çalıştırın.
- **Disk:** Ortam ve veri setleri birlikte yaklaşık 15–20 GB yer kaplar (doğrulanmadı).
