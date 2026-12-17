# Yol Haritası: Aksiyon ve Geçmiş Farkında Çalışma Zamanı Hata Tespiti

Kaynak: `Project Proposals - Second Round/proposal_revised.tex` ve `third_party/FAIL-Detect` reposunun (commit `b758e55`) okunarak incelenmesi ve Faz 1'de Colab'da yapılan kurulum, duman testi ve verim ölçümü. Bu harita tarihsizdir ve koda odaklanır.

Bu belgedeki repo yolları aksi belirtilmedikçe `third_party/FAIL-Detect/` köküne göredir. `third_party/` içinde hiçbir dosya değiştirilmez; gerekli parçalar `sys.path` üzerinden import edilir.

## Ekip ve sorumluluklar

Proposal'daki görev dağılımı:

- **Kudret Yenice:** policy'yi eğitip dondurma, kamera ve sürtünme koşulları, logpZO-S için zamansal kodlayıcının (GRU) tasarımı ve eğitimi. Fazlar: 2, 3, 5 (GRU kısmı).
- **Enes Yemenli:** logpZO-A ve K-örnek protokolü, aksiyonların yürütülmeden önce loglanması, orijinal logpZO ve RND baz çizgileri, RQ1 analizi. Fazlar: 4 (policy wrapper ve aksiyon loglama), 6.
- **Burak Koçoğlu:** logpZO-T, conformal kalibrasyon, güven aralıkları ve eşleştirilmiş değerlendirme, RQ2 ve RQ3 analizi. Fazlar: 5 (-T kısmı), 7, 8.
- **Ortak:** onset etiketleme kurallarını birlikte yazmak ve ortak alt kümeyi bağımsız etiketlemek (Faz 9). Faz 1 (ortam) ve Faz 4'teki rollout toplayıcının geri kalanı ortak iştir.

Katkılar issue atamaları, commit'ler ve deney kayıtlarıyla takip edilir.

## 0. Hedef özeti

Yalnızca başarılı rollout'larla eğitilip kalibre edilen akış tabanlı (flow) bir anomali skorunun (logpZO) şu eklemelerle daha iyi hata yakalayıp yakalamadığını test ediyoruz:

- **RQ1:** Policy'nin önerdiği aksiyonlar (K=4 örneğin ortalaması) eklenince, benzer yanlış alarm oranında tespit iyileşiyor mu? (logpZO ve logpZO-A)
- **RQ2:** Geçmişi 2 gözlemden 8 gözleme çıkarmak işe yarıyor mu? Aynı uzunlukta GRU özeti, gözlemleri üst üste yığmaktan (stacking) daha iyi mi? (logpZO, logpZO-T, logpZO-S)
- **RQ3:** Kamera ve sürtünme kayması altında tespit ve yanlış alarm oranları nominal koşula göre nasıl değişiyor?

Skor varyantları:

- **logpZO:** 2 gözlem, yığılmış, aksiyon yok. Eşleştirilmiş baz çizgisi.
- **logpZO-A:** 2 gözlem, yığılmış, K aksiyon örneği dahil.
- **logpZO-T:** 8 gözlem, yığılmış. Ek görsel geçmişe PCA uygulanır.
- **logpZO-S:** 8 gözlem, dondurulmuş GRU ile özetlenir. Son 2 gözlem ayrıca eklenir.
- **logpZO-HA (opsiyonel):** T ve S'den hangisi daha iyiyse o geçmiş kodlaması, artı K aksiyon.

Temel ilke: simülasyon **bir kez** koşulur ve her şey loglanır. Bütün dedektörler aynı önbellek üzerinde offline eğitilip değerlendirilir. Yeni bir varyant eklemek yeni simülasyon gerektirmez.

---

## Repo bulguları özeti

### Policy ve gözlemler

- **Görsel embedding:** Dedektör, policy'nin kendi `obs_encoder`'ını kullanır (robomimic, group norm, 76x76 sabit kırpma). Kaynak: `diffusion_policy/policy/flow_unet_hybrid_image_policy.py:118-146`.
  - Dedektör girdisi `global_cond = obs_feature_dim x n_obs_steps` (`:151`, `:280`). Repoda bu değer 274 olarak sabit yazılmış (`UQ_test/eval_load_baseline.py:30`), yani adım başına 137 boyut.
  - 137 boyutun iki kamera ve propriosepsiyon arasında nasıl bölündüğü kodda açık değil.
- **Gözlem içeriği:** `agentview_image` ve `robot0_eye_in_hand_image` (84x84), `robot0_eef_pos` (3), `robot0_eef_quat` (4), `robot0_gripper_qpos` (2).
- **Aksiyon tahmini:** `action_pred` şekli (B, 16, 10) ve normalize edilmemiş halde döner.
  - Çalıştırılan dilim `action_pred[:, 1:9]`'dur. Başlangıç `To-1 = 1` olduğu için 0:8 değildir (`flow_unet_hybrid_image_policy.py:308-314`).
  - 10 boyut: config'te `abs_action: true` ve `rotation_6d` ayarlı.
- **Örnekleme:** `conditional_sample` gürültüyü `torch.randn(generator=None)` ile üretir (`:203-207`). Sorgu başına seed desteği yoktur, sadece global seed vardır (`UQ_test/eval_together.py:20`).
  - Aynı gözlem için çoklu örnek mekanizması zaten var: `policy.num_rep` ile `repeat_interleave` (`:295-298`). Repo bunu STAC baz çizgisi için 256 örnekle kullanıyor.
- **Inference adımı:** flow policy değerlendirmede **1 adımla** çalışır (`UQ_test/eval_together.py:36-45`). Config'teki değer 100'dür ama değerlendirmede ezilir.

### Ortam ve koşullar

- **Kamera kayması:** yalnızca `agentview` kamerası x ekseninde +0.1 m kaydırılır (`diffusion_policy/env/robomimic/robomimic_image_wrapper.py:62-73`). Bilek kamerası değişmez.
  - Kayma bölüm ortasında bir kez uygulanır. Koşul `actual_t >= modify_t`; `modify_t` Square için 50, Can için 15 (`eval_together.py:115`).
  - Koşul sadece sorgu sınırlarında, yani 8 adımda bir kontrol edilir (`diffusion_policy/env_runner/robomimic_image_runner_FAIL-Detect.py:337-342`). Bu yüzden kayma pratikte Square'de 56., Can'de 16. adımda başlar.
  - Chunk sonunda kayma geri alınır (`:503-504`).
- **Sürtünme:** repoda yok. `DynamicsModder` import edilmiş ama kullanılmıyor (`robomimic_image_wrapper.py:8`).
- **Bölüm sonu:** `MultiStepWrapper`, `done` olan bir ortamı artık adımlamaz (`diffusion_policy/gym_util/multistep_wrapper.py:106`).
  - Runner ise bütün ortamlar bitene kadar döngüye devam eder ve biten ortamlarda donmuş gözlem üzerinden skor üretmeyi sürdürür (`robomimic_image_runner_FAIL-Detect.py:334`, `:476`). Böylece bütün skor dizileri aynı uzunlukta olur: `max_steps / 8 = 50` sorgu.
  - Başarı anında `done` sinyalinin gelip gelmediği robomimic paketine bağlı ve repoda görülemiyor.
- **Ufuk ve seed'ler:** `max_steps: 400`, `test_start_seed: 100000`. Değerlendirmede `n_envs` en fazla 50 (`eval_together.py:66-69`).

### Dedektörler, kalibrasyon ve değerlendirme

- **Orijinal logpZO:** `UQ_baselines/logpZO/train.py`.
  - Ağ: CFM'in 1D UNet'i (`UQ_baselines/CFM/net_CFM.py`: `down_dims` 256/512/1024, giriş kanalı 10).
  - Eğitim: 200 epoch, batch 128, Adam, lr 1e-4.
  - Konvansiyon: t=0'da veri, t=1'de gürültü, `v = gürültü - veri`. Zaman x100 ile ayrık hale getirilir.
  - Skor fonksiyonu: `UQ_test/eval_load_baseline.py:134-148` (`logpZO_UQ`): `z = x + f(x, 0)`, `s = ||z||²`. Bu fonksiyonda kullanılmayan bir `action_pred` birleştirme parametresi var.
- **Eğitim verisi:** Orijinal dedektörler **demo verisiyle** eğitilir, policy rollout'larıyla değil. `save_data.py` → `diffusion_policy/workspace/train_diffusion_unet_hybrid_workspace_get_data.py:70-96`: X = demo gözlemlerinin `obs_encoder` çıktısı, Y = normalize edilmiş demo aksiyonları.
- **UNet giriş kısıtı:** girdi `adjust_xshape` ile (N, uzunluk, 10) biçimine getirilir. Uzunluk 4'ün katı olacak şekilde sıfırla doldurulur (`UQ_baselines/data_loader.py:2-15`). Örneğin 274 → 280 → 28 satır.
- **RND:** `UQ_baselines/RND/net.py` (eğitilen tahminci ve dondurulmuş rastgele hedef UNet; girdi aksiyon (16x10), koşul gözlem) ve `RND/train.py`.
  - Eğitim normalize edilmiş demo aksiyonlarıyla yapılıyor. Runtime'da ise normalize edilmemiş `action_pred` veriliyor (runner `:439`, policy `:309`). Bu olası bir normalizasyon uyumsuzluğu.
- **PCA + k-means:** `UQ_baselines/PCA_kmeans/` (64 küme, gömme boyutları sabit yazılmış).
- **Kalibrasyon:** `UQ_test/timeseries_cp/methods/functional_predictor.py:83-144` (`get_one_sided_prediction_band`, Tfunc modülasyonu).
  - Bant genişliği interpolasyonlu `np.quantile(1-α)` ile hesaplanıyor. Sonlu örnek satırı yorum satırına alınmış (`:131-135`).
  - Kullanım: `UQ_test/plot_with_CP_band.py:187-272`. İlk `num_train + num_cal` (300 + 700) rollout'un başarılıları kalibrasyona gider. OOD için ID bandı yeniden kullanılır (`:193-199`). α sabit yazılmış: Square flow için 0.025 (`:330-341`).
- **Evaluator:** `UQ_test/eval_together.py` ve `robomimic_image_runner_FAIL-Detect.py`.
  - Skorlar rollout sırasında online hesaplanır. 6 baz çizgisinin hepsi eğitilmiş olmalıdır (`eval_together.py:96-113`).
  - Her sorguda 256 STAC örneği üretilir.
  - JSON'a sadece skor dizileri ve başarı yazılır. Gözlem ve aksiyon önbelleği tutulmaz.

### Yeniden kullanım kararı

- **Olduğu gibi import edilecekler:** `net_CFM.get_unet`, `adjust_xshape`, `RNDPolicy`, `PCAKMeansNet`, `FunctionalPredictor` içindeki modülasyon ve ortalama mantığı, `create_env`, `RobomimicImageWrapper`, `MultiStepWrapper`, `eval_together.get_policy`'deki checkpoint yükleme mantığı ve policy eğitimi için `train.py`.
- **Kendimiz yazacaklarımız:**
  - rollout toplayıcı (evaluator yerine)
  - seed'li K-örnek `predict_action`
  - 8 adımlık gözlem tamponu
  - sürtünme modifikatörü
  - kendi dedektör eğitim döngülerimiz (repodaki scriptler sabit, çalışma dizinine göre göreli yollara bağlı)
  - sonlu örnek quantile ile bant
  - metrikler, Wilson aralıkları ve bootstrap

## Proposal ile çelişkiler ve dikkat edilecekler

1. **Dedektör eğitim verisi:** Repo logpZO'yu demo verisiyle eğitir, proposal başarılı policy rollout'larını öngörür. Dolayısıyla "yazarların logpZO'su" (demo verisi, repo ön işlemesi) ile "eşleştirilmiş logpZO" (fit rollout'ları) farklı verilerle eğitilmiş olur. Raporda bu fark açıkça yazılmalı.
2. **Quantile:** Repo interpolasyonlu `np.quantile` kullanır, proposal sonlu örnek conformal quantile diyor. Kendi bant kodumuzda `ceil((n+1)(1-α))`'ıncı değer kullanılır.
3. **α:** Repo Square flow için α=0.025 kullanır. Proposal'da ana sonuç α=0.05; tarama {0.025, 0.05, 0.075, 0.10}.
4. **Örnek sayısı:** Repo 300/700 fit/kalibrasyon ve 2000 rollout ile çalışır, proposal 80/90 öngörür. Küçük kalibrasyon setinde bant daha oynak olabilir.
5. **Hazır checkpoint yedeği:** Proposal'ın yedek planındaki "yayınlanmış Diffusion Policy Square checkpoint'i" bu repoda yok. Orijinal diffusion_policy projesinin checkpoint'lerinin bu kodla uyumlu olup olmadığı doğrulanmadı.
6. **RND normalizasyonu:** Repoda RND normalize edilmiş aksiyonla eğitilip normalize edilmemiş aksiyonla sorgulanıyor. Bizim RND'mizde eğitim ve test aynı normalizasyonu kullanmalı. Bu fark raporda baz çizgisi notu olarak yazılır.
7. **Geçmiş uzunluğu:** Policy 2 gözlem kullanıyor ve `MultiStepWrapper` 2 gözlem döndürüyor. 8 gözlemlik geçmiş için toplayıcıda kendi tamponumuz gerekli.
8. **Kamera kayması zamanı:** Kayma bölüm başında değil, Square'de 56., Can'de 16. adımda başlar. Proposal'daki "kameranın değiştiği gerçek adımı kaydet" ilkesiyle uyumlu, ama kayma öncesi sorgular ID gibi davranır.
9. **Doğrulanamayanlar:** Proposal'daki %62 ve %44 tespit oranları makaleden geliyor, repodan doğrulanamaz.

---

## Önerilen dizin yapısı

```
project/
  ROADMAP.md
  third_party/FAIL-Detect/      # upstream klon, hiç değiştirilmez
  fd_imports.py                 # third_party yollarını sys.path'e ekleyen tek yardımcı
  configs/
    conditions.yaml             # nominal / camera / friction parametreleri (kilitlenmiş)
    splits.yaml                 # seed aralıkları: fit, calib_band, calib_quant, pilot, test_id, test_shift
    variants.yaml               # logpZO, -A, -T, -S, -HA özellik tanımları
  collect/
    envs.py                     # koşul uygulayıcılar (kamera kayması, sürtünme)
    policy_wrapper.py           # K örnek, seed'li generator, action_pred yakalama
    rollout.py                  # tek rollout -> önbellek dosyası
    run_collection.py           # paralel toplama sürücüsü
  data/                         # rollout önbellekleri (git dışı)
  features/
    build.py                    # önbellekten varyant girdisi x_t üretimi
    pca.py
    gru_encoder.py              # öz-denetimli eğitim ve dondurma
  detectors/
    flow_score.py               # flow-matching dedektörü ve tek adımlı skor
    rnd.py                      # RND baz çizgisi
    kmeans_pca.py               # opsiyonel
  calibration/
    functional_band.py          # tek taraflı fonksiyonel conformal band (sonlu örnek)
  eval/
    metrics.py                  # TPR/FPR/BA, Wilson, paired bootstrap
    onset.py                    # onset etiketleri, Fleiss kappa, alarm-onset farkı
    timing.py                   # sorgu başına izleme süresi
  scripts/
    make_report_figures.py      # RQ1-3 tabloları ve grafikleri
  results/                      # skorlar, bantlar, metrikler
```

Upstream kodda değişiklik gerekirse `third_party` içinde yapılmaz. Bunun yerine bizim tarafta alt sınıf ya da wrapper yazılır.

---

## Faz 1: Ortam ve uçtan uca duman testi

**Amaç:** Can görevinde şu zincirin baştan sona bir kez çalıştığını görmek: policy eğitimi, repodaki `save_data.py` ile demo özelliklerinin çıkarılması, orijinal logpZO'nun eğitilmesi ve rollout'larda logpZO skoru. Ayrıca rollout verimini ölçmek.

Kapsam dışı olanlar:
- **Kalibrasyon:** Duman testi policy'si başarılı rollout üretmeyeceği için anlamlı bir band kalibre edilemez. Gerçek kalibrasyon Faz 7'de. Faz 1'de yalnızca repodaki `FunctionalPredictor`'ın ortamda çalıştığı kontrol edilir (`smoke_test.sh calib_check`).
- **Proposal'daki loglama:** 8 adımlık geçmiş, K=4 aksiyon örneği ve sorgu başına seed. Bunlar Faz 4'ün işi.

Yapılacaklar:

1. **Platform: Google Colab Pro** (Linux, T4/L4/A100 GPU). Yerelde GPU yok; yerel makine sadece kod yazmak için kullanılır. Native Windows zaten uygun değil:
   - mujoco-py Linux paketlerine ihtiyaç duyuyor (`conda_environment.yaml` içindeki yorum).
   - `AsyncVectorEnv` fork'a dayanıyor (`diffusion_policy/gym_util/async_vector_env.py:99`), Windows'ta fork yok.
   - pytorch3d'nin conda'da Windows paketi bulunmadığı biliniyor (bu bilgi repodan değil).
   Ekip üyelerinden GPU'su olanlar için yerel Linux (WSL2) kurulumu `SETUP_LOCAL.md`'de; hangi platformun kullanılacağı aşağıdaki "Platform kararı" bölümünde.
2. **Kurulum `colab/` klasöründeki dosyalarla yapılır.** Hepsi Colab'da (Ubuntu 24.04) çalıştırıldı ve çalışıyor.
   - `colab/setup.ipynb`: her oturumda baştan sona çalıştırılır. Drive'ı bağlar, proje kodunu private GitHub reposundan `/content/project`'e klonlar (token Colab Secrets'tan, `GITHUB_TOKEN`; ayrıntılar `colab/README.md`'de) ve FAIL-Detect submodule'ünü `b758e55`'te çeker. Yedek yol olarak kod Drive'daki `MyDrive/robotic_project/project` kopyasından da alınabilir (`CODE_SOURCE = 'drive'`). Ardından `data/` ve `results/` klasörlerini Drive'a bağlar, ardından kurulum, veri seti ve ortam testi adımlarını çalıştırır.
   - `colab/setup.sh`, 7 adım:
     - apt paketleri: Ubuntu 24.04 adlarıyla (`libgl1`, `libglx-mesa0`, `libegl1`, `libosmesa6-dev`, `libglew-dev`, `libglfw3`/`libglfw3t64`, `patchelf` vb.). Kaldırılan `libgl1-mesa-glx` artık kullanılmıyor; her paket için alternatif adlar deneniyor.
     - `~/.mujoco/mujoco210` altına MuJoCo 2.1.
     - micromamba ve `conda_environment.yaml`'dan `faildetect` ortamı (Python 3.9, PyTorch 1.12.1, cudatoolkit 11.6). pip'in `mujoco` paketi `colab/pip_constraints.txt` ile `>=2.3.1.post1,<2.4` aralığında ve yalnızca hazır wheel olarak kuruluyor; yeni sürümler Python 3.9 için kaynaktan derlenmeye çalışılıp başarısız oluyordu.
     - Cython < 3 kontrolü, mujoco-py derlemesi ve render arka ucu seçimi.
     - Bir adım başarısız olursa script adımı, satırı ve komutu yazıp durur. Yeniden çalıştırılabilir; kurulu olan adımları atlar. Kurulu ortam istenirse Drive'a tar olarak önbelleğe alınır (`USE_ENV_CACHE`); sonraki oturumlarda kurulum bu arşivden açılır.
   - `colab/run.sh`: komutları `micromamba run -n faildetect` içinde, `colab/env.sh`'taki ortam değişkenleriyle çalıştırır. Projenin bütün Python komutları bu yoldan çalışır.
   - `colab/check_env.py`: GPU, mujoco-py import'u, Can ortamının kurulup reset edilmesi ve agentview'dan 84x84 render. Her test için GEÇTİ/KALDI yazar.
3. **Headless rendering:** runner `render_offscreen=True` ile çalışır (`robomimic_image_runner_FAIL-Detect.py:35`). `setup.sh` mujoco-py'nin hangi sürümle derlendiğine bakar (GPU ya da CPU sürümü). GPU sürümüyse önce EGL'yi, kalırsa OSMesa'yı dener; CPU sürümüyse doğrudan OSMesa kullanır. Seçimi `colab/env.sh`'a yazar ve render testine 300 s zaman sınırı koyar.
   - **Colab'da doğrulanan:** mujoco-py CPU sürümü olarak derlendi (`cymj_..._linuxcpuextensionbuilder_39.so`). Bu sürümle EGL render testi takıldı, OSMesa çalıştı. Colab'da render OSMesa ile yapılıyor.
   - OSMesa render'ı CPU'da yaptığı için rollout verimini doğrudan etkiliyor (Durum bölümündeki ölçüm). GPU sürümü derlemenin Colab'da neden olmadığı açık kalanlarda.
4. **GPU uyumu:** `check_env.py` GPU ve CPU'daki matris çarpımı sonuçlarını karşılaştırarak uyumu kabaca kontrol eder.
   - **T4 (sm_75): doğrulandı.** Kurulum, `check_env.py` ve duman testinin tamamı T4'te çalıştı.
   - A100 (sm_80): sorun beklenmiyor, denenmedi.
   - L4 (sm_89): PyTorch 1.12.1 + cu116 ile çalışıp çalışmadığı doğrulanmadı. Rollout'ta darboğaz GPU olmadığı için L4'e ihtiyaç da yok; T4 yeterli.
5. **Veri setleri** (`colab/download_data.sh`, Drive'a bir kez indirilir; dosya varsa atlanır):
   - Diffusion Policy README'sinde `image_abs.hdf5` için doğrudan indirme komutu yok. Proje sitesinde yalnızca 78 GB'lık `robomimic_image.zip` var.
   - **Birincil yol:** robomimic 0.2.0'ın `download_datasets.py` scriptiyle `ph/image.hdf5` indirilir. Ardından FAIL-Detect'teki `diffusion_policy/scripts/robomimic_dataset_conversion.py` ile `image_abs.hdf5`'e çevrilir (dönüştürme render gerektirmiyor).
   - **Yedek yol:** `remotezip` ile 78 GB'lık zip'ten yalnızca ilgili dosyalar çıkarılır.
   - **Durum:** Birincil yol Colab'da çalıştı. Drive'daki dosyalar: Can 1.9 GB, Square 2.5 GB. Yedek yol hiç denenmedi.
6. **Colab'a özgü kısıtlar:**
   - **Oturum süresi ve kopmalar:** uzun işler (policy eğitimi, rollout toplama) kaldığı yerden devam edebilmeli. Checkpoint'ler ve önbellekler `results/` ve `data/` üzerinden doğrudan Drive'a yazılır. FAIL-Detect'in `data/outputs` klasörü de Drive'daki `results/fd_outputs`'a bağlıdır.
   - **Paralellik:** Colab'ın vCPU sayısı az, bu yüzden `n_envs` bu sayıya göre seçilir. Repodaki varsayılan 28 ile 50 arasında, ki bu Colab için fazla.
   - **Drive G/Ç:** Drive'a çok sayıda küçük dosya yazmak yavaş olabilir. Rollout önbelleği rollout başına tek dosya olarak tasarlandı (Faz 4); gerekirse önce yerel diske yazılıp toplu olarak taşınır.
7. **Duman testi** (`colab/smoke_test.sh`): Can'de birkaç epoch'luk policy eğitimi (`train.py`), `save_data.py` ile demo özelliklerinin çıkarılması, orijinal logpZO eğitimi, birkaç rollout ve `FunctionalPredictor` kontrolü (`calib_check`).
8. **Verim ölçümü:** Colab'da GPU tipi başına saatte kaç rollout toplandığı ve kaç paralel ortamın açılabildiği ölçülür. Bütçe bu sayıya göre seçilir (Faz 3).

**Durum: tamamlandı.**

- **Kurulum tamamlandı.** Colab'da (Ubuntu 24.04) `check_env.py`'nin dört testi de geçti: GPU, mujoco-py, Can ortamı ve render. Render OSMesa ile yapılıyor.
- **Duman testi:** Eğitim → `save_data` → logpZO → rollout zinciri Can'de çalıştı ve skor dizileri ile `scores.png` üretildi. Policy 2 kısa epoch eğitildiği için bütün rollout'lar başarısız oldu ve 400 adımın sonuna kadar sürdü. Bu, beklenen bir durum.
- **Verim ölçümü** (Can, Tesla T4, 8 vCPU, OSMesa, her rollout 400 adım/50 sorgu):

  | Paralel ortam | Rollout | Süre | Rollout/saat | `env.step` (8 aksiyon, medyan) | Policy + skor (sorgu, medyan) |
  |---|---|---|---|---|---|
  | 1 | 2 | 173 s | 41.6 | 1.60 s | 0.10 s |
  | 2 | 4 | 190 s | 75.6 | 1.75 s | 0.14 s |
  | 8 | 8 | 186 s | 154.8 | 3.45 s | 0.16 s |

- **Darboğaz CPU, GPU değil.** Sorgu süresinin %92–96'sı `env.step`'te geçiyor, yani fizik simülasyonu ve OSMesa render'ında. Policy ve logpZO GPU'da sorgu başına yalnızca 0.1–0.16 s tutuyor. 2 ortama kadar ölçeklenme neredeyse doğrusal. 8 ortamda adım süresi iki katına çıkıyor ve verim tek ortamın yaklaşık 3.7 katında kalıyor.
- **Pratik sonuç:** Rollout toplamada belirleyici olan vCPU sayısı, GPU tipi değil. Toplama için `n_envs` = vCPU sayısı (8) kullanılacak.
- **Ölçümün sınırları:**
  - Her ayar 1–2 paralel grup ve az rollout ile ölçüldü.
  - 8'den fazla ortam denenmedi.
  - Başarılı rollout'lar erken biterse gerçek verim daha yüksek olur. Bu, başarıda `done` gelip gelmediğine bağlı ve henüz açık.
  - Faz 4'teki K=4 örnek GPU tarafını büyütecek. Ama GPU zaten darboğaz değil.
  - Square'deki verim ölçülmedi.
- **`calib_check`:** GEÇTİ. Repodaki `FunctionalPredictor` faildetect ortamında import edildi ve rollout skorları üzerinde hatasız çalıştı. Bu sadece bir bağımlılık kontrolü; gerçek kalibrasyon Faz 7'de.
- **Kaydedilmeyen:** `train` aşamasının süresi. Duman testi eğitimi 2 epoch × 100 batch'ten ibaret olduğu ve epoch başına rollout da içerdiği için zaten epoch süresi tahmini için uygun değildi. Epoch başına süre Faz 2'deki ilk Square eğitiminde ölçülecek.

**Faz 1 tamamlandı.** Bitti kriterinin dört maddesi de karşılandı.

**Bitti kriteri:** `check_env.py` dört testi de geçiyor, Can'de orijinal logpZO uçtan uca çalışıyor, en az bir skor grafiği üretiliyor ve rollout/saat değeri (GPU tipi ve render arka ucuyla birlikte) biliniyor.

### Platform kararı

**Faz 1 bulgusu:** İki ana iş farklı kaynaklara bağlı.
- **Rollout toplama:** darboğaz CPU. Sorgu süresinin %92–96'sı `env.step`'te (fizik simülasyonu ve render) geçiyor. Kriter: tam ufukta (400 adım) ölçülen rollout/saat ve bunu belirleyen çekirdek sayısı. GPU tipi neredeyse fark etmiyor.
- **Policy eğitimi:** darboğaz GPU. Kriter: GPU'nun desteklenmesi (PyTorch 1.12.1 + cu116) ve epoch başına süre.

**Diğer kriterler:**
- **Güvenilirlik:** Colab oturumları kopabilir ve süre sınırı var. Yerel makine ise gece boyunca açık kalabilmeli; uyku modu, Windows güncellemesi ve WSL'in kapanması işi yarıda keser. Her iki durumda da toplayıcı ve eğitim kaldığı yerden devam edebilmeli.
- **Maliyet:** Colab compute unit tüketimi. Rollout toplama GPU'yu neredeyse boşta bekletiyor, yani pahalı bir GPU seçmek compute unit israfı. Rollout için T4 yeterli.

**Referans ölçüm:** Colab, Tesla T4, 8 vCPU, OSMesa, Can: 8 ortamla 154.8 rollout/saat (ayrıntılar yukarıdaki Durum tablosunda). Ekip ölçümleri `SETUP_LOCAL.md`'deki adımlarla aynı koşulda (Can, 400 adım) yapılıp buraya eklenir:
- Colab T4: 8 ortam, 154.8 rollout/saat, OSMesa (ölçüldü)
- Kudret: makine ____, GPU ____, çekirdek ____, en iyi `n_envs` ____, rollout/saat ____, render ____
- Enes: yerel GPU yok, Colab kullanır
- Burak: makine ____, GPU ____, çekirdek ____, en iyi `n_envs` ____, rollout/saat ____, render ____

**Kural:**
- **Bütün rollout toplama tek platformda yapılır.** Fit, kalibrasyon, ID testi ve kaymalı koşulların hepsi aynı makine türü, aynı render arka ucu ve aynı kurulumla toplanır. Platformlar arası farkların (render, sayısal farklar, sürümler) koşul farklarıyla karışmasını önlemek için.
- **Policy eğitimi başka bir platformda yapılabilir.** Checkpoint dosya olarak taşınır ve hash'i `results/policy.json`'a yazılır (Faz 2). Rollout platformunda checkpoint'in değerlendirmesi yeniden yapılır.

**Karar:** ____ (rollout platformu), ____ (eğitim platformu)
**Son tarih:** ____

---

## Faz 2: Policy checkpoint'i

**Amaç:** Square için dondurulmuş, başarı oranı bilinen tek bir policy.

Eğitim Colab'da (GPU), kod GitHub'dan çekilir, checkpoint'ler Drive'daki `results/` altına yazılır. Hepsi `colab/phase2_train.ipynb` ile sırayla çalıştırılır.

**Repodaki eğitim döngüsünden çıkan kısıtlar** (`diffusion_policy/workspace/train_diffusion_unet_hybrid_workspace.py`, değiştirilmeden):
- Eğitim içi rollout `epoch % rollout_every == 0` ile yapılır (`:214`), yani epoch 0'da her zaman bir rollout var. Kapatılamaz, sadece ucuzlatılabilir.
- Config varsayılanları: 800 epoch, 50 epoch'ta bir rollout, `test_mean_score`'a göre en iyi 5 checkpoint. Checkpoint epoch'u rollout epoch'una denk gelmezse eğitim `KeyError: 'test_mean_score'` ile durur (duman testinde görüldü, `diffusion_policy/common/checkpoint_util.py:25`). `checkpoint.topk.k=0` iken bu anahtara hiç bakılmaz (`:23`).
- Resume, `training.num_epochs` kadar **daha** eğitir (yerel sayaç, `:153`). Cosine LR'nin toplam adımı da `num_epochs`'tan hesaplanır (`:88-97`). Kalan epoch'u `num_epochs` olarak vermek LR eğrisini değiştirirdi.
- `latest.ckpt` epoch sayacı artırılmadan kaydedilir; repodaki haliyle resume son epoch'u bir kez daha eğitir.

Yapılacaklar:

1. **Pilot seed'ler** (`configs/splits.yaml`, okuyucu ve kesişme kontrolü `configs/splits.py`, test `tests/test_splits_metrics.py`): `pilot_select` = [500000, 500500) checkpoint seçimi için, `pilot_confirm` = [500500, 501000) dondurulan checkpoint'in raporlanan başarı oranı için. Repo test aralığı (100000'den başlayan) ayrılmış aralık olarak tutulur ve kesişme kontrol edilir. Diğer split'ler Faz 3'te eklenir.
2. **Eğitim** (`colab/train_policy.sh` + `colab/train_policy.py`): `image_square_ph_visual_flow_policy_cnn.yaml`, sabit `training.seed` (varsayılan 42), ayarlar Hydra komut satırından. Launcher repodaki `train.py`'yi import eder ve workspace modülünde bizim tarafta üç yama yapar:
   - `get_scheduler`: LR'nin toplam adımı her zaman `batch/epoch × TARGET_EPOCHS`. Böylece `num_epochs` bu oturumda koşulacak epoch olabilir ve resume LR eğrisini değiştirmez.
   - Epoch sonu kancası (`JsonLogger.log`; epoch sonu kaydı `val_loss` içeren tek kayıt, bu yüzden `val_every=1` zorunlu): epoch süresi, `KEEP_EVERY`'de bir kalıcı `checkpoints/epoch=XXXX.ckpt` (silinmez), `LATEST_EVERY`'de bir ve oturum sonunda `latest.ckpt` + `latest.json`. Payload'a tamamlanan epoch yazılır, böylece resume aynı epoch'u tekrar eğitmez. Kayıt atomik (`.tmp` + `os.replace`).
   - Kontroller: her epoch sonunda LR = kapalı formdaki cosine+warmup değeri ve scheduler adımı = `global_step + 1`; oturum sonunda kancanın çağrıldığı epoch'lar = beklenen. Uyuşmazlıkta eğitim durur. Hepsi `phase2_sessions.jsonl`'a yazılır.
   - Repodaki kendi checkpoint kaydı kapalı (`save_last_ckpt=false`, `topk.k=0`), `checkpoint_every = rollout_every`. Seçim `test_mean_score`'a değil pilot seed'lere dayanır.
   - Eğitim içi rollout varsayılan olarak kapalı: yalnız zorunlu epoch-0 rollout'u, 1 ortam / 1 test / 8 adım. İstenirse `ROLLOUT_EVERY=N N_TEST=k` ile seyrek izleme.
   - Oturum koparsa aynı komut `latest.json`'dan tamamlanan epoch'u okuyup kalanı koşar. `TARGET_EPOCHS` ya da seed değişirse durur.
3. **Ölçüm modu** (`bash colab/train_policy.sh timing`): 3-5 epoch, yeni bir dizinde. `results/phase2_epoch_timing.json`'a GPU başına bir kayıt **eklenir**: GPU adı ve belleği, en yüksek ayrılan bellek, epoch süreleri (epoch 0 ayrı), batch/epoch, num_workers, vCPU, zarr önbelleği önceden var mıydı, bir checkpoint'in boyutu ile Drive'a ve yerel diske yazma süresi (fsync dahil/hariç), yama kontrollerinin sonucu. `RESUME_CHECK=1` ile ayrıca 2 epoch → dur → 1 epoch devam testi. T4 ve A100'de ayrı ayrı çalıştırılacak.
4. **Epoch bütçesi ölçümden sonra seçilecek.** `TARGET_EPOCHS` (eğitim hücresi bu verilmeden çalışmaz) ve `KEEP_EVERY` (Drive alanı sorun değil; sınır yazma süresi) `phase2_epoch_timing.json`'a göre belirlenir.
5. **Değerlendirme** (`eval/eval_checkpoints.py`, policy yükleme `collect/policy_load.py`): flow policy 1 inference adımıyla (`eval_together.py:36-45` ile aynı), EMA modeli, FAIL-Detect runner'ının ortamları, kendi döngümüz. İki aşama, ikisi de `pilot_select`'te ve bütün checkpoint'lerde aynı seed'lerle:
   - `screen`: bütün `epoch=*.ckpt`'ler, ilk `N_SCREEN` (20) seed.
   - `narrow`: en iyi `TOP_M` (3) checkpoint, ilk `N_PILOT` (100) seed; taramadaki seed'ler yeniden kullanılır.
   - `plan`: çalıştırmadan önce checkpoint sayısı, aşama başına ve toplam rollout, tahmini süre. Süre, varsa bu koşunun ölçülen veriminden, yoksa Faz 1'in Can ölçümünden (Square için doğrulanmadı) hesaplanır.
   - Çıktı: `results/phase2/eval/<run>/<split>/<ckpt>/rollouts.csv` ve `summary.json` (başarı oranı, %95 Wilson aralığı `eval/metrics.py`, ölçülen rollout/saat). Yarıda kalan değerlendirme aynı komutla devam eder.
   - **Başarı anında `done` sorusu** aynı rollout'larda cevaplanır: her rollout için başarı adımı (ilk reward=1), done adımı (`MultiStepWrapper`'ın adım bazlı listeleri) ve ikisinin eşit olup olmadığı kaydedilir. `max_steps`'te done'ı wrapper kendisi verir, yani done adımı < 400 ise done ortamdan gelmiştir.
6. **Dondurma** (`eval/freeze_policy.py`): daraltmadaki en iyi checkpoint (başarı oranı, eşitlikte Wilson alt sınırı, sonra erken epoch) `pilot_confirm`'ün ilk `N_CONFIRM` (100) seed'inde değerlendirilir. `results/policy/square_flow.ckpt`'e kopyalanır, `results/policy.json`'a sha256, kaynak checkpoint ve epoch, cfg, eğitim override'ları, inference adımı, select ve confirm başarı oranları (Wilson ile), seed aralıkları, platform ve commit'ler yazılır. Raporlanan başarı oranı `pilot_confirm`'dendir; seçimdeki iyimser sapma rapora girmez.
7. **Yedek:** repoda yayınlanmış checkpoint yok. Kendi eğitimimiz yetmezse diffusion config'i ile eğitim (`image_square_ph_visual_diffusion_policy_cnn.yaml`, değerlendirmede 60 inference adımı) ya da dışarıdan bir Diffusion Policy checkpoint'i denenebilir. Dış checkpoint'in bu kodla uyumluluğu önce Can'de test edilmeli.

Not: Makaledekinden düşük başarı oranı kabul edilebilir ve daha fazla hatalı rollout verir. Ama raporda belirtilmeli, çünkü kısa eğitim hata türlerinin dağılımını değiştirebilir.

**Durum: kod yazıldı, Colab'da hiç çalıştırılmadı (doğrulanmadı).**
- Yerelde yapılanlar: `bash -n`, `ast.parse`, pyflakes, notebook JSON'unun geçerliliği, splits ve Wilson birim testleri (geçti), sahte checkpoint dosyalarıyla `eval_checkpoints.py plan` çıktısı.
- Doğrulanmayanlar: yamaların repodaki workspace ile gerçekten çalışması (timing modundaki kontroller bunu ölçecek), epoch süresi, checkpoint boyutu, Square rollout verimi, başarıda `done` gelip gelmediği.
- Sıradaki adım: T4 ve A100'de `timing` (`RESUME_CHECK=1` ile), sonra `TARGET_EPOCHS` ve `KEEP_EVERY` seçimi.

**Bitti kriteri:** `results/policy.json` var ve pilot başarı oranı (`pilot_confirm`) raporlanmış.

---

## Faz 3: Koşullar ve split'ler

**Amaç:** Test koşullarını ve seed'leri test verisine bakmadan kilitlemek.

Yapılacaklar:

1. `collect/envs.py`:
   - **Nominal:** değişiklik yok.
   - **Kamera kayması:** repodaki `RobomimicImageWrapper.modify_environment` aynen çağrılır (agentview, x ekseninde +0.1 m). Zamanlama repoyla uyumlu tutulur: sorgu sınırında `t >= 50` (Square) olunca, yani pratikte 56. adımda. Kaymanın gerçekleştiği adım rollout'a kaydedilir.
   - **Sürtünme kayması:** repoda yok, bizim kodumuz. Reset sonrasında robosuite'in `DynamicsModder`'ı ile somun geom'larının sürtünme katsayısı bir çarpanla değiştirilir. Geom adları ortamdan okunur.
2. Sürtünme çarpanını **yalnızca pilot seed'lerde** seç: fiziksel olarak makul kalsın ama hata oranını belirgin artırsın. Değeri `configs/conditions.yaml`'da kilitle.
3. `configs/splits.yaml`: fit, kalibrasyon (band ve quantile), ID testi ve kayma testleri için kesişmeyen seed aralıkları. Pilot aralıkları (`pilot_select`, `pilot_confirm`) Faz 2'de eklendi; yeni aralıklar onlarla ve repodaki test aralığıyla (100000'den başlayan) kesişmemeli. Kesişmeme `configs/splits.py` yüklerken kontrol edilir, test `tests/test_splits_metrics.py`'de.
4. Rollout bütçesi (Faz 1'deki verime göre):
   - **Hedef:** 80 başarılı ID rollout fit için, 90 kalibrasyon için (30 band + 60 quantile), 200 ID testi, kayma başına 150.
   - **Minimum:** 60 fit, 60 kalibrasyon (20 + 40), 100 ID testi, kayma başına 100.
   - Fit ve kalibrasyon *başarılı* rollout gerektirir, bu yüzden toplanacak sayı başarı oranına göre büyütülür.
   - **İlk süre tahmini.** Faz 1'de 8 ortamla ölçülen ~155 rollout/saat kullanıldı. Bu değer Can'de, bütün rollout'lar 400 adım sürerken ölçüldü. Pilot rollout'lar ve Square'in farklı hızı dahil değil. ID başarı oranı p olsun:
     - **p = 0.7:** hedef bütçe 170/0.7 + 200 + 300 ≈ 743 rollout, yaklaşık 4.8 saat. Minimum bütçe 120/0.7 + 100 + 200 ≈ 471 rollout, yaklaşık 3.0 saat.
     - **p = 0.5:** hedef ≈ 840 rollout, yaklaşık 5.4 saat. Minimum ≈ 540 rollout, yaklaşık 3.5 saat.

     Kaymalı koşullardaki rollout'lar da başarı oranından bağımsız olarak sayılmıştır. Toplama birden çok Colab oturumuna bölünebilir, çünkü toplayıcı kaldığı yerden devam ediyor (Faz 4). Bu tahmine göre hedef bütçe ulaşılabilir görünüyor. Kesin karar Square pilotundaki başarı oranı ve verimle verilecek.
5. Ufuk: `max_steps = 400` (50 sorgu). Başarı için simülatörün kendi kriteri kullanılır.

**Bitti kriteri:** `conditions.yaml` ve `splits.yaml` kilitlendi ve bir daha değiştirilmiyor.

---

## Faz 4: Rollout toplayıcı (çekirdek kod)

**Amaç:** Bütün deneylerin dayandığı, tek seferlik ve tekrarlanabilir veri toplama. Repodaki evaluator bu iş için uygun değil (online skor hesaplıyor, bütün baz çizgilerinin eğitilmiş olmasını istiyor, önbellek tutmuyor). Bu yüzden kendi toplayıcımızı yazıyoruz, ama ortam kurulumunu ve policy yüklemeyi repodan alıyoruz.

`collect/policy_wrapper.py`:
- Checkpoint `eval_together.get_policy` mantığıyla yüklenir: EMA modeli, `eval` modu, flow için 1 inference adımı.
- **K=4 örnek:** `policy.num_rep = K` ile tek batch'te üretilir; çıktı (B·K, 16, 10) olur.
- **Seed'li gürültü:** `conditional_sample` bir `generator` parametresi alıyor ama `predict_action` bunu geçmiyor. Bu yüzden `predict_action`'ı bizim tarafta saran bir alt sınıf yazılır ve sorgu başına `torch.Generator().manual_seed(f(rollout_seed, sorgu_indeksi))` verilir. Aynı rollout yeniden koşunca aynı örnekler çıkmalıdır.
- **Çalıştırılan aksiyon:** k=0 örneğinin `action_pred[1:9]` dilimidir (repoyla aynı). 16 adımlık tensör ve K örneğin tamamı **yürütmeden önce** loglanır.
- `global_cond` (274) her sorguda loglanır. Bu, repodaki logpZO'nun girdisiyle birebir aynıdır.

`collect/rollout.py`:
- **8 gözlemlik tampon:** `MultiStepWrapper` sadece 2 gözlem döndürür, bu yüzden toplayıcı her simülatör adımının gözlemini kendisi tutar. Her sorguda son 8 adımın her biri için `obs_encoder` çıktısı (adım başına 137) loglanır. Bölüm başında eksik geçmiş ilk gözlem tekrarlanarak doldurulur.
- **Kaydedilecekler:** adım bazında 137 boyutlu embedding'ler, propriosepsiyon, K×16×10 aksiyon tahmini, `global_cond`, sorgu indeksi ve adım numarası, kamera değişim adımı, sürtünme çarpanı, başarı etiketi, sonlanma adımı.
- **Alarmda durma yok.** Repodaki runner gibi bütün ortamlar bitene kadar döngü sürer; biten ortamın son skoru sonraki sorgulara taşınır. Sonlanma adımı ayrıca kaydedilir.
- Onset etiketlemesi için (Faz 9) test rollout'larında `agentview` kareleri ya da videosu kaydedilir. Repodaki `VideoRecordingWrapper` kullanılabilir.

`collect/run_collection.py`:
- Ortamlar repodaki `AsyncVectorEnv` ile paralel çalışır (Linux, fork). Yarıda kalan işler kaldığı yerden devam edebilsin: dosyası olan seed atlanır.

Önbellek formatı: rollout başına tek dosya (`data/{condition}/{split}/seed_{n}.npz` veya HDF5) ve bir manifest (`data/manifest.csv`: seed, koşul, split, başarı, uzunluk).

**Birim testleri:**
- Aynı seed iki kez koşunca birebir aynı `action_pred` çıkıyor mu?
- Loglanan `global_cond`, son 2 adımın embedding'lerinin birleşimine eşit mi? Bu test 137 boyutunun kırılımını da ortaya çıkarır.
- Tampon doğru sırada mı ve bölüm başı doldurması doğru mu?
- Split'ler kesişmiyor mu?

**Bitti kriteri:** Bütün koşullar ve split'ler önbellekte, sınıf sayıları koşul bazında raporlanmış.

---

## Faz 5: Özellik oluşturucu ve GRU kodlayıcı

**Amaç:** Önbellekten her varyant için dedektör girdisini (x_t) üretmek.

`features/build.py`: her varyant için sorgu başına bir vektör.
- **Ortak parça:** son 2 gözlemin (274 boyut) ön işlemesi bütün varyantlarda birebir aynı.
- **logpZO:** son 2 gözlem.
- **logpZO-A:** son 2 gözlem ve k'ıncı aksiyon örneği (16×10, policy normalizer'ı ile normalize edilmiş). Skor K örnek için ayrı ayrı hesaplanıp ortalanır.
- **logpZO-T:** son 2 gözlem ve önceki 6 gözlem, kronolojik sırayla. PCA **yalnızca ek görsel geçmişe** uygulanır ve sadece fit split'inde öğrenilir.
- **logpZO-S:** son 2 gözlem ve dondurulmuş GRU'nun son gizli durumu.
- Her özellik bloğu yalnızca fit split'inde standardize edilir. Ortalama ve std kaydedilir ve diğer split'lere aynısı uygulanır.
- **UNet kısıtı:** dedektör girdiyi `adjust_xshape` ile (N, uzunluk, 10) biçimine getirir ve uzunluğu 4'ün katına tamamlar. Her varyantın toplam boyutu loglanır ve pad miktarı raporlanır. Aksiyon bloğu doğal olarak (16, 10) şeklindedir.

`features/gru_encoder.py`:
- Tek katmanlı GRU, 8 gözlemlik pencereyi alır ve sonraki gözlem embedding'ini tahmin eder (öz-denetimli, MSE).
- Yalnızca fit split'inde eğitilir, sonra dondurulur. Flow kaybıyla birlikte eğitilmez (çökme riski).
- Kontrol: gizli durumların boyut başına std'si çökmemiş olmalı.

**Bitti kriteri:** Her varyant için `features/{variant}/{split}.npz` dosyaları üretiliyor ve boyutlar loglanıyor.

---

## Faz 6: Flow dedektörü ve baz çizgileri

**Amaç:** Bütün varyantlar için karşılaştırılabilir skorlar.

`detectors/flow_score.py`:
- Ağ ve eğitim repodaki logpZO ile aynıdır:
  - Ağ: `net_CFM.get_unet(10)`.
  - Eğitim: 200 epoch, batch 128, Adam, lr 1e-4.
  - Konvansiyon: t=0 veri, t=1 gürültü, `v = gürültü - veri`, zaman x100 ile ayrık.
- Fark sadece veride: başarılı **fit rollout'ları** kullanılır.
- Skor `logpZO_UQ` ile aynıdır: `z = x + f(x, 0)`, `s = ||z||²`.
- **Adil karşılaştırma:** ağ genişliği, optimizasyon bütçesi ve rollout verisi bütün varyantlarda aynı. Sadece girdi uzunluğu değişir.
- **logpZO-A:** K örneğin skor ortalaması. Duyarlılık analizi için tek örnek (k=0) skoru da kaydedilir.
- 3 dedektör seed'i kullanılır. Skor dizileri `results/scores/{variant}/seed_{s}/` altına yazılır.

Baz çizgileri:
- **Yazarların logpZO'su:** repodaki akışla, yani `save_data.py` ile demo verisi ve `UQ_baselines/logpZO/train.py`. Skorlar bizim önbellekteki `global_cond` üzerinden hesaplanır. Raporda eğitim verisinin farklı olduğu (demo ve rollout) açıkça yazılır.
- **RND (aksiyon farkında):** `RNDPolicy` import edilir, eğitim döngüsü bizim tarafta yazılır. Fit ve kalibrasyon split'leri aynıdır. Eğitim ve testte aksiyonlar aynı normalizasyonla verilir; repodaki uyumsuzluk tekrarlanmaz.
- **Opsiyonel:** `PCAKMeansNet` (64 küme). Gömme boyutu repoda Square flow için 55 olarak sabit yazılmış.

**Bitti kriteri:** Her varyant ve baz çizgisi için 3 seed'lik skor dizileri hazır.

---

## Faz 7: Conformal kalibrasyon

**Amaç:** Her skor için zamana bağlı alarm eşiği η_t. Kalibrasyon zincirinin ilk gerçek denemesi bu fazda. Faz 1'de yalnızca `FunctionalPredictor`'ın ortamda import edilip çalıştığı kontrol edildi.

`calibration/functional_band.py`:
- Repodaki `FunctionalPredictor` mantığı (ortalama regresyonu ve Tfunc modülasyonu) yeniden kullanılır. Bant genişliği ise repodaki interpolasyonlu `np.quantile` yerine **sonlu örnek** conformal quantile ile hesaplanır: sıralı skorlardan `ceil((n+1)(1-α))`'ıncı değer. Bunun için bizim tarafta bir alt sınıf ya da küçük bir fonksiyon yazılır.
- Bant sorgu indeksine göre tanımlanır ve ortak ufukta 50 sorgudur. Kalibrasyonda erken biten rollout'un son skoru ufka kadar taşınır.
- **Band kalibrasyon split'i** (30 veya 20 rollout): ortalama ve modülasyon eğrisi.
- **Quantile kalibrasyon split'i** (60 veya 40 rollout): rollout başına maksimum standardize yukarı sapma, ardından sonlu örnek quantile.
- α ∈ {0.025, 0.05, 0.075, 0.10}, ana sonuçlar α=0.05 için. Repo Square flow için 0.025 kullanıyor; karşılaştırma yaparken bu fark not edilir.
- Testte alarmlar yalnızca son geçerli sorguya kadar sayılır. Kaymalı koşullarda ID bandı kullanılır (repoyla aynı).

**Birim testleri:**
- Sentetik, birbirinin yerine geçebilen dizilerde ampirik kapsama yaklaşık 1-α olmalı.
- Büyük n'de bizim bant repodaki banda yaklaşmalı.

**Bitti kriteri:** Her varyant, seed ve α için bant dosyaları hazır.

---

## Faz 8: Değerlendirme

`eval/metrics.py`:
- **Bölüm düzeyinde:** geçerli bir skor bandı aşarsa bölüm "alarm" sayılır. Hata pozitif sınıftır. Repodaki `get_metric` (`plot_with_CP_band.py:160-172`) referans alınabilir, ama aralıklar bizim kodumuzdur.
- TPR, FPR ve dengeli doğruluk koşul bazında hesaplanır.
- Her TPR ve FPR için %95 Wilson aralığı.
- Varyant farkları (ör. A − logpZO) için rollout düzeyinde **paired bootstrap** aralığı.
- 3 dedektör seed'i arasındaki varyasyon.
- Bir sınıf yoksa dengeli doğruluk "tanımsız" olarak yazılır. 20'den az ID hatası varsa ID sonuçları "keşifsel" olarak etiketlenir.
- α taraması ile TPR/FPR ödünleşimi.

`eval/timing.py`:
- Sorgu başına izleme süresinin medyanı ve %95'lik değeri. Ön işleme ve K örnek üretimi dahildir. Karar aralığına (8 aksiyon) oranı da verilir.

**Bitti kriteri:** RQ1, RQ2 ve RQ3 sorularının her birine bir tablo ve bir grafikle cevap verilebiliyor.

---

## Faz 9: Onset analizi

**Amaç:** Hatanın ne zaman başladığını ve alarmın ondan önce mi sonra mı geldiğini ölçmek.

Yapılacaklar:

1. Üç ekip üyesi etiketleme kurallarını birlikte yazar: "ilk görünür hata olayı" tanımları (kavramadan sonra süren kayma, kaçırılan kavrama, takılı kalma vb.) ve belirsiz durum bayrağı.
2. `eval/onset.py`: hatalı Square rollout'larından en fazla 30'unu (bütün koşullardan) dedektör çıktısını göstermeden kare kare gösteren basit bir etiketleme aracı. Sorgu indeksi ve belirsizlik bayrağı kaydedilir. Her etiketleyicinin çıktısı ayrı bir dosyaya yazılır.
3. **Uyum çalışması:** Kudret, Enes ve Burak aynı 15 rollout'luk alt kümeyi **bağımsız olarak**, birbirlerinin etiketlerini görmeden etiketler. Raporlanacaklar:
   - onset farklarının medyan mutlak değeri
   - 2 sorgu içinde uyuşan etiketlerin oranı
   - belirsizlik bayrağı için Fleiss kappa
   Bu alt kümede onset olarak üç etiketin medyanı kullanılır.
4. **Metrikler:** onset'e kadar yakalanan hataların oranı, ilk alarm zamanı ile onset arasındaki işaretli fark, kaçırılan alarmlar ayrıca.

**Bitti kriteri:** Onset tablosu ve uyum istatistikleri üretiliyor.

---

## Faz 10: Raporlama

`scripts/make_report_figures.py` tek komutla şunları üretir:
- **RQ1 (Enes):** logpZO ve logpZO-A için TPR/FPR farkları (bootstrap aralığıyla), K=4 ile tek örnek duyarlılığı.
- **RQ2 (Burak):** logpZO, -T ve -S karşılaştırması, ayrıca -S ile -T farkı.
- **RQ3 (Burak):** koşul bazında tablolar ve α taraması.
- Baz çizgileri (yazarların logpZO'su, RND), onset analizi, zamanlama ve policy başarı oranı tablosu.
- Örnek skor ve bant grafikleri.

Bütün sayılar `results/` altındaki dosyalardan otomatik gelir. Raporda elle girilmiş sayı olmaz. Her ekip üyesi kendi implementasyonunu ve sonuçlarını raporda belgeler.

---

## Bağımlılık sırası

```
Ortam -> Policy -> Koşullar/Split'ler -> Rollout toplama
                                           |
            +------------------------------+-------------------+
            v                              v                   v
      GRU kodlayıcı               Özellikler (2/A/T)     Onset etiketleme
            |                              |
            +--------------> Flow dedektörleri + baz çizgileri
                                           |
                               Kalibrasyon -> Değerlendirme -> Rapor
```

Rollout toplama bittikten sonraki her şey offline çalışır. En kritik adım Faz 4'tür: log formatında eksik kalan bir alan, bütün toplamayı yeniden yapmak demektir. Bu yüzden toplamadan önce Faz 5'teki özellik oluşturucu küçük bir pilot önbellek üzerinde denenmelidir.

## Riskler ve yedek planlar (öncelik sırasıyla)

1. Hesaplama yetmezse önce logpZO-HA ve opsiyonel baz çizgileri (PCA + k-means) bırakılır.
2. Sonra minimum rollout bütçesine inilir (60 / 60 / 100 / 100).
3. Square güvenilir çalışmazsa aynı karşılaştırma Can'de ve tek kaymayla yapılır.
4. Nominal koşulda hata çok azsa ID sonuçları keşifsel olarak raporlanır, ana karşılaştırma kaymalı koşullarda kalır.
5. Kendi flow policy eğitimimiz başarısız olursa diffusion config'i ile eğitim ya da dış bir checkpoint denenir. Repoda yayınlanmış checkpoint yok.
6. Colab'da EGL çalışmazsa OSMesa kullanılır (daha yavaş, rollout bütçesi buna göre yeniden hesaplanır). L4'te PyTorch 1.12.1 sorun çıkarırsa T4 veya A100 seçilir.

## Açık kalanlar

- **Colab rendering:** Colab'da mujoco-py CPU (OSMesa) sürümü olarak derlendi (`cymj_..._linuxcpuextensionbuilder_39.so`). Bu sürümle EGL denemesi render testini takılı bıraktı. OSMesa CPU'da render ettiği için yavaş, verim ölçümünde (Faz 1) bu hesaba katılmalı. GPU (EGL) derlemesini elde etmek için mujoco-py'nin NVIDIA kütüphanelerini bulması gerekiyor. Benim tahminime göre mujoco-py bunları `/usr/lib/nvidia` altında arıyor, Colab'da ise `/usr/lib64-nvidia` altındalar (doğrulanmadı). Bu, ancak OSMesa yavaş kalırsa denenecek bir iyileştirme. Faz 1 ölçümünde süre `env.step`'te geçiyor (8 ortamda 8 aksiyon için 3.45 s). Bu sürenin ne kadarının fizikten, ne kadarının OSMesa render'ından geldiği ölçülmedi. GPU render'ın ne kadar kazandıracağı bu ayrıma bağlı.
- **L4 uyumu:** PyTorch 1.12.1 + cu116'nın L4'te (sm_89) çalışıp çalışmadığı. T4 yeterli olduğu için öncelikli değil.
- **Yerel GPU'lar:** Ekip üyelerinin makinelerinde (WSL2) kurulum, EGL ve verim. `SETUP_LOCAL.md` ile ölçülecek; sonuçlar Faz 1'deki "Platform kararı"na girer.
- **Başarı anında `done`:** robomimic/robosuite başarıda `done` döndürüyor mu, yoksa bölüm 400 adıma kadar mı sürüyor? Bu, rollout verimini (başarılı rollout'lar erken bitiyorsa daha yüksek) ve toplayıcının başarıyı nasıl kaydedeceğini etkiler. Duman testinde başarılı rollout olmadığı için cevap hâlâ yok. Kontrol yolu, ucuzdan pahalıya:
  1. **Kod okuma:** Colab'daki ortamda robomimic'in `envs/env_robosuite.py` dosyasında `step()` ve `is_done()` okunur. Dosyanın yeri: `bash colab/run.sh python -c "import robomimic.envs.env_robosuite as m; print(m.__file__)"`.
  2. **Demo tekrarı (iyi policy gerekmez):** Can veri setinden bir demo seçilir. Ortam `reset_to` ile demonun başlangıç durumuna getirilir, demonun aksiyonları sırayla `env.step`'e verilir. Her adımda `done`, ödül ve `is_success()` yazdırılır. Demolar başarılı bittiği için başarı anında `done` gelip gelmediği görülür. Bu küçük bir script ister; henüz yazılmadı.
  3. **Gerçek rollout:** Faz 2'deki eğitilmiş policy ile birkaç Can/Square rollout'unda aynı değerler yazdırılır. Kesin cevabı bu verir, çünkü runner'daki `MultiStepWrapper` da işin içinde. **Faz 2'de uygulandı:** `eval/eval_checkpoints.py` her pilot rollout'u için başarı ve done adımını kaydediyor, `summary.json`'daki `done_question` alanı cevabı verecek (henüz çalıştırılmadı).
- **137 boyutunun kırılımı:** iki kamera ile propriosepsiyon arasında nasıl bölündüğü Faz 4'teki birim testiyle netleşecek.
- **Dış checkpoint:** orijinal Diffusion Policy checkpoint'lerinin bu kodla uyumluluğu.
