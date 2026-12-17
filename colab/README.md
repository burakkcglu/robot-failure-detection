# Colab: GitHub token'ı ve Colab Secrets

`colab/setup.ipynb`, proje kodunu private GitHub reposundan klonlar. Bunun için Colab Secrets'ta `GITHUB_TOKEN` adında bir secret gerekiyor. Token notebook'a yazılmaz, git'e de sadece klonlama komutları sırasında verilir: `.git/config`'e ya da çıktıya düşmez.

Bu kurulum her kişi için bir kez yapılır. Colab Secrets hesabınıza bağlıdır ve oturumlar arasında kalır.

## 1. Token oluşturma (repo sahibi: fine-grained token)

1. GitHub'da sağ üstteki profil resmi → **Settings**.
2. Sol menünün en altında **Developer settings** → **Personal access tokens** → **Fine-grained tokens** → **Generate new token**.
3. Alanları doldurun:
   - **Token name:** ör. `colab-robotic-project`
   - **Expiration:** dönem sonuna kadar bir tarih. Süresi dolunca yenisini oluşturup secret'ı güncellemeniz gerekir.
   - **Resource owner:** reponun sahibi olan hesap (`burakkcglu`). Token yalnızca bu hesabın repolarını görebilir.
   - **Repository access:** **Only select repositories** → `robot-failure-detection`.
   - **Permissions → Repository permissions → Contents: Read-only.** Klonlamak için yeterli olması beklenir. GitHub'ın belgesi klonlama için hangi iznin gerektiğini bu sayfada açıkça yazmıyor; bu ayar Colab'da henüz denenmedi. `Metadata: Read-only` kendiliğinden eklenir. Başka izin vermeyin.
4. **Generate token** → çıkan `github_pat_...` değerini kopyalayın. Sayfadan çıkınca bir daha gösterilmez.

## 2. Token'ı Colab Secrets'a ekleme

1. `colab/setup.ipynb`'yi Colab'da açın.
2. Sol kenardaki **anahtar simgesine (Secrets)** tıklayın.
3. **Add new secret**:
   - **Name:** `GITHUB_TOKEN` (tam olarak bu ad)
   - **Value:** kopyaladığınız token
4. Secret'ın satırındaki **Notebook access** anahtarını açın. Kapalıysa notebook secret'ı okuyamaz. Notebook ilk okumada izin isteyen bir pencere de açabilir; izin verin.
5. Notebook'u baştan çalıştırın. `# 2.` hücresi `Proje: ...` ve `FAIL-Detect: b758e55 ...` satırlarını yazmalı.

## Ekip arkadaşları (collaborator) için

Repo `burakkcglu` hesabına ait. GitHub belgelerine göre fine-grained token'ların, sahibi olmadığınız ve sadece collaborator olduğunuz bir kişisel hesabın reposuyla çalışması **bilinen bir sınırlama**. Bu yüzden Kudret ve Enes için yukarıdaki adımlar büyük ihtimalle işe yaramaz. Seçenekler:

- **Classic token:** Developer settings → Personal access tokens → **Tokens (classic)** → **Generate new token (classic)**. Kapsam olarak yalnızca **`repo`** seçin ve kısa bir süre verin. Bu token sizin bütün private repolarınıza erişir, yani fine-grained'den daha geniş yetkilidir; başka bir yerde kullanmayın. 2. adım aynıdır. Bu yol da Colab'da denenmedi.
- **Drive yedeği:** Ayarlar hücresinde `CODE_SOURCE = 'drive'`. Kod o zaman `MyDrive/robotic_project/project` altındaki kopyadan alınır. Bu kopyanın güncel olması gerekir.

## Sık hatalar

- **`HATA: GitHub token'ı Colab Secrets'tan okunamadı`:** Secret yok, adı farklı ya da Notebook access kapalı.
- **`could not read Username` / `Authentication failed` / `not found`:** Token yanlış, süresi dolmuş ya da bu repoya erişimi yok.
- **`Not possible to fast-forward`:** `/content/project` içinde Colab'da değiştirilmiş dosyalar var. `git -C /content/project status` ile bakın.

## Yapmayın

- Token'ı notebook hücresine, bir dosyaya ya da sohbete yazmayın.
- Token'ı ekip arkadaşlarınızla paylaşmayın; herkes kendi token'ını oluşturur.
- Sızdığından şüphelenirseniz GitHub'da token'ı silin (**Delete**) ve yenisini oluşturun.

Veri setleri, sonuçlar ve conda ortamı önbelleği bu değişiklikten etkilenmez; hepsi Drive'da (`MyDrive/robotic_project`) kalır.
