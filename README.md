<div align="center">

# 🤟 IsyaratKu — Penerjemah Bahasa Isyarat BISINDO Real-Time

**Aplikasi MVP Penerjemah Bahasa Isyarat Indonesia (BISINDO) ke Teks & Suara Berbasis Computer Vision dan Streamlit**

([https://isyaratku-2ejeavexpcfhwmoomfhj53.streamlit.app/](https://isyaratku-2ejeavexpcfhwmoomfhj53.streamlit.app/))

### Client-Side MediaPipe WASM · Real-Time Hand Landmark Tracking · Sentence Builder · Text-to-Speech (`id-ID`)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge&logo=google&logoColor=white" alt="MediaPipe" />
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
  <br />
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/WebRTC-333333?style=for-the-badge&logo=webrtc&logoColor=white" alt="WebRTC" />
</p>

</div>

---

## 📖 Ringkasan Proyek

**IsyaratKu** adalah aplikasi penerjemah bahasa isyarat **BISINDO** (*Bahasa Isyarat Indonesia*) secara *real-time* yang mengonversi gestur tangan menjadi teks dan suara bahasa Indonesia langsung dari browser tanpa memerlukan server GPU yang mahal.

Alih-alih memproses gambar mentah (*raw image*), IsyaratKu mengekstrak **21 titik kerangka tangan (*hand landmarks*) per tangan** menggunakan **MediaPipe HandLandmarker**, menormalisasikannya menjadi vektor fitur berukuran tetap (**126 fitur untuk 2 tangan**) yang *translation-invariant* dan *scale-invariant*, lalu mengklasifikasikannya secara ringan di CPU.

Aplikasi ini dirancang agar **langsung bisa dicoba tanpa setup dataset** melalui **Mode Demo Rule-Based (13 gestur starter)** dan dapat langsung ditingkatkan menjadi **Model Machine Learning BISINDO A–Z** menggunakan fitur perekam & pelatihan di dalam aplikasi maupun skrip CLI.

---

## ✨ Fitur Utama MVP

| Prioritas | Fitur | Deskripsi |
| :--- | :--- | :--- |
| **P0 (MVP)** | **Penerjemah Live Instan (Client-Side WASM)** | Deteksi gestur tangan *real-time* (25–30 FPS) langsung di browser via **MediaPipe Tasks Vision (WebAssembly)**—langsung jalan di Streamlit Cloud **tanpa STUN/TURN** dan 100% privat. |
| **P0 (MVP)** | **Mode Foto / Model ML & Live Server (WebRTC)** | Alternatif `st.camera_input`/unggah gambar serta `streamlit-webrtc` (mendukung TURN server) untuk menjalankan model ML Python (`models/bisindo_model.joblib`). |
| **P0 (MVP)** | **Sentence Builder & Stabilizer** | *Thread-safe debounce* (default 1,2 detik) + *cooldown* anti-duplikat untuk merangkai huruf/kata menjadi kalimat utuh, dilengkapi tombol **Spasi**, **Hapus**, dan **Reset**. |
| **P0 (MVP)** | **Text-to-Speech (TTS) Bahasa Indonesia** | Membacakan kalimat hasil terjemahan ke suara bahasa Indonesia menggunakan **Web Speech API** (`id-ID`, instan) atau fallback **`gTTS`** (MP3). |
| **P1** | **Confidence & Latency HUD** | Menampilkan *Frame Per Second* (FPS), latensi inferensi (ms), skor keyakinan (%), dan *progress bar* stabilizer secara langsung. |
| **P1** | **Mode Kamus & Latihan** | Panduan 13 gestur starter (`HALO`, `TERIMA KASIH`, `BAIK`, `SAYA`, `CINTA`, `OKE`, `C`, `I`, `L`, `O`, `V`, `W`, `Y`) lengkap dengan pengecekan latihan langsung. |
| **P1** | **In-App Model Trainer** | Rekam sampel gestur langsung dari kamera dan latih model `RandomForest` / `MLP` menjadi `models/bisindo_model.joblib` dalam 1 klik. |

---

## 🏗️ Arsitektur & Pendekatan Teknis

```text
Webcam Browser (WebRTC / Snapshot)
        │
        ▼
[MediaPipe HandLandmarker] ──► Ekstraksi 21 titik (x, y, z) × maks. 2 tangan
        │
        ▼
[Normalisasi & Fitur 126-D] ──► Relatif terhadap wrist & diskalakan dengan ukuran telapak
        │
        ▼
[SignClassifier]
   ├── Model ML Terlatih (models/bisindo_model.joblib: MLP / RandomForest)
   └── Fallback Instan: Mode Demo Rule-Based (geometri jari & kelengkungan)
        │
        ▼
[GestureStabilizer (Thread-Safe)] ──► Debounce 1,2 dtk + Cooldown ──► Sentence Builder ──► TTS (id-ID)
```

### Trade-Off Teknis (Streamlit WebRTC vs Client-Side)
- **Keunggulan Streamlit:** 100% Python *end-to-end* dari ekstraksi fitur, training model, hingga UI web—sangat cepat untuk iterasi MVP dan gratis di-*deploy* ke Streamlit Community Cloud.
- **Catatan Operasional:** Inferensi berjalan di sisi server (*in-memory stream* via WebRTC tanpa menyimpan video ke disk). Untuk koneksi stabil di jaringan seluler/firewall ketat, disarankan menambahkan TURN server pada `st.secrets`.

---

## 📂 Struktur Proyek

```text
isyaratku/
├── app.py                                                  # Aplikasi utama Streamlit (4 tab MVP)
├── requirements.txt                                        # Dependensi Python (kompatibel MediaPipe 0.10.30+/1.x)
├── packages.txt                                            # Dependensi sistem Linux (libgl1, libglib2.0-0)
├── .streamlit/
│   └── config.toml                                         # Tema dark & konfigurasi server Streamlit
├── src/
│   ├── browser_live.py                                     # Komponen Live Camera 100% client-side (MediaPipe WASM)
│   ├── landmarks.py                                        # Normalisasi 126 fitur (2 tangan) & augmentasi data
│   ├── hand_tracker.py                                     # Wrapper MediaPipe Tasks/Legacy + gamma low-light + HUD
│   ├── classifier.py                                       # Classifier terpadu (Model ML & Rule-Based)
│   ├── stabilizer.py                                       # Thread-safe debounce & Sentence Builder
│   ├── tts.py                                              # Text-to-Speech Bahasa Indonesia (Web Speech & gTTS)
│   └── dictionary.py                                       # Data kamus & tips gestur starter
├── scripts/
│   ├── extract_landmarks.py                                # Ekstraksi landmark dari dataset gambar per folder kelas
│   └── train_model.py                                      # Training MLP / RandomForest + evaluasi F1 & confusion matrix
└── tests/
    └── test_core.py                                        # Unit test modul inti (10 kasus uji)
```

---

## 🚀 Cara Menjalankan di Lokal

```bash
# 1. Clone repositori
git clone https://github.com/xafiertect/isyaratku.git
cd isyaratku

# 2. Buat dan aktifkan virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# 3. Pasang dependensi
pip install -r requirements.txt

# 4. Jalankan aplikasi Streamlit
streamlit run app.py
```

> Saat dijalankan pertama kali, aplikasi otomatis mengunduh file model resmi MediaPipe `models/hand_landmarker.task` (~7,5 MB) ke direktori lokal.

---

## 🧠 Melatih Model BISINDO A–Z (Dataset Kaggle / Custom)

Susun dataset gambar berdasarkan folder nama kelas (mis. `data/raw/bisindo/A/`, `B/`, ..., `Z/`), lalu jalankan:

```bash
# 1. Ekstrak landmark 2 tangan (126 fitur ter-normalisasi) ke format .npz (opsional: tambah --csv)
python scripts/extract_landmarks.py --input-dir data/raw/bisindo --output data/landmarks.npz

# 2. Latih model MLP atau RandomForest dengan augmentasi (mirror, scaling, jitter)
python scripts/train_model.py --data data/landmarks.npz --model mlp --augment 3 --output models/bisindo_model.joblib
```

Begitu `models/bisindo_model.joblib` tersedia, restart `app.py` dan aplikasi akan otomatis beralih dari **Mode Demo Rule-Based** ke **Model ML Terlatih**.

---

## ☁️ Deploy ke Streamlit Community Cloud

1. Buka [share.streamlit.io](https://share.streamlit.io) dan klik **New app**.
2. Pilih repositori **`xafiertect/isyaratku`**, branch **`main`**, dan **Main file path**: `app.py`.
3. Di **Advanced settings**, pilih **Python version: `3.11` atau `3.12`**.
4. *(Opsional — direkomendasikan agar kamera WebRTC stabil di jaringan HP/kampus)* Tambahkan konfigurasi TURN server di menu **Secrets**:
   ```toml
   [[rtc_ice_servers]]
   urls = ["stun:stun.l.google.com:19302"]

   [[rtc_ice_servers]]
   urls = ["turn:global.relay.metered.ca:80"]
   username = "USERNAME_TURN_ANDA"
   credential = "PASSWORD_TURN_ANDA"
   ```
5. Klik **Deploy**. Streamlit Community Cloud akan otomatis membaca `packages.txt` dan `requirements.txt`.

---

## 🧪 Pengujian Unit

```bash
python3 -m unittest discover -s tests -v
```

Mencakup pengujian normalisasi & augmentasi 126 fitur landmark, klasifikasi 12 gestur starter + gestur 2 tangan, validasi kelengkungan huruf `C`, logika *debounce* & *cooldown* `GestureStabilizer`, serta *escaping* HTML Web Speech API.

---

<div align="center">
  Dibuat dengan ❤️ untuk aksesibilitas komunikasi Teman Tuli & Teman Dengar — <strong>IsyaratKu</strong>
</div>
