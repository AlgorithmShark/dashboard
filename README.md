# Navya Satya — Dashboard Pemantauan & Deteksi Dini Kebakaran Hutan (Karhutla)

Dashboard pemantauan IoT + Machine Learning (`.joblib`) + Asisten AI Multi-Provider untuk proyek **Navya Satya** (Samsung Innovation Campus Batch 8 — Selection Phase 3).

## Fitur Utama

1. **Pemantauan Real-Time & Grafik Historis**
   - Membaca telemetri sensor **DHT11** (`temperature_c`, `humidity_pct`) dan **MQ-2** (`gas_adc`, ADC 12-bit 0–4095) secara real-time.
   - Mendukung 3 mode sumber data: **MQTT Live** (`broker.hivemq.com:1883`), **USB Serial** (`115200 baud`), dan **Mode Simulasi** (berjalan tanpa koneksi MQTT/hardware).
   - Grafik historis interaktif Plotly + penyimpanan log otomatis ke **SQLite** (`data/navya_satya.db`).
   - **Cermin Perangkat Keras ESP32**: menampilkan replika OLED 128x64 kuning-biru, 3 LED (Hijau GPIO23, Kuning GPIO19, Merah GPIO18), Buzzer (GPIO26), dan status timeout >10 detik (`MENUNGGU`).

2. **Model Machine Learning Eksternal (`.joblib`)**
   - Menggunakan model Scikit-learn (`.joblib`) hasil training sendiri tanpa proses training ulang di dalam dashboard.
   - Unggah langsung melalui halaman **Model ML** atau salin file `.joblib` ke folder `models/` (mendukung estimator langsung, `Pipeline`, maupun dictionary `{"model", "scaler", "label_encoder", "features"}`).
   - Setiap paket sensor masuk diprediksi langsung oleh model `.joblib` dan mengirim `PRED:0` sampai `PRED:3` otomatis ke ESP32 (`sic8/sic8-navya-ah2zi6/gasmonitor/pred` atau Serial).
   - Mendukung **Evaluasi Opsional via CSV Uji** (Accuracy, Precision, Recall, F1-Score, Confusion Matrix, dan Classification Report) tanpa melatih ulang model.

3. **Asisten AI Multi-Provider**
   - Mendukung **8 penyedia LLM**: **Google Gemini**, **OpenAI**, **Anthropic Claude**, **Groq**, **OpenRouter**, **DeepSeek**, **Ollama (Lokal/Offline)**, dan **Custom OpenAI-Compatible** (LM Studio, vLLM, Mistral, Together, dll).
   - Grounding ketat pada data sensor aktual, confidence score, probabilitas 4 kelas, dan ringkasan historis SQLite, lengkap dengan tombol **Uji Koneksi** dan **Inspeksi Konteks JSON**.
   - Sistem inti tetap berjalan penuh meski layanan LLM tidak dikonfigurasi atau offline.

4. **Uji Validasi & Referensi Perangkat**
   - Eksekusi 4 skenario uji standar (Section H) dengan ekspor tabel hasil ke **CSV** dan **Markdown** siap pakai untuk laporan `.docx`.
   - Diagnostik manual `PRED:0..3`, log paket RX/TX real-time, daftar komponen, dan pemetaan pin ESP32.

## Konfigurasi MQTT Default

| Parameter | Nilai |
| --- | --- |
| Broker | `broker.hivemq.com` |
| Port | `1883` |
| ESP32 Client ID | `esp32-sic8-navya-ah2zi6` (dashboard memakai ID terpisah agar tidak memutus ESP32) |
| Topic Data (Subscribe) | `sic8/sic8-navya-ah2zi6/gasmonitor/data` (`temperature_c`, `humidity_pct`, `gas_adc`) |
| Topic Prediksi (Publish) | `sic8/sic8-navya-ah2zi6/gasmonitor/pred` (`PRED:0` .. `PRED:3`) |

## Cara Menjalankan

1. Aktifkan virtual environment dan pasang dependensi:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Letakkan model `.joblib` hasil training Anda di folder `models/` atau unggah langsung dari halaman **Model ML** setelah dashboard berjalan.
3. (Opsional) Salin `.env.example` menjadi `.env` untuk menyimpan API key LLM secara lokal.
4. Jalankan dashboard:
   ```powershell
   streamlit run app.py
   ```
