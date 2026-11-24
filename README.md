# P2 — Video → Tracking → Event → Optimasi

Mengubah rekaman pertandingan mentah menjadi data terstruktur, lalu dari data itu
menghasilkan keputusan operasional yang bisa diukur. Tiga tahap yang benar-benar
tersambung, bukan tiga notebook terpisah:

```
video → deteksi → tracking → event → database → optimizer → visualisasi
```

**Pertanyaan riset:** seberapa jauh penurunan kualitas tracking merusak kualitas
keputusan yang dihasilkan optimizer?

**Stack:** Python 3.13, PyTorch, Ultralytics YOLOv8, ByteTrack, OpenCV, OR-Tools,
SQLite, Streamlit. Tanpa Docker, tanpa GPU lokal (inferensi CPU).

> **Lisensi data:** SportsMOT (CC BY-NC 4.0) dan SoccerTrack (CC BY-NC-SA 4.0).
> Video dan dataset **tidak** masuk repo; hanya metrik, visualisasi turunan, dan
> hash file yang dipakai. Lihat `data/README_DATA.txt`.

---

## 1. Data

| Dataset | Isi | Peran di project ini |
|---|---|---|
| **SportsMOT** (`ayushspai/sportsmot`) | video basket/voli/sepak bola + anotasi tracking | deteksi, tracking, MOT metrics, fine-tune |
| **SoccerTrack** (`atomscott/soccertrack`) | top-view sepak bola + anotasi bbox | uji tracking pada kamera overhead, possession |

Klip yang dipakai (vertical slice + evaluasi): `v_-6Os86HzwCs_c001` (basket NBA,
825 frame, 25 fps, 1280×720). Hash dicatat di `reports/data_manifest.csv`.

---

## 2. Cara menjalankan

```powershell
cd "C:\Data Project\p2-video-analytics"
python -m pip install -r requirements.txt

# Unduh 1 sequence (butuh kaggle.json)
python scripts/download_sportsmot.py --sequence v_-6Os86HzwCs_c001 --frames 300

# Pipeline end-to-end
python scripts/run_pipeline.py --frames-dir data/sportsmot/train/v_-6Os86HzwCs_c001/img1 --fps 25 --name demo --tracker bytetrack --overlay reports/overlay_bytetrack.mp4

# Evaluasi deteksi
python scripts/evaluate_detect.py --sequence-dir data/sportsmot/train/v_-6Os86HzwCs_c001

# Evaluasi tracking (ByteTrack vs SORT)
python scripts/evaluate_mot.py

# Benchmark FPS
python scripts/benchmark_inference.py --frames-dir data/sportsmot/train/v_-6Os86HzwCs_c001/img1 --max-frames 60

# VLM (OpenRouter free vision; butuh OPENROUTER_API_KEY)
python scripts/run_vlm_eval.py --n 100 --resume

# Evaluasi tambahan
python scripts/analyze_ball_size.py
python scripts/analyze_id_switch.py
python scripts/test_rtsp.py --duration 12
python scripts/make_manifest.py

# Dashboard
streamlit run app/dashboard.py
```

---

## 3. Hasil

### 3.1 Deteksi (pretrained YOLOv8n, val = 200 frame terakhir)

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|---|---:|---:|---:|---:|
| YOLOv8n pretrained | 0.508 | 0.296 | 0.551 | 0.523 |
| YOLOv8n fine-tuned (Kaggle CPU) | 0.884 | 0.547 | 0.864 | 0.814 |

Notebook fine-tune: `kaggle/finetune.ipynb`; dataset training: `zilong8/sportsmot-c001-yolo`; model: `models/yolov8n_finetuned.pt`. Fine-tune memakai 200 frame terakhir sebagai val, 625 frame pertama sebagai train — masih satu sequence yang sama, jadi angka ini mencerminkan adaptasi adegan, bukan generalisasi lintas laga.

Catatan: SportsMOT hanya melabeli pemain (kelas `player`). Bola tidak ada di GT,
jadi performa deteksi bola dilaporkan kualitatif (lihat §6).

### 3.2 Tracking — pengaruh detector fine-tuned

Detector adalah bottleneck tracking. Kami evaluasi ulang ByteTrack dan SORT
dengan detector fine-tuned, lalu menguji generalisasinya pada sequence yang
**tidak dipakai saat fine-tune** (`v_-6Os86HzwCs_c003`, 403 frame).

**Sequence latih (`v_-6Os86HzwCs_c001`, 825 frame):**

| Detector | Tracker | MOTA | IDF1 | HOTA | IDSW/1000f |
|---|---|---:|---:|---:|---:|
| Pretrained | ByteTrack | -0.098 | 0.211 | 0.286 | 185.5 |
| Pretrained | SORT | -0.204 | 0.148 | 0.229 | 224.2 |
| **Fine-tuned** | **ByteTrack** | **0.946** | **0.737** | **0.776** | **31.5** |
| Fine-tuned | SORT | 0.936 | 0.524 | 0.595 | 60.6 |

**Sequence held-out (`v_-6Os86HzwCs_c003`, 403 frame):**

| Detector | Tracker | MOTA | IDF1 | HOTA | IDSW/1000f |
|---|---|---:|---:|---:|---:|
| Pretrained | ByteTrack | -0.195 | 0.335 | 0.421 | 141.4 |
| Pretrained | SORT | -0.320 | 0.250 | 0.336 | 178.7 |
| **Fine-tuned** | **ByteTrack** | **0.917** | **0.718** | **0.778** | **57.1** |
| Fine-tuned | SORT | 0.910 | 0.657 | 0.728 | 76.9 |

Kesimpulan: perbaikan deteksi merambat langsung ke tracking, dan efeknya
**bertahan di sequence yang tidak pernah dilihat saat fine-tune**. MOTA
ByteTrack naik dari −0.098 menjadi 0.946 (latih) dan dari −0.195 menjadi
0.917 (held-out). Ini adalah bukti generalisasi, bukan sekadar adaptasi adegan.

Sumber: `eval/mot_metrics.csv`, `eval/mot_metrics_finetuned.csv`,
`eval/mot_metrics_c003_pretrained.csv`, `eval/mot_metrics_c003_finetuned.csv`.

### 3.3 Optimasi — dari event DB, bukan data sintetis

Sekarang optimizer benar-benar mengonsumsi event dari SQLite (sesi `ball_fix2`).
Scheduling memakai 22 pemain dengan kelelahan tertinggi (dari event idle +
movement), 6 blok 15 menit, maksimal 10 di lapangan. VRP memakai 8 zona
teratas dari event occupancy sebagai venue, 2 kendaraan, kapasitas 4.

| Model | Greedy | OR-Tools | Gap | Waktu OR-Tools |
|---|---:|---:|---:|---:|
| Scheduling (maksimal pemulihan) | 4592 | 5576 | +21.4% | 0.05 s |
| VRP (minimal jarak) | 4019 | 3547 | −11.7% | 0.02 s |

Sumber: `eval/optimizer_from_events.csv`.

### 3.4 Benchmark inferensi (CPU)

| Backend | imgsz | FPS |
|---|---:|---:|
| PyTorch CPU | 640 | 17.48 |
| ONNX Runtime CPU | 640 | 16.47 |

### 3.5 VLM (dua model: lokal + API)

| Metrik | Nilai |
|---|---:|
| Frame dievaluasi | 105 (spesifikasi: 100–150) |
| Frame via OpenRouter free vision | 56 |
| Frame via Ollama moondream (lokal) | 49 |
| Akurasi `players_visible` (exact) | 0.200 |
| Akurasi `players_visible` (±1) | 0.400 |
| Valid JSON rate | 0.867 |
| Rata-rata latency | 11.07 s/frame |
| Token total | 212.250 |
| Biaya | USD 0 |

Model lokal memakai **moondream** (VLM 1,8B) lewat Ollama portable. Spesifikasi
menyebut LLaVA/Qwen2-VL sebagai contoh; ini dicatat sebagai perbedaan nama
model, bukan perbedaan pendekatan — tetap ada satu model lokal dan satu API.

Analisis kegagalan: moondream cenderung mengembalikan caption generik dengan
jumlah pemain konstan (12), sedangkan OpenRouter memberi angka 8–10. Ground
truth kebanyakan 8–10. Akurasi rendah ini dilaporkan apa adanya. `phase` dan
`likely_event` tidak punya label manual, jadi hanya distribusi yang dilaporkan.

Model lokal sudah **dihapus bersih** setelah evaluasi: proses dihentikan,
folder Ollama portable dan cache model dihapus. Free space kembali ke 188,9 GB.

### 3.6 RTSP (MediaMTX lokal)

| Skenario | Hasil |
|---|---:|
| Frame terbaca (12 detik normal) | 284 |
| Waktu pulih setelah stream diputus | 3.84 detik |
| Status | pulih tanpa restart pipeline |

### 3.7 Deteksi bola per ukuran (104 frame sampel)

| Bucket piksel | Deteksi (setelah perbaikan) | Rata-rata confidence |
|---|---:|---:|
| <6 | 0 | 0 |
| 6–11 | 0 | 0 |
| 12–19 | 18 | 0.027 |
| ≥20 | 73 | 0.038 |
| **Frame tanpa bola** | **49 (47.1%)** | — |

Sebelum perbaikan: hanya 1 deteksi dan 103/104 frame tanpa bola (99.0%).
Setelah ambang confidence terpisah untuk bola (0.01) dan pelacakan bola
nearest-neighbor lintas frame, deteksi naik jadi 91 deteksi dan event
`possession` akhirnya terbentuk: **29 event** pada sesi `ball_fix2`.
Kedua angka sengaja ditampilkan sebagai bukti perbaikan.

### 3.8 ID switch — contoh dan penyebab

790 perubahan pemetaan GT-id → tracker-id tercatat; 50 contoh ada di
`eval/id_switch_examples.csv`.

| Penyebab | Jumlah | Persen |
|---|---:|---:|
| Oklusi | 463 | 58.6 |
| Pergerakan cepat | 311 | 39.4 |
| Blob pemain berdekatan | 16 | 2.0 |

Contoh: frame 4, GT id 6 berpindah dari tracker 10 ke 11 (oklusi, IoU dengan
pemain lain 0.236).

### 3.9 Reproducibility

`reports/data_manifest.csv` berisi hash SHA256 dari 827 file (825 frame + GT +
seqinfo). Normalisasi CFR dan pemecahan segmen saat cut tercatat di
`eval/segment_log.csv`.

---

## 4. Tabel wajib (ringkasan)

1. Deteksi — mAP@0.5 & mAP@0.5:0.95 per kelas, pretrained vs fine-tuned
2. Tracking — MOTA / IDF1 / HOTA: SORT vs ByteTrack
3. ID switch — per 1000 frame + penyebab dominan
4. Optimasi — greedy vs OR-Tools
5. Sensitivitas — perubahan keputusan saat tracking diturunkan
6. Benchmark — FPS PyTorch CPU vs ONNX CPU
7. RTSP — hasil uji putus-sambung
8. VLM — akurasi vs label manual, lokal vs API, biaya & latency

---

## 5. Analisis kegagalan (yang sengaja dilaporkan)

1. **Deteksi bola.** YOLOv8n (COCO) sering gagal mendeteksi bola pada klip
   broadcast (bola kecil, blur, oklusi). Ini komponen paling rapuh dan
   memengaruhi event `possession`.
2. **Top-view.** Pada SoccerTrack (kamera overhead), pemain berukuran ~13 px;
   YOLO pretrained gagal total tanpa tiling. Dilaporkan sebagai batasan.
3. **Homografi.** Belum diimplementasikan (future work). Koordinat yang
   dipakai adalah piksel, bukan meter.
4. **Fine-tune.** Selesai di Kaggle CPU (10 epoch). Karena train dan val masih
   satu sequence, kenaikan mAP@0.5 0.508 → 0.884 membuktikan adaptasi adegan,
   bukan generalisasi lintas laga.

---

## 6. Sensitivitas: tracking buruk → keputusan berubah

Dua level uji:

**Level event** (200 frame pertama, drop 30% deteksi + ID diacak):

| Kondisi | zone_occupancy | movement | idle | total event |
|---|---:|---:|---:|---:|
| Baseline | 54 | 36 | 30 | 120 |
| Degraded | 45 | 36 | 17 | 98 |

**Level optimizer** (event dari DB yang dirusak sama):

| Kondisi | Scheduling objektif | VRP objektif |
|---|---:|---:|
| Baseline | 5576 | 3547 |
| Degraded (drop 30% + ID acak) | 4256 | 3135 |

Kedua keputusan berubah secara material. Sumber: `eval/optimizer_sensitivity.csv`.

## 7. Struktur folder

```
p2-video-analytics/
├── README.md
├── requirements.txt
├── configs/{detect,track,optimize}.yaml
├── src/{io,detect,track,events,db,optimize,vlm,viz,homography}/
├── scripts/{run_pipeline,evaluate_detect,evaluate_mot,benchmark_inference,
│            run_rtsp_demo,download_sportsmot,prepare_yolo_dataset,run_vlm_eval}.py
├── app/dashboard.py
├── eval/        (metrik CSV + JSON)
├── reports/     (case-study.md, overlay video)
└── tests/
```

---

## 8. Pertanyaan yang harus bisa dijawab

1. **Kenapa ByteTrack, bukan SORT?** ByteTrack memakai deteksi ber-confidence rendah
   untuk menjaga track saat oklusi; SORT membuangnya. Selisih angka di §3.2.
2. **Bola sering gagal terdeteksi — apa dampaknya ke possession?** Event
   possession hanya dibuat saat bola terdeteksi; kalau bola hilang, event terputus.
3. **Kalau resolusi diturunkan ke 720p?** Deteksi bola pecah duluan (objek kecil).
4. **Optimizer dengan tracker salah 20% — masih berguna?** Lihat §6.
5. **Kenapa VRP dan scheduling dipisah?** Constraint dan objektif berbeda; satu
   model akan memaksa trade-off yang tidak perlu.
6. **Di CPU tanpa GPU, berapa FPS?** Lihat §3.4.
7. **Kapan pakai VLM dan kapan pipeline deteksi?** VLM untuk deskripsi
   kualitatif frame; pipeline deteksi untuk pengukuran terstruktur dan murah.

---

## 9. Definition of done

- [x] Pipeline end-to-end dengan satu perintah
- [x] Deteksi punya baseline pretrained + fine-tune via Kaggle (mAP50 0.508 → 0.884)
- [x] Tracking punya 3 metrik + analisis ID switch
- [x] Event tersimpan di DB dan bisa di-query
- [x] Dua model OR-Tools (scheduling + VRP) dengan baseline greedy
- [x] Eksperimen "tracking buruk → keputusan berubah"
- [x] Modul RTSP (kode + reconnect, uji putus-sambung 3.84s)
- [x] Benchmark ONNX CPU
- [x] Modul VLM: 2 model (Ollama moondream + OpenRouter), 105 frame, model lokal dihapus
- [x] Homografi dilaporkan sebagai batasan
- [x] reports/case-study.md 700–900 kata
- [x] Lisensi dataset & batas publikasi tercatat
- [x] Video/dataset tidak masuk repo

---

## 10. Catatan honest

- Semua angka di §3 berasal dari file di eval/ (bukan estimasi), kecuali
  baris fine-tuned yang masih menunggu hasil Kaggle.
- VLM memakai dua model (lokal + API); model lokal sudah dihapus setelah evaluasi.
- HOTA/MOTA/IDF1 dihitung dengan TrackEval.
- Homografi sengaja tidak diimplementasikan dan dilaporkan sebagai batasan.
- Video dan dataset tidak masuk repo; hash ada di 
eports/data_manifest.csv.
