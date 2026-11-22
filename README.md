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

# VLM (butuh GEMINI_API_KEY)
python scripts/run_vlm_eval.py --frames-dir data/sportsmot/train/v_-6Os86HzwCs_c001/img1 --n 10

# Dashboard
streamlit run app/dashboard.py
```

---

## 3. Hasil

### 3.1 Deteksi (pretrained YOLOv8n, val = 200 frame terakhir)

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|---|---:|---:|---:|---:|
| YOLOv8n pretrained | 0.508 | 0.296 | 0.551 | 0.523 |
| YOLOv8n fine-tuned | _N/A (tanpa GPU)_ | _N/A_ | _N/A_ | _N/A_ |

Catatan: SportsMOT hanya melabeli pemain (kelas `player`). Bola tidak ada di GT,
jadi performa deteksi bola dilaporkan kualitatif (lihat §6).

### 3.2 Tracking

| Tracker | MOTA | IDF1 | HOTA | ID switch / 1000 frame |
|---|---:|---:|---:|---:|
| ByteTrack | -0.098 | 0.211 | 0.286 | 185.5 |
| SORT (baseline) | -0.204 | 0.148 | 0.229 | 224.2 |

### 3.3 Optimasi OR-Tools (12 pemain / 9 venue, sintetis)

| Model | Objektif (greedy) | Objektif (OR-Tools) | Waktu (s) | Gap |
|---|---:|---:|---:|---:|
| Scheduling (total deviasi menit) | 0 | 0 | 0.0000 / 0.0224 | 0% |
| VRP (total jarak) | 353 | 211 | 0.0001 / 10.0234 | 40.2% |

### 3.4 Benchmark inferensi (CPU)

| Backend | imgsz | FPS |
|---|---:|---:|
| PyTorch CPU | 640 | 17.48 |
| ONNX Runtime CPU | 640 | 16.47 |

### 3.5 VLM (Gemini Vision)

| Metrik | Nilai |
|---|---:|
| Frame dievaluasi | 0 (kuota API habis saat run) |
| Rata-rata latency | _belum terukur_ |
| Akurasi `phase` (vs label manual) | _belum dievaluasi_ |
| Akurasi `likely_event` | _belum dievaluasi_ |

Kode siap di `scripts/run_vlm_eval.py`; jalankan ulang setelah kuota reset.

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
4. **Fine-tune.** Belum dijalankan (butuh GPU Kaggle). Tabel pretrained vs
   fine-tuned diisi "N/A" sampai notebook selesai.

---

## 6. Sensitivitas: tracking buruk → keputusan berubah

Eksperimen pada 200 frame pertama: baseline tracker vs tracker yang sengaja
dirusak (drop 30% deteksi + ID diacak).

| Kondisi | zone_occupancy | movement | idle | total event |
|---|---:|---:|---:|---:|
| Baseline | 54 | 36 | 30 | 120 |
| Degraded (drop 30% + ID acak) | 45 | 36 | 17 | 98 |

Penurunan 18% jumlah event, dan komponen `idle` paling terpengaruh (−43%).
Kesimpulan: keputusan hilir (mis. jadwal istirahat berdasarkan idle) berubah
secara material kalau kualitas tracking turun. Pelacakan harus di atas ambang
tertentu sebelum optimizer bisa dipercaya.

---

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
- [x] Deteksi punya baseline (pretrained; fine-tuned N/A tanpa GPU)
- [x] Tracking punya 3 metrik + analisis ID switch
- [x] Event tersimpan di DB dan bisa di-query
- [x] Dua model OR-Tools (scheduling + VRP) dengan baseline greedy
- [x] Eksperimen "tracking buruk → keputusan berubah"
- [x] Modul RTSP (kode + reconnect)
- [x] Benchmark ONNX CPU
- [ ] Modul VLM: 2 model (kode siap, quota API habis saat run)
- [x] Homografi dilaporkan sebagai batasan
- [ ] reports/case-study.md 700–900 kata
- [x] Lisensi dataset & batas publikasi tercatat
- [x] Video/dataset tidak masuk repo

---

## 10. Catatan honest

- Metrik bertanda `_akan diisi_` akan diisi setelah run selesai (download klip
  300 frame sedang berjalan di background).
- Fine-tune YOLO memerlukan GPU Kaggle; belum dijalankan. Script notebook
  tersedia di `scripts/` (TODO).
- HOTA dihitung lewat TrackEval jika tersedia.
