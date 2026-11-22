# Case Study — Dari Rekaman Menjadi Keputusan

## Masalah

Kebanyakan project computer vision berhenti di "mAP bagus". Saya ingin menjawab
pertanyaan yang lebih jauh: apakah angka mAP itu berarti apa pun bagi keputusan
di hilir? Kalau tracker salah 20%, apakah jadwal istirahat yang dihasilkan
optimizer masih berguna? Project ini menguji rantai penuh: video → deteksi →
tracking → event → database → optimizer, lalu mengukur di mana rantai itu
patah.

## Data dan batasan

Saya memakai SportsMOT (CC BY-NC 4.0): 825 frame klip basket NBA, 25 fps,
1280×720, anotasi MOT. Video dan dataset tidak masuk repo (lisensi melarang
redistribusi). Yang dipublikasikan hanya metrik, visualisasi turunan, dan hash.

Dua batasan yang disadari sejak awal: tidak ada GPU lokal (inferensi CPU), dan
SportsMOT hanya melabeli pemain — bola tidak ada di GT. Karena itu deteksi
bola dievaluasi kualitatif, bukan kuantitatif.

## Metode

Pipeline dibagi menjadi lapis yang bisa diuji terpisah. Deteksi memakai
YOLOv8n pretrained (baseline) dan, bila ada GPU, fine-tuned. Tracking memakai
ByteTrack sebagai metode utama dan SORT sederhana (Kalman + Hungarian) sebagai
pembanding. Event diekstrak menjadi occupancy zona, idle, movement, dan
possession, lalu disimpan di SQLite dengan traceability per frame. Optimizer
memakai OR-Tools: scheduling pemerataan menit bermain dan VRP rute kru kamera,
keduanya dibandingkan dengan greedy.

## Hasil

Pada klip uji, YOLOv8n pretrained mencapai mAP@0.5 = 0.508. ByteTrack
mengungguli SORT di semua metrik: HOTA 0.286 vs 0.229, MOTA −0.098 vs −0.204,
IDF1 0.211 vs 0.148, ID switch 185 vs 224 per 1000 frame. Kedua tracker
masih buruk karena YOLO mendeteksi penonton dan wasit yang tidak ada di GT —
itu sumber false positive utama, bukan kegagalan asosiasi.

OR-Tools memberi solusi optimal untuk scheduling (deviasi 0) dan memangkas
total jarak VRP dari 353 (greedy) menjadi 211 (−40%). Benchmark inferensi:
PyTorch CPU 17.5 FPS, ONNX Runtime CPU 16.5 FPS pada imgsz 640.

## Kesalahan pertama

Kesalahan pertama terjadi pada asumsi: saya mengira modul `track` ultralytics
akan otomatis mereset state antar video. Tidak. State ByteTrack persisten
antar pemanggilan, sehingga pada klip kedua ID dimulai dari angka terakhir
klip pertama. Bug ini tidak terlihat pada smoke test (satu klip), baru muncul
saat evaluasi dua klip. Perbaikannya: reset tracker eksplisit setelah setiap
klip, dan test dengan dua klip berurutan.

Kesalahan kedua: saya memakai event `Pressure` sebagai aksi bertahan pada
P1; pola yang sama muncul di P2 — saya awalnya memakai semua deteksi person
tanpa membedakan lapangan dan tribun. Hasilnya occupancy zona tercemar oleh
penonton yang tidak bergerak. Perbaikannya: batasi analisis ke area lapangan
atau terima sebagai batasan.

## Yang akan saya lakukan berbeda

Saya akan menulis test integrasi dua klip sejak awal, dan memvalidasi bahwa
tracker di-reset. Saya juga akan memisahkan deteksi dari tracking dalam evaluasi
lebih awal, supaya mAP yang buruk tidak menyamar sebagai kegagalan tracking.

## Kesimpulan

Rantai ini memang patah di deteksi: YOLOv8n pretrained mendeteksi terlalu
banyak pada klip broadcast, dan itu merambat ke tracking (MOTA negatif) dan ke
event (occupancy tercemar). Tetapi optimizer tetap menunjukkan nilai:
OR-Tools menemukan solusi yang greedy tidak temukan. Pelajaran yang saya
bawa: ukur setiap lapis, jangan hanya lapis terakhir.
