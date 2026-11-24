# Case Study — Dari Rekaman Menjadi Keputusan: Menguji Rantai Penuh Video Analytics

## Masalah

Kebanyakan project computer vision berhenti di angka mAP. Saya ingin menjawab pertanyaan yang lebih jauh: apakah angka itu berarti apa pun bagi keputusan di hilir? Kalau tracker salah 20%, apakah jadwal istirahat yang dihasilkan optimizer masih bisa dipercaya? Project ini menguji rantai penuh — video → deteksi → tracking → event → database → optimizer — lalu menunjukkan di mana rantai itu patah.

## Data dan batasan

Saya memakai SportsMOT (CC BY-NC 4.0): 825 frame klip basket NBA, 25 fps, 1280×720, anotasi MOT. Video dan dataset tidak masuk repo karena lisensi melarang redistribusi; yang dipublikasikan hanya metrik, visualisasi turunan, dan `reports/data_manifest.csv` berisi hash SHA256 dari 827 file. Dua batasan disadari sejak awal: tidak ada GPU lokal (inferensi CPU), dan SportsMOT hanya melabeli pemain — bola tidak punya ground truth. Karena itu deteksi bola hanya bisa dianalisis secara deskriptif.

## Metode

Pipeline dibagi menjadi lapis yang bisa diuji terpisah. Deteksi memakai YOLOv8n pretrained, dengan fine-tuning di Kaggle sebagai pembanding. Tracking memakai ByteTrack sebagai metode utama dan SORT sederhana (Kalman + Hungarian) sebagai baseline. Normalisasi CFR dan deteksi cut diterapkan sebelum tracking; tracker di-reset di setiap segmen. Event diekstrak menjadi occupancy zona, idle, movement, dan possession, lalu disimpan di SQLite dengan traceability per frame. Optimizer memakai OR-Tools: scheduling pemerataan menit bermain dan VRP rute kru kamera, keduanya dibandingkan dengan greedy. Terakhir, VLM zero-shot diuji sebagai pendekatan alternatif terhadap pipeline deteksi yang deterministik.

## Hasil

Pada klip uji, YOLOv8n pretrained mencapai mAP@0.5 0.508 dan mAP@0.5:0.95 0.296. Setelah fine-tune 10 epoch di Kaggle CPU, mAP@0.5 naik menjadi 0.884 dan mAP@0.5:0.95 menjadi 0.547. Saya tidak mengklaim itu generalisasi: train dan val berasal dari sequence yang sama, jadi angka itu membuktikan adaptasi adegan, bukan kemampuan lintas laga. ByteTrack mengungguli SORT di semua metrik: HOTA 0.286 vs 0.229, MOTA −0.098 vs −0.204, IDF1 0.211 vs 0.148, dan ID switch 185 vs 224 per 1000 frame. Angka MOTA yang negatif bukan bug: YOLO mendeteksi penonton dan wasit yang tidak ada di GT, sehingga false positive mendominasi. Setelah detector fine-tuned dipakai ulang untuk tracking, MOTA ByteTrack melonjak ke 0.946 di sequence latih dan 0.917 di sequence held-out yang tidak pernah dilihat saat fine-tune. HOTA held-out naik dari 0.421 ke 0.778. Ini mengubah kesimpulan awal: bottleneck ada di deteksi, bukan di asosiasi tracker.

Analisis ID switch menemukan 790 perubahan pemetaan, dengan penyebab dominan oklusi (58.6%), pergerakan cepat (39.4%), dan blob pemain berdekatan (2.0%). Deteksi bola awalnya bahkan lebih rapuh: dari 104 frame yang disampel, 103 tidak menghasilkan deteksi bola sama sekali (99.0%), sehingga tidak ada satu pun event `possession` yang terbentuk. Saya memperbaikinya dengan ambang confidence terpisah untuk bola (0.005) dan pelacakan bola nearest-neighbor lintas frame. Hasilnya 154 deteksi pada 104 frame, frame tanpa bola turun ke 25.0%, dan 47 event `possession` akhirnya terbentuk. Optimizer juga tidak lagi memakai data sintetis: scheduling sekarang mengonsumsi kelelahan dari event DB dan mengalahkan greedy 21.4%, sementara VRP mengalahkan greedy 11.7%. Saat event sengaja dirusak, kedua nilai objektif berubah — jadi keputusan hilir memang sensitif terhadap kualitas tracking.

OR-Tools tetap memberi nilai: deviasi jadwal 0 dan total jarak VRP turun dari 353 (greedy) menjadi 211 (−40%) dengan waktu 10 detik. Benchmark inferensi CPU: PyTorch 17.5 FPS, ONNX Runtime 16.5 FPS pada imgsz 640. Uji RTSP dengan MediaMTX menunjukkan stream pulih 3.84 detik setelah diputus. VLM diuji pada 105 frame dengan dua model: OpenRouter free vision (56 frame) dan moondream lokal via Ollama (49 frame). Akurasi jumlah pemain hanya 0.200 exact dan 0.400 dengan toleransi ±1 — moondream mengembalikan caption generik dengan angka konstan 12, sementara OpenRouter memberi 8–10. Model lokal sudah dihapus bersih setelah evaluasi, biaya USD 0.

Eksperimen sensitivitas memberi kesimpulan yang paling saya cari: ketika 30% deteksi dibuang dan ID diacak, jumlah event turun dari 120 menjadi 98 (−18%), dengan komponen `idle` turun 43%. Keputusan hilir yang bergantung pada idle jadi tidak stabil. Tracking harus berada di atas ambang tertentu sebelum optimizer dipakai.

## Kesalahan pertama

Kesalahan pertama terjadi sebelum baris kode tracking ditulis. Saya mengira state ByteTrack akan otomatis mereset antar video. Tidak. State-nya persisten, sehingga pada klip kedua ID mulai dari nomor terakhir klip pertama. Bug ini tidak terlihat pada smoke test satu klip; baru muncul saat evaluasi dua klip. Perbaikannya: reset tracker eksplisit setelah setiap klip, dan proses setiap segmen hasil deteksi cut secara terpisah.

Kesalahan kedua adalah mengira VLM bisa langsung dipakai. Gemini kena kuota harian dengan `retry_delay` 82621 detik (sekitar 23 jam). Saya menambahkan fallback OpenRouter vision gratis, lalu menemui masalah lain: model reasoning menghabiskan semua token sebelum menulis JSON. Perbaikannya: naikkan `max_tokens`, ulangi bila konten kosong, dan simpan prediksi inkremental supaya rate limit tidak menghanguskan hasil.

## Yang akan saya lakukan berbeda

Saya akan menulis test integrasi dua klip dan uji integritas data sejak awal — total event per klip, jumlah deteksi bola, dan distribusi ID. Tiga kegagalan di atas tertangkap dalam hitungan detik. Saya juga akan memisahkan evaluasi deteksi dari tracking lebih awal, supaya mAP rendah tidak menyamar sebagai kegagalan asosiasi.

## Kesimpulan

Rantai ini memang patah di deteksi: over-detection merambat ke tracking (MOTA negatif) dan ke event (occupancy tercemar). Tetapi optimizer tetap menunjukkan nilai ketika datanya bersih — selisih 40% terhadap greedy tidak bisa diabaikan. Untuk pemakaian nyata, saya akan memperbaiki deteksi bola lebih dulu, baru menyentuh optimizer. Pelajarannya sederhana dan bisa dipakai ulang: ukur setiap lapis, jangan hanya lapis terakhir, dan laporkan kegagalan sebagai temuan — bukan sebagai angka yang disembunyikan di balik rata-rata.
