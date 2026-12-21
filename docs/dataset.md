# Dataset training `myvoice`

Dokumen ini menjelaskan bagaimana 351 klip training dibuat dari empat stem vokal,
termasuk diagram alur, parameter, rumus yang benar-benar dipakai
`scripts/prepare_dataset.py`, dan gate QC `scripts/inspect_dataset.py`.

Ringkasan: **351 klip · 35,02 menit · 168,1 MB · 40 kHz mono 16-bit · 3–10 detik**.
Sumbernya 4 file vokal (total 68,05 menit), jadi yield klip ±51,5% dari durasi
sumber. Satu file (`POKEMON`) dikecualikan karena mengandung music bed.

## 1. Sumber dan hasil

| Sumber (disingkat) | Durasi | Speech ratio | Peak | Klip | Menit klip | Skip senyap / pendek / clipping |
|---|---:|---:|---:|---:|---:|---:|
| `1_2b86b016…_(Vocals)` | 20,0 mnt | 51,7% | +1,32 dBFS | 60 | 5,73 | 65 / 43 / 0 |
| `1_e312b143…_(Vocals)` | 12,4 mnt | 51,5% | +0,94 dBFS | 48 | 4,29 | 32 / 22 / 0 |
| `AFK SUPREME+ [G9Om…]` | 24,6 mnt | 66,7% | +3,20 dBFS | 159 | 16,26 | 22 / 36 / 0 |
| `AFK DESA IMPIAN [kdn…]` | 11,1 mnt | 75,3% | +3,01 dBFS | 84 | 8,74 | 2 / 12 / 0 |
| **Total** | **68,1 mnt** | — | — | **351** | **35,02** | **121 / 113 / 0** |

Catatan:

- Peak di atas 0 dBFS mungkin karena sumber berupa float yang dinormalisasi;
  bukan berarti sampelnya ter-clipping. `clip_ratio` keempat sumber 0,0000%.
- `POKEMON` (12,9 menit) dikecualikan: hanya 1 event senyap >1 detik dan mean
  −16,5 dBFS, tanda ada music bed di sepanjang file.
- Distribusi durasi klip: min **3,02 s**, median **5,86 s**, mean **5,99 s**,
  maks **9,91 s**.

## 2. Diagram alur

```mermaid
flowchart TD
    A["raw/ + model/<br/>audio sumber"] --> B["pilih 4 stem vokal<br/>POKEMON dikecualikan"]
    B --> C["ffmpeg decode<br/>40 kHz mono float32"]
    C --> D["frame 1024 sampel (25,6 ms)<br/>RMS → dBFS"]
    D --> E["threshold adaptif P10/P50<br/>median filter 7 frame"]
    E --> F["run bicara<br/>merge gap ≤ 0,6 s"]
    F --> G["potong blok 3–10 s<br/>cut di energi minimum"]
    G --> H{"QC klip"}
    H -->|lolos| I["WAV 16-bit<br/>+ fade 5 ms"]
    H -->|gagal| J["buang<br/>senyap / pendek / clipping"]
    I --> K["dataset/clips<br/>351 klip · 35,02 mnt"]
    K --> L["gate inspect_dataset.py<br/>format, level, DC, silence"]
    L --> M["4 zip · 131,7 MB"]
    M --> N["filebin.net"]
    N --> O["molab: fetch + unzip"]
    O --> P["RVC preprocess<br/>40k/16k · f0 RMVPE · HuBERT 768"]
    P --> Q["filelist.txt + train<br/>300 epoch"]
```

Logika pemotongan lebih rinci:

```mermaid
flowchart LR
    A["mask frame"] --> B["run kontigu ≥ 0,35 s"]
    B --> C["merge gap ≤ 0,6 s"]
    C --> D{"blok ≥ 3 s?"}
    D -->|tidak| E["gabung blok berikut<br/>total ≤ 10 s, gap ≤ 3 s"]
    D -->|ya| F["potong blok > 10 s"]
    E --> F
    F --> G["cari cut 6–9 s<br/>di dB minimum"]
    G --> H["sisa ≥ 3 s jadi klip"]
    H --> I["QC level + speech ratio"]
```

## 3. Parameter yang dipakai

| Parameter | Nilai | Arti |
|---|---:|---|
| `SR` | 40.000 Hz | Sample rate output RVC v2 40k |
| `FRAME` / `HOP` | 1024 / 1024 sampel | Frame 25,6 ms, tanpa overlap |
| Median filter | 7 frame | ±179 ms, menghaluskan mask |
| Threshold | `min(max(P10+12, −55), −30)` lalu `min(·, P50−3)` | dBFS adaptif per file |
| Min durasi run | 0,35 s | 14 frame |
| `max_gap` | 0,6 s | Gap yang tetap digabung (23 frame) |
| `min_len` / `max_len` | 3 / 10 s | Batas keras durasi klip |
| `target_len` | 7,5 s | Titik tengah pencarian cut |
| Jendela cut | ±1,5 s → 6–9 s | Cari energi minimum |
| `join_gap` | 3 s | Blok pendek boleh disambung |
| `max_peak` | 0,95 | Normalisasi linear kalau peak lebih tinggi |
| `min_peak_dbfs` | −30 dBFS | Klip terlalu pelan dibuang |
| `min_speech_ratio` | 0,5 | Minimal 50% frame > −42 dBFS |
| `max_clip_ratio` | 1% | Maksimal sampel menempel di peak |
| Fade | 5 ms (200 sampel) | Menghindari klik di batas |
| Output | PCM 16-bit mono | `round(32767·clip(x,−1,1))` |

## 4. Rumus VAD energi

### 4.1 Framing dan RMS

Untuk sinyal mono $x[n]$ dengan panjang $L$ sampel, jumlah frame:

$$
N = 1 + \left\lfloor \frac{L - F}{H} \right\rfloor,
\qquad F = H = 1024
$$

(untuk $L \ge F$; kalau lebih pendek, $N=1$).

RMS dan level dBFS frame ke-$i$:

$$
\mathrm{RMS}_i = \sqrt{\frac{1}{F}\sum_{k=0}^{F-1} x[iH+k]^2 + 10^{-12}},
\qquad
D_i = 20\log_{10}\left(\mathrm{RMS}_i + 10^{-8}\right).
$$

### 4.2 Threshold adaptif

Ambil persentil ke-10 dan ke-50 dari semua $D_i$:

$$
T_0 = \min\left(\max(P_{10} + 12,\ -55),\ -30\right),
\qquad
T = \min(T_0,\ P_{50} - 3).
$$

Batas atas $P_{50}-3$ mencegah seluruh file dianggap bicara saat sumbernya
sangat berisik. Mask awal:

$$
m_i = \begin{cases}
1, & D_i > T,\\
0, & \text{lainnya}.
\end{cases}
$$

### 4.3 Median filter (majority)

Mask dihaluskan dengan jendela 7 frame; padding edge-replicate:

$$
m'_i = \mathbf{1}\left[\sum_{j=-3}^{3} m_{i+j} > 3.5\right].
$$

Efeknya: satu frame salah deteksi di tengah tidak langsung memecah blok, dan
satu frame senyap pendek tidak memotong kata.

### 4.4 Run dan merge

Run adalah blok kontigu $m'_i=1$:

$$
R = \{(s,e) \mid m'_s=1,\ m'_{s-1}=0,\ m'_e=0,\ m'_{e-1}=1\}.
$$

Buang run lebih pendek dari 0,35 s (14 frame). Lalu gabungkan dua run jika
jaraknya ≤ 0,6 s (23 frame):

$$
\text{merge}(s_1,e_1),(s_2,e_2)
\quad\text{jika}\quad
s_2 - e_1 \le 23.
$$

## 5. Rumus pemotongan klip

### 5.1 Batas blok

Run frame $(s,e)$ dipetakan ke sampel:

$$
a = sH,
\qquad
b = \min\left(L,\ eH + F\right).
$$

Blok dengan $b-a < 3SR$ disambung ke blok berikutnya bila totalnya ≤ $10SR$
dan gap-nya ≤ $3SR$. Kalau tetap < 3 s, blok dibuang (`skipped_short`).

### 5.2 Cut di energi minimum

Selama sisa blok $>10$ s, cari titik potong di sekitar target 7,5 s:

$$
lo = pos + 6SR,
\qquad
hi = pos + 9SR,
$$

$$
l = \left\lfloor \frac{lo}{H} \right\rfloor,
\qquad
u = \max\left(l+1,\ \left\lfloor \frac{hi}{H} \right\rfloor\right),
$$

$$
c = H\left(l + \arg\min_{l \le j < u} D_j\right),
$$

lalu clamp:

$$
c \leftarrow \min\left(\max(c,\ pos + 3SR),\ pos + 10SR\right).
$$

Klip berikutnya mulai dari $pos \leftarrow c$. Sisa terakhir disimpan bila
≥ 3 s; kalau kurang, masuk `skipped_short`.

### 5.3 QC per klip

Peak klip:

$$
P = \max_n |x[n]|.
$$

Klip dibuang jika:

$$
P < 10^{-30/20} \approx 0{,}0316
\quad\text{(terlalu pelan)},
$$

atau speech ratio-nya:

$$
r = \frac{1}{K}\sum_{k=0}^{K-1}
\mathbf{1}\left[\mathrm{RMS}_k > 10^{-42/20}\right] < 0{,}5,
$$

atau clipping ratio-nya:

$$
C = \frac{1}{N}\sum_{n=0}^{N-1}
\mathbf{1}\left[|x[n]| \ge 0{,}999P\right] > 0{,}01.
$$

Kalau $P > 0{,}95$, klip dinormalisasi linear (bukan limiter):

$$
x'[n] = x[n]\cdot\frac{0{,}95}{P}.
$$

Fade 5 ms (200 sampel) di kedua ujung; ramp linear 0→1 lalu 1→0:

$$
x''[n] = x'[n]\cdot
\begin{cases}
n/199, & n < 200,\\
(N-1-n)/199, & n \ge N-200,\\
1, & \text{lainnya}.
\end{cases}
$$

Terakhir, kuantisasi PCM 16-bit:

$$
q[n] = \operatorname{round}\left(32767\cdot
\operatorname{clip}(x''[n],-1,1)\right).
$$

## 6. Gate QC dataset

`scripts/inspect_dataset.py` membaca ulang semua WAV dan menolak dataset bila
ada satu klip yang melanggar:

| Pemeriksaan | Rumus / ambang | Arti |
|---|---|---|
| Sample rate | $= 40.000$ Hz | Harus 40k |
| Channel | $= 1$ | Mono |
| Bit depth | $= 16$ | PCM 16-bit |
| Durasi | $3 \le t \le 10{,}05$ s | Toleransi 0,05 s |
| Peak | $P < 0{,}9999$ dan $P \ge 0{,}03$ | Tidak clipping, tidak terlalu pelan |
| Silence ratio | $\frac{1}{K}\sum \mathbf{1}[\mathrm{RMS}_k < -45\text{ dBFS}] \le 0{,}6$ | Frame 20 ms |
| DC offset | $\lvert \frac{1}{N}\sum x[n] \rvert \le 0{,}01$ | Tidak ada bias DC |

Hasil pemeriksaan 21 Des 2026: **351 klip, 35,0 menit, 168 MB, 0 masalah**;
durasi min/median/maks 3,02 / 5,86 / 9,91 s.

## 7. Dari klip ke training

### 7.1 Paket transfer

`scripts/make_upload_zips.py` membagi klip menjadi 4 bagian:

$$
P = \left\lceil \frac{351}{4} \right\rceil = 88,
$$

sehingga ukuran bagian menjadi 88, 88, 88, dan 87 klip. Kompresi
`ZIP_DEFLATED` level 1; total 4 zip **131,7 MB** (lebih tahan gangguan daripada
satu file 132 MB). Nama harus `rvc-clips-01.zip` … `rvc-clips-04.zip` karena
`cloud/molab_fetch.sh` mengulang `01..04`.

### 7.2 Preprocessing RVC

Di sandbox, setiap klip melewati:

1. `train/preprocess.py` → WAV 40 kHz (`0_gt_wavs`) dan 16 kHz (`1_16k_wavs`),
   dengan `per=12` agar klip 3–10 detik tidak dipotong lagi.
2. `train/dataset/extract_f0.py` (RMVPE) → f0 pada ±100 frame/detik
   (`2a_f0`, `2b-f0nsf`).
3. `train/dataset/extract_hubert_feature.py` (v2) → fitur 768 dimensi pada
   ±50 frame/detik (`3_feature768`).
4. `filelist.txt` dibuat pipeline, format
   `gt_wav|feature|f0|f0nsf|speaker` (kolom terakhir `0`).
5. `train/train.py` 300 epoch, batch 8 → `myvoice.pth`.
6. `train/train_index.py` → FAISS IVF1627, `nprobe=1`, dim 768.

Perkiraan jumlah vektor untuk 35,02 menit:

$$
N_{\text{fitur}} \approx 50 \times 2101{,}34 \approx 105.000,
\qquad
N_{f0} \approx 100 \times 2101{,}34 \approx 210.000.
$$

Rentang `nlist` yang disarankan dokumentasi RVC adalah
$4\sqrt{N}$ … $16\sqrt{N}$; untuk $N \approx 105.000$ hasilnya ±1.300–5.200,
jadi **1627** masih wajar. `nprobe=1` cukup untuk inference real-time.

## 8. Cara mengulang dan memeriksa

```powershell
# buat ulang klip + manifest
.venv\Scripts\python.exe scripts\prepare_dataset.py --exclude POKEMON --clean

# gate QC (keluar kode 1 kalau ada masalah)
.venv\Scripts\python.exe scripts\inspect_dataset.py

# statistik per sumber (durasi, peak, jumlah jeda)
.venv\Scripts\python.exe scripts\inspect_dataset.py --sources

# paket untuk filebin
.venv\Scripts\python.exe scripts\make_upload_zips.py
```

`dataset/manifest.json` menyimpan parameter run, statistik per sumber, dan
daftar setiap klip (`clip`, `source`, `start_s`, `end_s`, `duration_s`), jadi
asal setiap klip bisa ditelusuri kembali ke file sumber.

## 9. Keterbatasan

- VAD berbasis energi, bukan model ASR; musik pelan, napas, atau reverb bisa
  ikut terambil. Ini salah satu dugaan penyebab timbre masih agak robot.
- Yield 51,5% berarti hampir separuh durasi sumber dibuang (senyap, terlalu
  pendek, atau terlalu pelan). Menambah sumber bersih lebih berguna daripada
  menaikkan epoch.
- Dataset ini tidak menyimpan label transkrip; RVC hanya memakai fitur HuBERT,
  f0, dan retrieval, bukan teks.

Untuk angka loss, timeline, dan masalah saat training, lihat
[`training-run.md`](training-run.md). Untuk ide perbaikan kualitas, lihat
[`references.md#kalau-suara-masih-robot`](references.md#kalau-suara-masih-robot).
