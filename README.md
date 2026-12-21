<div align="center">

# RVC_JARFISHH

**Model RVC v2 40k dari suara [@JARFISH](https://www.youtube.com/@JARFISH) untuk voice changer real-time di PC lokal.**

[Model di Hugging Face](https://huggingface.co/Kizter/Jarfish) · [Dataset](docs/dataset.md) · [Training run](docs/training-run.md) · [Referensi & inspirasi](docs/references.md) · [Runbook molab](cloud/README.md) · [Konvensi kerja](AGENTS.md)

</div>

Proyek belajar: potong dataset dari audio publik, latih model RVC v2 di GPU
cloud, lalu pakai hasilnya sebagai voice changer real-time dengan
[w-okada/voice-changer](https://github.com/w-okada/voice-changer). Training di
molab (RTX Pro 6000 Blackwell 96 GB), inference di GTX 1650 4 GB / i5-13400F /
16 GB RAM.

> [!NOTE]
> **Status: selesai.** Fase 0–2 diverifikasi lewat gate otomatis; Fase 3
> (voice changer real-time) dan Fase 4 (polish) sudah dicek manual oleh pemilik
> proyek dan dinyatakan benar (20 Des 2026). Pemilik suara memberi izin
> publikasi, dan model sudah diunggah ke
> [Hugging Face](https://huggingface.co/Kizter/Jarfish). Repo GitHub ini tetap
> berisi kode dan dokumentasi saja.

## Ringkasan

| Item | Nilai |
|---|---|
| Model | `myvoice` — RVC v2, 40 kHz, f0 via RMVPE |
| Sumber suara | Konten kreator [@JARFISH](https://www.youtube.com/@JARFISH) |
| Dataset | 351 klip, 35,0 menit, 40 kHz mono 16-bit, 3–10 detik/klip |
| Training | 300 epoch, batch 8, 12.300 step, ±31 menit di molab |
| Artefak | `myvoice.pth` 55,2 MB + `myvoice.index` 200,5 MB (FAISS IVF1627, dim 768) |
| Inference | Real-time di PC lokal, diverifikasi manual |
| Publikasi | [huggingface.co/Kizter/Jarfish](https://huggingface.co/Kizter/Jarfish) — `.pth`, `.index`, dan model card |

Uji dengar: **cukup memuaskan dan cocok**, dengan catatan timbre masih agak
robot. Dugaan penyebabnya kebersihan sampel, bukan arsitektur atau jumlah epoch.
Urutan percobaan perbaikannya ada di
[`docs/references.md#kalau-suara-masih-robot`](docs/references.md#kalau-suara-masih-robot).

## Alur kerja

```text
raw/ + model/             audio sumber (read-only)
      │
      ▼  scripts/prepare_dataset.py      potong adaptif + QC
dataset/clips/            351 klip 40 kHz mono
      │
      ▼  scripts/make_upload_zips.py → filebin.net → cloud/molab_fetch.sh
sandbox molab             /marimo/data/clips
      │
      ▼  cloud/molab_pipeline.sh         7 tahap, gate per tahap
      │    preprocess → f0 RMVPE → HuBERT v2 → config → filelist → train → FAISS
      ▼
marimo/out/myvoice.pth + myvoice.index
      │
      ▼  unduh lewat /api/files/download
models/myvoice/           artefak lokal
      │
      ▼  Fase 3–4: w-okada/voice-changer + penyesuaian
voice changer real-time di PC
```

Training dipisah dari inference karena PC lokal tidak kuat melatih, sedangkan
inference harus lokal agar latensi rendah dan tidak terkena batas sesi molab
(12 jam / idle 90 menit).

## Status per fase

| Fase | Isi | Hasil |
|---|---|---|
| 0 | Lingkungan, `jq`, skill marimo-pair, struktur folder | Selesai |
| 1 | Potong + QC dataset | Selesai — 351 klip, 35,0 menit; `POKEMON` dikecualikan (music bed) |
| 2 | Training RVC di molab | Selesai — 300 epoch, 13 checkpoint + final; angka dan log ada di [`docs/training-run.md`](docs/training-run.md) |
| 3 | Voice changer real-time di PC | Selesai — diverifikasi manual oleh pemilik proyek |
| 4 | Polish / penyesuaian hasil | Selesai — diverifikasi manual oleh pemilik proyek |

## Artefak dan publikasi model

Model dipublikasikan di **[Kizter/Jarfish](https://huggingface.co/Kizter/Jarfish)**
dengan izin pemilik suara. Repo HF berisi dua biner dan model card; ukuran di
remote sudah diverifikasi sama persis dengan file lokal.

| File | Ukuran | Isi |
|---|---:|---|
| `myvoice.pth` | 55.223.661 B | Torch checkpoint final RVC v2 |
| `myvoice.index` | 200.480.419 B | FAISS IVF1627, `nprobe=1`, dim 768 |
| `README.md` | ~3 KB | Model card: izin, pemakaian, setelan, batasan |

> [!NOTE]
> GitHub menolak file lebih dari 100 MB, jadi `myvoice.index` tidak bisa masuk ke
> repo ini maupun GitHub Releases. Kedua biner sengaja di-host di Hugging Face;
> repo GitHub tetap menjaga kode + dokumentasi tanpa data pribadi.

Unduh ke `models/myvoice/`:

```powershell
.venv\Scripts\hf.exe download Kizter/Jarfish myvoice.pth myvoice.index --local-dir models\myvoice
```

Atau lewat tautan langsung:
[`myvoice.pth`](https://huggingface.co/Kizter/Jarfish/resolve/main/myvoice.pth) ·
[`myvoice.index`](https://huggingface.co/Kizter/Jarfish/resolve/main/myvoice.index).

## Isi repo

| Path | Isi |
|---|---|
| `scripts/prepare_dataset.py` | Pemotong dataset (VAD energi adaptif) + QC klip |
| `scripts/inspect_dataset.py` | Gate kualitas: durasi, level, clipping, format |
| `scripts/make_upload_zips.py` | Bagi klip jadi 4 zip untuk diunggah ke filebin |
| `scripts/molab_push.py` | Kirim script cloud ke sandbox molab (base64) + jalankan tahap |
| `cloud/molab_setup.sh` | Bangun ulang sandbox dari nol (repo, venv, aset, config) |
| `cloud/molab_fetch.sh` | Unduh + unzip dataset di sandbox |
| `cloud/molab_pipeline.sh` | Pipeline training 7 tahap dengan gate jumlah file |
| `cloud/README.md` | Runbook satu sesi molab dari setup sampai unduh artefak |
| `docs/dataset.md` | Dataset training: diagram alur, parameter, rumus VAD/QC, statistik per sumber |
| `docs/training-run.md` | Catatan run training `myvoice`: timeline, loss, masalah, verifikasi artefak |
| `docs/references.md` | Sumber, referensi, inspirasi, dan panduan perbaikan kualitas |
| `AGENTS.md` | Konvensi kerja, perintah, dan jebakan teknis |
| `.agents/skills/` | Skill `marimo-pair` untuk mengendalikan kernel molab dari lokal |

## Yang tidak ada di repo

`.gitignore` menahan path berikut agar repo tetap kecil dan audio tidak
terunggah:

| Path | Isi | Alasan |
|---|---|---|
| `raw/`, `model/` | Audio sumber (mix dan stem vokal) | Data asli, read-only |
| `dataset/` | 351 klip + manifest | Bisa dibuat ulang dari sumber |
| `models/` | `myvoice.pth` + `myvoice.index` | Biner besar; `.index` melebihi batas GitHub |
| `tools/` | `jq.exe` portable | Biner pihak ketiga |
| `.venv/` | Python lokal untuk script dataset | Bisa dibuat ulang |

Metadata model juga disimpan lokal di `models/myvoice/README.md`.

## Reproduksi

Butuh Git Bash, `ffmpeg`/`ffprobe`, Python 3.13 (`.venv`), akun molab dengan
GPU, dan internet (filebin + Hugging Face).

1. **Dataset** — potong audio sumber dan cek kualitasnya:

   ```powershell
   .venv\Scripts\python.exe scripts\prepare_dataset.py --exclude POKEMON --clean
   .venv\Scripts\python.exe scripts\inspect_dataset.py
   ```

2. **Sesi molab** — buka notebook baru, ambil URL + token, lalu kirim setup:

   ```powershell
   $env:MARIMO_TOKEN='<token>'
   $env:PATH="E:\Voice-Model\tools;$env:PATH"
   .venv\Scripts\python.exe scripts\molab_push.py --bin <bin-filebin> --start setup
   ```

   Jalankan probe yang dicetak lewat
   `.agents/skills/marimo-pair/scripts/execute-code.sh`. Setup ulang-from-scratch
   memakan ~92 detik.

3. **Dataset ke sandbox** — unggah 4 zip ke filebin, lalu `--start fetch`.

4. **Training** — `--start pipeline --env EXP=myvoice EPOCHS=300 BATCH=8`.

5. **Unduh artefak** sebelum sesi berakhir:

   ```powershell
   curl.exe -H "Authorization: Bearer $env:MARIMO_TOKEN" `
     -o models\myvoice\myvoice.pth `
     "https://<sandbox>/api/files/download?path=/marimo/out/myvoice.pth"
   ```

Urutan lengkap beserta contoh probe ada di [`cloud/README.md`](cloud/README.md).

## Hyperparameter training

| Parameter | Nilai |
|---|---|
| Arsitektur | RVC v2, `40k`, `f0=1` (RMVPE), `version=v2` |
| Pretrained | `f0G40k.pth` (G) + `f0D40k.pth` (D) dari `lj1995/VoiceConversionWebUI` |
| Epoch / batch | 300 / 8 (`save_every` 25) |
| Optimizer | Default RVC (`lr` G 1e-4, D 1e-4), `cache_all_data=false` |
| Data loader | 8 worker, `per=12` di preprocess (klip sudah 3–10 detik) |
| Output | `assets/weights/myvoice.pth` + `logs/myvoice/added_*.index` |

## Setelan inference (GTX 1650 4 GB)

| Setelan | Nilai | Catatan |
|---|---|---|
| Model | `myvoice.pth` + `myvoice.index` | Nama dasar harus sama |
| Pitch | 0 | Geser ±12 kalau register suara berbeda |
| Index rate | 0,5–0,75 | Turunkan ke 0,3–0,5 kalau terdengar metalik |
| Chunk | 112–192 ms | Kecil menambah pecah; besar menambah latensi |
| Extra | 8192 | Paling ringan untuk VRAM 4 GB |
| f0 method | RMVPE | Paling akurat untuk suara manusia |

Tutup aplikasi lain yang memakai GPU (browser dengan video, game) karena VRAM
4 GB cepat penuh. Angka di atas adalah titik awal; penyesuaian Fase 4 sudah
diverifikasi manual oleh pemilik proyek.

## Jebakan teknis

- **Payload kernel marimo < 32 KB.** File besar lewat `execute-code.sh` gagal
  dengan `Argument list too long`; script dikirim sebagai base64 dalam probe.
- **Jangan pasang torch ke venv molab.** `uv` menarik torch PyPI tanpa kernel
  `sm_120` dan menimpa torch sistem 2.11+cu130.
- **`configs/v2/40k.json` tidak ada di upstream RVC**; isinya sama dengan
  `configs/v1/40k.json`.
- **`filelist.txt` dan `assets/weights/` tidak dibuat otomatis**; tanpa keduanya
  training "sukses" di log tapi checkpoint tidak ada.
- **`extract_f0.py` hardcode `assets/rmvpe/rmvpe.pt`**, padahal file dari HF
  bernama `assets/rmvpe.pt`.
- **Sandbox molab tidak persisten** (HTTP 410 setelah idle 90 menit); setup
  dibuat idempoten supaya sesi baru siap dalam ~1,5 menit.

Daftar lengkap ada di [`AGENTS.md`](AGENTS.md#gotchas).

## Referensi

Daftar lengkap dan alasan tiap tautan ada di
[`docs/references.md`](docs/references.md). Yang paling sering dipakai:

- [RVC WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
  — repo yang dilatih ulang; lihat `docs/en/training_tips_en.md` dan
  `docs/en/faiss_tips_en.md`.
- [Aset pretrained](https://huggingface.co/lj1995/VoiceConversionWebUI) —
  HuBERT, RMVPE, `f0G40k`/`f0D40k`.
- [w-okada/voice-changer](https://github.com/w-okada/voice-changer) dan
  [tutorial RVC-nya](https://github.com/w-okada/voice-changer/blob/master/tutorials/tutorial_rvc_en_latest.md)
  — sumber arti `CHUNK`, `EXTRA`, `INDEX`, `TUNE`.
- [RVC Realtime VST](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/tree/main/RVCRealtimeVST)
  — alternatif plugin yang memuat `.pth` + `.index` langsung.
- [AI Hub — Dataset & Isolation](https://docs.aihub.gg/rvc/resources/dataset-isolation/)
  — penyebab artefak robotik dan cara membersihkan dataset.
- [RMVPE (arXiv 2306.15412)](https://arxiv.org/abs/2306.15412) — ekstraksi
  pitch yang dipakai model ini.
- [Seed-VC](https://github.com/Plachtaa/seed-vc) — zero-shot real-time VC,
  pembanding pendekatan.

## Izin dan penggunaan

- Token molab hanya lewat environment variable `MARIMO_TOKEN`, tidak pernah
  ditulis ke file atau commit; token dirotasi tiap sesi.
- Pemilik suara [@JARFISH](https://www.youtube.com/@JARFISH) sudah memberi izin
  untuk mempublikasikan model ini di GitHub dan di platform model suara. Izin
  ini tidak berlaku untuk suara orang lain.
- Model tidak untuk dipakai dengan nama, identitas, atau pernyataan atas nama
  kreator tersebut tanpa batasan yang disepakati; tampilkan bahwa ini hasil
  voice changer.
- RVC, VCClient, dan aset pretrained mengikuti lisensi proyek masing-masing;
  periksa sebelum mendistribusikan ulang kode atau model turunan.
