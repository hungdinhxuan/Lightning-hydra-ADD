# v9b-lite12: bản 12 layer distill từ v9b

`lite12` là bản rút gọn của v9b: giữ 12 trong 24 block w2v-BERT 2.0, train lại bằng knowledge distillation với v9b làm
teacher. Mục tiêu là tốc độ inference xấp xỉ Dec (v7), với error tăng tối đa 5% (tương đối) so với v9b.

- Ngày train: 2026-12-23, trên aisrc8, 1 GPU RTX PRO 6000 Max-Q, khoảng 5.5 giờ.
- Trạng thái: đạt mục tiêu trên subset của bench34. RTCFake 98.19 (v9b 98.11). **Chưa đo MultiAPI** (mục 8).
- Bản nén tiếp xuống 56M: [v9b_lite56_compression.md](v9b_lite56_compression.md).

## 1. Tóm tắt kết quả

| | Dec (v7) | v9b | **lite12** |
|---|---|---|---|
| bench34 All, error % (thấp hơn là tốt hơn) | 4.21 | 3.42 | **3.29** |
| Latency file 4 s, batch 1 | 2.02 ms | 4.57 ms | **2.24 ms** |
| Latency file 5.31 s, batch 1 | 2.70 ms | 6.31 ms | **3.01 ms** |
| Latency file 10 s, batch 1 | 3.87 ms | 10.66 ms | **4.38 ms** |
| Số tham số | – | 586M | **296M** |
| TensorRT engine (batch 1) | 621 MB, FP16 | 1298 MB, BF16 | **657 MB, BF16** |

- **Chất lượng:** ngưỡng cho phép là 3.59 (3.42 × 1.05); lite12 đạt 3.29.
- **Tốc độ:** nhanh hơn v9b 2.0–2.4 lần, chậm hơn Dec 11–13%.
- **Điểm yếu:** nhóm Partial spoof có error tăng 17% (4.29 → 5.03).

## 2. Vì sao chọn cách này

Các hướng đã thử trước khi train:

| Hướng | Kết quả | Kết luận |
|---|---|---|
| FP16 cho v9b | Điểm sai hẳn: tương quan với BF16 khoảng 0.08, 51/160 file đổi quyết định | Loại, chỉ dùng BF16 |
| Viết lại relative-position attention ("gather") | Không đổi output; ở batch 1 nhanh hơn 7–16% (v9b 24 block) | Giữ, nhưng một mình thì chưa đủ |
| Cắt ngắn audio còn 8 s | All 3.59, sát ngưỡng; chỉ 14% số file bị cắt | Lợi ích nhỏ |
| Cắt còn 6 / 5 / 4 s | All 4.01 / 4.39 / 4.93, mất chủ yếu ở Partial spoof | Loại |
| Giảm số block | Latency giảm gần tỉ lệ với số block | **Chọn**, kèm distillation |

Kết quả cắt audio đo trên mẫu 1/8 của subset (62,389 file), ở đó v9b đạt 3.43.

Latency của các độ sâu, dùng gather, đo trước khi train (batch 1, 4 / 5.31 / 10 s):

| | 4 s | 5.31 s | 10 s |
|---|---|---|---|
| Dec | 2.04 | 2.70 | 3.92 |
| 24 block | 4.30 | 6.30 | 9.64 |
| 12 block | 2.19 | 2.97 | 4.93 |
| 8 block | 1.52 | 2.04 | 2.99 |

Trong các mức đã đo, 12 block là mức sâu nhất có tốc độ xấp xỉ Dec, nên được thử trước. Paper arXiv 2607.28351 cho thấy chỉ cắt block mà không
distill thì pooled EER tăng từ 1.454 (24 block) lên 2.317 (12 block). Vì vậy cần distillation.

## 3. Kiến trúc

```
audio 16 kHz (tối đa 10 s)
  → KaldiFbank (80 mel, CMVN theo utterance, ghép 2 frame)       chạy FP32
  → w2v-BERT 2.0, 12 block đầu (v9b: 24)
  → layer-mix: layer_norm từng hidden state, cộng theo softmax(13 trọng số)   (v9b: 25)
  → MHASP: 4 head, mean + std có trọng số → 2048 chiều
  → MLP 2048 → 1536 → 1024 → 512 → 2 logit (cột 0 spoof, cột 1 bona fide)
```

Student được khởi tạo từ chính v9b, không từ checkpoint SSL (`student_state()`):

- 12 block đầu, phần feature projection, pooling và head: copy nguyên.
- Trọng số layer-mix: lấy 13 giá trị đầu; softmax tự chuẩn hoá lại.
- Block 13–24: bỏ.

## 4. Distillation

Teacher là v9b, đóng băng, ở eval mode. Mỗi batch chạy qua cả hai model với cùng audio đã augment:

```
loss = 0.5 · CE(student, nhãn)
     + 1.0 · T² · KL(teacher ‖ student)              T = 4
     + 1.0 · mean_frame(0.5 · MSE + 1 − cosine)      trên frame sau layer-mix
```

- **CE** giữ student bám nhãn thật.
- **KL trên logit** truyền mức độ tự tin của teacher.
- **Feature loss** so frame ngay trước pooling, bỏ qua frame padding. Student 12 block phải tái tạo biểu diễn mà teacher
  tổng hợp từ 24 block. Ý tưởng theo recipe stack-and-pool của `add-lite`.

Teacher nằm ngoài module tree: không được optimize, không bị DDP bọc và không nằm trong checkpoint.

## 5. Data

Cùng nguồn data và augmentation với v9b (index v9, 12 extra pool), nhưng giới hạn số clip để copy được sang aisrc8:

| | v9b | lite12 |
|---|---|---|
| Index train chính | 6,742,789 dòng | 835,601 dòng |
| Tổng số clip đóng gói (train + pool + dev) | – | 1,314,599 (129 GB) |

- Giới hạn: spoof tối đa 2,000 clip mỗi cặp (`model`, `unit`), bona fide tối đa 15,000 clip mỗi corpus, chia đều theo ngôn ngữ.
- Sampler lấy trọng số `n / max(n, 2000)` cho mỗi nhóm, nên giới hạn này **giữ nguyên xác suất lấy mẫu của từng nhóm**. Chỉ
  độ đa dạng clip giảm.
- Đã kiểm tra: 300 clip ngẫu nhiên trùng md5 với bản gốc.

## 6. Training

| Tham số | Giá trị |
|---|---|
| Steps | 20,000 |
| Batch | 240 giây audio × accumulate 2 |
| Optimizer | AdamW, weight decay 1e-4 |
| Learning rate | 1e-4 cho pooling và head, 2e-5 cho encoder |
| Schedule | cosine, warmup 500 steps |
| Validation | fast dev mỗi 2,000 steps, full dev mỗi 4,000 steps |
| Checkpoint cuối | trung bình trọng số của top 3 (steps 12k, 16k, 20k) |

`accumulate_grad_batches=2` và `val_check_interval=4000` ban đầu được truyền trên command line; nay đã nằm trong file YAML.

Diễn biến:

| Step | CE | KD | Feature | Full-dev macro EER % |
|---|---|---|---|---|
| 0–4k | 0.138 | 0.482 | 0.188 | 0.79 |
| 4–8k | 0.105 | 0.303 | 0.152 | 0.47 |
| 8–12k | 0.068 | 0.171 | 0.108 | 0.48 |
| 12–16k | 0.045 | 0.130 | 0.096 | 0.35 |
| 16–20k | 0.068 | 0.105 | 0.102 | 0.34 |
| Trung bình top 3 | | | | 0.37 |

Loss là trung bình trong khoảng step; EER đo ở step cuối khoảng.

## 7. Kết quả chi tiết

### 7.1 Cách đo

- **bench34:** trung bình không trọng số của error trên 34 set. Set có đủ hai lớp dùng EER. Set chỉ có spoof dùng tỉ lệ bỏ
  sót tại margin 0 (`logit bona − logit spoof > 0`).
- **Subset:** 500,751 file, khoảng 12% bộ đầy đủ. Ở lần kiểm định subset ngày 12-15, All lệch so với bộ đầy đủ với sd 0.03.
- lite12 được chấm bằng TensorRT BF16, tối đa 10 s mỗi file. Điểm của Dec và v9b lấy trên đúng các file đó.

### 7.2 Theo nhóm

| Nhóm | Dec | v9b | lite12 | So với v9b |
|---|---|---|---|---|
| **All (34 set)** | 4.21 | 3.42 | **3.29** | −3.9% |
| Bỏ 4 set ‡ | 4.76 | 3.87 | 3.69 | −4.5% |
| Speech-DF-Arena | 3.23 | 1.92 | 1.89 | −1.6% |
| SpoofRadar | 2.83 | 1.70 | 1.68 | −1.2% |
| Full-utterance | 3.98 | 2.68 | 2.47 | −7.8% |
| Channel và replay | 7.87 | 12.05 | 9.16 | −24.0% |
| **Partial spoof** | 5.79 | 4.29 | **5.03** | **+17.3%** |

‡ ElevenLabs v4, ADD23 T2 dev, HAD, PartialEdit.

Chênh lệch All so với v9b là −0.13 điểm, khoảng tin cậy 95% (bootstrap theo file) từ −0.21 đến −0.06.

### 7.3 Đọc con số All cho đúng

lite12 **không** tốt hơn v9b một cách đồng đều: 24 set kém hơn, 4 set bằng nhau, 6 set tốt hơn. All giảm nhờ ba set cải
thiện mạnh:

| Set | v9b | lite12 | Chênh |
|---|---|---|---|
| jspaw_pa (replay) | 25.45 | 17.12 | −8.33 |
| gottingen | 3.66 | 0.33 | −3.33 |
| sonar | 2.73 | 0.42 | −2.31 |

Các set kém đi nhiều nhất:

| Set | v9b | lite12 | Chênh |
|---|---|---|---|
| mladdc_halftruth | 26.25 | 29.92 | +3.67 |
| mladdc_deepfake | 8.25 | 9.35 | +1.10 |
| phonemefake | 3.87 | 4.93 | +1.06 |
| partialspoof | 1.59 | 2.22 | +0.63 |
| asvspoof_2021_la | 1.80 | 2.42 | +0.62 |
| add_2022_track_1 | 6.90 | 7.44 | +0.54 |
| elevenlabs_test | 0.09 | 0.59 | +0.50 |

Bỏ riêng jspaw_pa thì lite12 đạt 2.87 so với 2.75 của v9b (+4.2%): vẫn trong ngưỡng 5%, nhưng kém v9b.

### 7.4 Theo số step

| Checkpoint | Dữ liệu chấm | All | Bỏ jspaw_pa |
|---|---|---|---|
| Step 4,000 | mẫu 1/8 của subset | 4.10 | – |
| Step 8,000 | toàn subset | 3.46 | 3.04 |
| **Trung bình 12k/16k/20k** | toàn subset | **3.29** | **2.87** |

Step 8,000 cũng dưới ngưỡng 3.59, nhưng khi bỏ jspaw_pa thì kém v9b khoảng 10%. Nên dùng bản trung bình cuối.

### 7.5 Tốc độ

Bảng ở mục 1 là median của 200 lần chạy (sau 30 lần warm-up), batch 1, đo xen kẽ ba model trên cùng một GPU trống. Số này
chỉ tính engine, chưa gồm đọc và resample audio. Chưa đo batch 16 cho lite12 đã train.

## 8. Giới hạn và việc cần làm trước khi deploy

1. **Chấm MultiAPI.** RTCFake đã đo ngày 2026-12-25: Macro-F1 98.19 ở ngưỡng 0.5, v9b 98.11. v9b được train riêng cho hai miền này, còn bench34 không có chúng. Ngưỡng quyết định dùng
   cho v9b cũng có thể phải hiệu chỉnh lại.
2. **Chấm bench34 đầy đủ** để xác nhận kết quả của subset.
3. **Partial spoof** là nhóm duy nhất vượt 5% nếu tính ngưỡng theo từng nhóm. Nếu nhóm này quan trọng, tăng data partial
   trước khi train tiếp.
4. Bản 8 block có thể nhanh hơn Dec, nhưng chưa train nên chưa biết chất lượng.

## 9. Export TensorRT

Hai điều bắt buộc:

- **Chỉ dùng BF16.** FP16 cho điểm sai mà không báo lỗi.
- **Ghim toàn bộ fbank ở FP32.** `build_trt.py` ghim các layer có tên khớp `/fbank/` (39 layer). Khi fbank bị chạy ở BF16, tương quan
  giảm còn 0.99883 và 0.46% file đổi quyết định, không qua gate.

`export_onnx.py` thay relative-position attention bằng bản gather: tính `q @ Eᵀ` trên 73 embedding rồi lấy theo index. Sai
khác với bản gốc tối đa 3e-6 trên PyTorch.

Gate so engine với PyTorch FP32 trên khoảng 8,000 file, yêu cầu tương quan ≥ 0.999 và tỉ lệ đổi quyết định ≤ 0.3%:

```
BF16 vs FP32 n 7979 corr 0.99983 max 5.91 flips 0.16%
GATE PASS
```

Engine nhận input `[1, time]`, 0.1–10 s ở 16 kHz, và trả logit `[1, 2]`. File `.plan` gắn với loại GPU và phiên bản TensorRT đã
build; máy khác cần build lại từ `model.onnx`.

## 10. Chạy lại

Script nằm trong `scripts/v9b_lite/`; đường dẫn theo máy nằm trong `env.sh` (mặc định là aisrc8):

```bash
cd scripts/v9b_lite; source env.sh

# Train
TEACHER_CKPT=<v9b averaged_top3.ckpt> bash train.sh <run_name> v9b_lite12 0

# Export → build engine → gate → chấm bench34 subset
bash eval.sh $RUNS/<run_name>/checkpoints/averaged_top3.ckpt <thư mục kết quả> 0
```

Kiểm tra code, từ gốc repo:

```bash
pytest tests/test_w2vbert_mhasp_kd.py -v
```

Bốn test này kiểm tra: student copy đúng block và teacher không lọt vào checkpoint; student đủ 24 block thì loss distill bằng
0; training làm giảm loss mà teacher không đổi; padding không làm đổi loss.

Thứ tự data của WebDataset không tái lập được theo seed, nên chạy lại sẽ cho kết quả gần giống chứ không trùng khít.

## 11. File

**Repo** (branch `feat/dec2026-large-scale-training`):

| File | Vai trò |
|---|---|
| `src/models/w2vbert_mhasp_kd_module.py` | Khởi tạo student, teacher và distillation loss |
| `src/models/components/w2vbert_mhasp.py` | Thêm `num_layers` và tách `frames()` |
| `configs/experiment/dec2026/v9b_lite12.yaml` | Config của run |
| `scripts/v9b_lite/` | Script train, export và chấm |
| `tests/test_w2vbert_mhasp_kd.py` | Test |

**aisrc8**, trong `/home/hungdx/v9b_lite/`:

| File | Vai trò |
|---|---|
| `runs/lite12_20k_20261223/checkpoints/averaged_top3.ckpt` | **Checkpoint cuối** |
| `eval/lite12/lite12_bf16_b1.plan`, `model.onnx` | **Engine** và ONNX |
| `eval/lite12/scores.tsv` | Điểm trên subset |
| `ckpt/averaged_top3.ckpt` | Teacher (v9b) |

**Bản sao trên NAS:** `/NAS2_backup/hungdx/v9b_lite/` (checkpoint trong `lite12_20k_20261223/`, engine trong `engine_lite12/`).
