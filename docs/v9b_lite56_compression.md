# v9b-lite 56M: nén v9b từ 586M xuống 56M tham số

- Model: `lite56r_ft60k_20261224`, 55,99M tham số (v9b 586M, nhỏ hơn 90%).
- Ngày làm: 2026-12-24 và 25, trên aisrc8 (RTX PRO 6000 Max-Q, tối đa 3 GPU).
- Model trung gian `lite12` (296M): xem [v9b_lite12_distillation.md](v9b_lite12_distillation.md).

## 1. Kết quả

Error %, bench34 subset (500.751 clip, 34 set, trung bình không trọng số):

| | Dec (v7) | v9b | lite12 | 56M BF16 (GPU) | 56M INT8 (CPU) |
|---|---|---|---|---|---|
| **All** | 4.21 | 3.42 | 3.29 | **4.18** | **4.13** |
| Speech-DF-Arena | 3.23 | 1.92 | 1.89 | 2.63 | 2.59 |
| SpoofRadar | 2.83 | 1.70 | 1.68 | 2.35 | 2.31 |
| Full-utterance | 3.98 | 2.68 | 2.47 | 3.03 | 2.98 |
| Partial spoof | 5.79 | 4.29 | 5.03 | 5.91 | 5.88 |
| Channel/replay | 7.87 | 12.05 | 9.16 | 12.08 | 11.80 |
| RTCFake Macro-F1 @0.5 | 61.61 | 98.11 | 98.19 | 97.07 | 97.04 |

| | Dung lượng | 4 s | 10 s |
|---|---|---|---|
| Dec, TensorRT | | 2.02 ms | 3.87 ms |
| 56M BF16, TensorRT, RTX PRO 6000 | 143 MB | 1.65 ms | 2.73 ms |
| 56M INT8, ONNX Runtime, 1 luồng EPYC 9654 | 61.3 MB | 109 ms | 355 ms |

Đọc kết quả:

- **Ngang Dec, không phải tốt hơn.** Khoảng tin cậy 95% của (56M − Dec) trên All: BF16 −0.15 đến +0.07, INT8 −0.18 đến +0.03.
- **Ngang về trung bình, không phải từng set.** 14 set kém Dec có ý nghĩa, 11 set tốt hơn. Kém nhiều nhất: `jspaw_pa` 24.3 (Dec 15.2),
  `asvspoof_2024` 10.6 (6.7), `realcomm` 11.5 (8.1), `asvspoof_2021_la` 4.4 (1.7).
- **Số bench34 hơi lạc quan.** Pool partial và replay được thêm vì bench34 cho thấy hai nhóm này yếu. Chúng chỉ gồm clip train, không
  có audio bench34.
- **RTCFake không phải bài kiểm tra độc lập.** v9b và các bản nén đã train trên RTCFake train; Dec thì chưa.
- Chưa đo trên điện thoại.

## 2. Các bước

| Bước | Tham số | All | Config / script |
|---|---|---|---|
| Giữ 12 block đầu của v9b, distill | 296M | 3.29 | `v9b_lite12.yaml` |
| OBS cắt lần 1, train 4k step | 100M | | `prune_chain.sh` |
| OBS cắt lần 2, train 4k step | 75M | | `prune_chain.sh` |
| Cắt đầu MLP (1536-1024-512 → 256-128-64), OBS cắt lần 3 | 55.99M | | `prune_chain.sh` |
| `lite56p`: 40k step, 2 GPU, thêm partial spoof | 55.99M | 4.76 | `v9b_lite56_partial.yaml` |
| `lite56r`: 60k step, 3 GPU, thêm toàn bộ partial và replay | 55.99M | **4.18** | `v9b_lite56_replay.yaml` |

Teacher của mọi bước sau `lite12` là chính `lite12`: cùng độ sâu nên so được đặc trưng từng block.

### Cắt (`obs_prune.py`)

Đơn vị cắt: neuron FFN, attention head, kênh conv. Hidden size giữ 1024.

1. Tính covariance đầu vào của từng output projection trên 110 batch train (130 batch = 8,2 giờ audio, 20 batch để kiểm tra).
2. Đo độ nhạy của margin bona−spoof theo đầu ra từng nhánh. Metric cắt = độ nhạy này + phương sai đặc trưng, trọng số bằng nhau.
3. Bỏ từng đơn vị theo mức tăng lỗi nhỏ nhất (OBS), rồi phân bổ toàn cục theo lỗi trên mỗi tham số.
4. Đi lần lượt từng block, giải least squares lại output projection để khớp luồng đặc trưng của `lite12`.

Phần còn lại sau khi cắt: FFN 17%, attention 28%, conv 19%. Các block cuối gần như rỗng (FFN1 của block 12 còn 51/4096 neuron).

### Train lại

Loss: CE 0.5 + KD logit (T=4) 1.0 + đặc trưng trộn 1.0 + đặc trưng từng block. LR `lite56p` và `lite56r`: 3.5e-5, `layer_weight` 0.5.

- LR cao làm hỏng model vừa cắt: 1e-4 và 3e-4 đều xấu đi. 2.5e-5 tốt nhất với 1 GPU.
- Phần lớn cải thiện đến lúc LR giảm về cuối chu kỳ. Dev EER giữa chu kỳ không dự báo được kết quả cuối.
- **Dev EER không đủ để đoán bench34:** một bản có dev EER 0.65% vẫn cho All 5.28, vì dev ít replay và partial spoof.

## 3. INT8 (`quant_int8.py`)

Dynamic INT8 của ONNX Runtime, per-channel. Conv 1×1 được viết lại thành MatMul để cũng được nén. Giữ FP32: fbank, depthwise conv, norm và
`feature_projection`. Riêng lớp cuối này chỉ 0,16M tham số nhưng gây khoảng 65% sai lệch của INT8.

**Mốc so sánh parity dùng fbank FP64.** Fbank FP32 trên GPU mất chính xác ở dải tần gần như im lặng của clip bị giới hạn băng tần
(MP3, điện thoại), nên lệch theo phần cứng. Trên 7.979 clip, so với fbank FP64:

| | Đổi quyết định | Tương quan |
|---|---|---|
| ONNX FP32, CPU | 0.00% | 1.00000 |
| INT8, CPU | 0.28% | 0.99983 |
| PyTorch FP32, GPU | 0.31% | 0.99943 |
| TensorRT BF16 | 0.43% | 0.99931 |

Ngưỡng gate giữ nguyên: tương quan ≥ 0.999, đổi quyết định ≤ 0.3%. BF16 được so với PyTorch FP32 (0.21%), INT8 so với bản FP64.

## 4. Đã thử và bỏ

| Cách | Kết quả (All trên mẫu 1/8, Dec 4.11) |
|---|---|
| Hard-concrete gates (`v9b_lite56_prune.yaml`, `shrink_w2vbert.py`) | 10.95, làm rỗng block 5–11 |
| Cắt theo điểm importance bậc nhất, giảm dần khi train | 8.96 và 11.47 |
| OBS một lần, chỉ theo phương sai đặc trưng | 7.38 sau 4k step |
| OBS một lần xuống 56M thay vì ba lần | KD 1.71 so với 0.62 của bản ba lần, trước khi train |
| Trung bình trọng số hai run 56M | 4.68, kém run tốt hơn (4.49) |
| INT8 cả `feature_projection` | Gate không đạt (0.36%) |

## 5. Chạy lại

Đường dẫn theo máy nằm trong `scripts/v9b_lite/env.sh` (mặc định là aisrc8), đổi bằng biến môi trường.

```bash
cd scripts/v9b_lite; source env.sh

# 0. pool dữ liệu (partial_pool.tsv: dòng có sẵn trên máy train; hai pool đầy đủ: gửi từ máy có index_v9)
bash make_partial_pool.sh $V8_INDEX_DIR/v8_train.tsv $V8_INDEX_DIR/partial_pool.tsv
python pack_pools.py <index_v9/v8_train.tsv> <host> $RUNS/data $V8_INDEX_DIR

# 1. lite12
TEACHER_CKPT=<v9b averaged_top3.ckpt> bash train.sh lite12 v9b_lite12 0

# 2. cắt 296M -> 55.99M
bash prune_chain.sh $RUNS/lite12/checkpoints/averaged_top3.ckpt 0 $RUNS/obs

# 3. hai chu kỳ train
export TEACHER_CKPT=$RUNS/lite12/checkpoints/averaged_top3.ckpt
STUDENT_CKPT=$RUNS/obs/h56.ckpt bash train.sh lite56p v9b_lite56_partial 0,2 \
  data.num_workers=8 trainer.max_steps=40000 model.optimizer.lr=3.5e-5 model.layer_weight=0.5
STUDENT_CKPT=$RUNS/lite56p/checkpoints/averaged_top3.ckpt bash train.sh lite56r v9b_lite56_replay 0,2,3 \
  data.num_workers=6 trainer.max_steps=60000 model.optimizer.lr=3.5e-5 model.layer_weight=0.5

# 4. export, BF16, INT8, gate, chấm bench34 subset
bash eval.sh $RUNS/lite56r/checkpoints/averaged_top3.ckpt $RUNS/eval_lite56r 2 64
```

- **Chạy tách phiên** bằng `setsid nohup`. `train.sh` tự copy checkpoint sang NAS mỗi 30 phút.
- **RAM:** một rank với 12 worker dùng khoảng 32 GB (ba loader). aisrc8 không có swap, nên kiểm tra RAM trống trước khi chạy nhiều GPU.
- **Phụ thuộc:** các config này kế thừa `v9_w2vbert_realaug.yaml` và augmentation v9 trong `src/data/v8_augment.py`.

## 6. File

| Ở đâu | Gì |
|---|---|
| `src/models/w2vbert_mhasp_kd_module.py` | Module distill |
| `src/models/components/w2vbert_prune.py` | `fit_shapes`, `PrunedLayerNorm` (nạp model đã cắt), gates |
| `scripts/v9b_lite/` | Cắt, train, export, INT8, chấm điểm, gate |
| `/NAS2_backup/hungdx/v9b_lite/release_56M/` | Checkpoint, engine BF16, điểm số; `int8/` chứa model INT8 |
