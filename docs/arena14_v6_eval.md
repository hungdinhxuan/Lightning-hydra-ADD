# v6 trên đủ 14 tập Speech-DF-Arena, so với VeriSpoof (2026-12-05)

Checkpoint:

- **v6 gốc**: `logs/train/runs/2026-12-03_11-25-09/checkpoints/averaged_top5.ckpt` (trung bình 80k–140k).
- **pilot full**: `/data/hungdx/v6-replay-pilot-full-1500/repair/checkpoints/best_step_001500.ckpt`.

Protocol: 14 file của Speech-DF-Arena, commit `97a4445`, tổng 2.341.286 trial. Inference bằng `scripts/dec2026/score_list.py`: audio native dài tối đa 199 giây, resample soxr về 16 kHz, bf16, batch có padding mask. Score là `bona_logit − spoof_logit`. Accuracy dùng ngưỡng 0,5 (argmax). EER tính trên score từng trial, mỗi giá trị bằng nhau xử lý như một bước ngưỡng. Số VeriSpoof lấy từ Bảng 1 của [arXiv 2611.04634v1](https://arxiv.org/pdf/2611.04634v1#page=10). VeriSpoof chỉ công bố EER theo tập, không có score từng trial, nên **pooled EER trên tập con chỉ tính được cho v6**. Với VeriSpoof, chỉ so được mean EER.

Workspace aisrc7: `/data/hungdx/arena14/`.

- `protocols/`, `lists/`: list `key → path`.
- `scores/<tag>.<set>.tsv`.
- `audit/<set>.flags.tsv`, `audit/summary.tsv`.
- `metrics.py`, `metrics.tsv`, `verispoof_table1.tsv`.

## Kết quả chính

| EER (%) | v6 gốc | pilot full | VeriSpoof Base | VeriSpoof Plus |
| --- | ---: | ---: | ---: | ---: |
| **Full 14 tập · pooled** | 4,42 | 4,42 | 4,43 | 2,14 |
| Full 14 tập · mean | 3,75 | **2,99** | 4,28 | 1,79 |
| Clean 10 tập · pooled | 5,43 | 5,40 | — | — |
| Clean 10 tập · mean | 4,87 | **3,86** | 5,38 | 2,14 |
| **Strict 8 tập · pooled** | 4,75 | 4,64 | — | — |
| **Strict 8 tập · mean** | 5,45 | **4,33** | 5,99 | 2,51 |

- **Full:** cả 14 tập, so trực tiếp được với Bảng 1. Riêng v6 có lợi thế ở các tập bị lẫn dữ liệu (xem audit bên dưới).
- **Clean:** bỏ ASVspoof2019, 2021 LA, LibriSeVoc và DFADD (sau khi lọc chỉ còn 5 bona). Bỏ 81.795 trial DF21 có nguồn ASVspoof và 73.486 trial bona Codecfake có câu đã nằm trong v6. Số VeriSpoof trong dòng này vẫn là số trên toàn tập.
- **Strict:** chỉ giữ các tập không có trial nào bị đánh dấu: ADD22 T1/T3, ADD23 R1/R2, ASV5, FoR, ITW, SONAR. Đây là phép so công bằng nhất.

Kết luận:

- Pooled EER của v6 trên Arena **ngang VeriSpoof Base** (4,42 so với 4,43).
- Trên strict 8 tập, pilot có mean EER **4,33%**, tốt hơn Base (5,99%) nhưng còn kém Plus (2,51%).
- Pooled EER cao hơn mean EER khá nhiều (pilot 4,42 so với 2,99). Nghĩa là một ngưỡng chung chưa khớp mọi tập, tức có vấn đề calibration, giống nhận xét của paper về Plus.

## Theo tập

| Tập · EER (%) | Trial | Lẫn với train v6 | v6 gốc | pilot | Base | Plus |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| ITW | 31.779 | 0 | 1,37 | 1,16 | 1,20 | 1,90 |
| LA19 | 71.237 | nguồn (100%) | 0,19 | 0,27 | 0,49 | 0,22 |
| LA21 | 148.176 | 52.419 file | 0,77 | 1,24 | 5,48 | 3,44 |
| DF21 | 533.928 | nguồn 15,3% | 1,94 | 1,48 | 0,97 | 1,24 |
| DF21 bản clean | 452.133 | 0 | 2,44 | 1,71 | — | — |
| ASV5 | 680.774 | 0 | 7,34 | 7,12 | 2,59 | 3,40 |
| FoR | 4.528 | 0 | 2,83 | 1,63 | 5,39 | 0,09 |
| Codecfake | 304.241 | bona 73.486/92.596 (79%) | 5,54 | 3,93 | 4,97 | 0,12 |
| ADD22 T1 | 109.199 | 0 | 18,78 | 13,67 | 14,05 | 8,65 |
| ADD22 T3 | 126.861 | 0 | 2,22 | 1,31 | 3,87 | 1,18 |
| ADD23 R1 | 111.976 | 0 | 3,87 | 3,95 | 5,01 | 0,50 |
| ADD23 R2 | 118.477 | 0 | 5,97 | 5,16 | 10,61 | 2,41 |
| DFADD | 3.755 | bona 750/755 | 0,53 | 0,23 | 0,00 | 0,00 |
| LibriSeVoc | 92.407 | 92.288 file | 0,00 | 0,00 | 0,02 | 0,02 |
| SONAR | 3.948 | 0 | 1,19 | 0,66 | 5,19 | 1,92 |

Bona recall / spoof recall @0,5 của pilot (%):

- ASV5: 90,3 / 99,7.
- ADD22 T1: 97,2 / 71,4.
- ITW: 94,8 / 99,3. V6 gốc đạt 99,0 / 98,4.
- ADD23 R1: 93,1 / 96,6. V6 gốc đạt 98,1 / 95,3.
- DF21: 90,2 / 99,6.

Pilot đổi được EER thấp hơn nhưng bona recall giảm ở ITW và ADD23 R1.

Codecfake theo điều kiện:

- C1–C6 (codec đã có trong train qua F01–F06): EER ≤0,08%.
- **C7 (codec chưa gặp, 132.277 spoof):** EER 7,39% với v6 và 5,42% với pilot, spoof recall chỉ ~67–68%.

Toàn bộ gap Codecfake so với Plus nằm ở C7.

## May2026 và Nov2026 trên các tập strict

Cách chấm:

- `/NAS1_pretrained_lab/May_21_2026_TCM_MDT.pt` và `Nov_2026_TCM_MDT.pt`, chạy `score_list.py --arch tcm_mdt` (PyTorch, batch 1, audio native).
- ASV5 dùng score TensorRT FP16 lưu trữ, khớp ID đủ 680.774 trial. Trước đây đã kiểm Nov qua TRT và qua scorer này cho cùng EER.
- Kết quả: `/data/hungdx/arena14/strict_compare.txt`.

| EER (%) | May | Nov | v6 gốc | pilot | Base | Plus |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ITW ⚠ | 0,52 | 0,46 | 1,37 | 1,16 | 1,20 | 1,90 |
| ASV5 | 19,13 | 8,55 | 7,34 | 7,12 | 2,59 | 3,40 |
| FoR | 0,66 | 0,57 | 2,83 | 1,63 | 5,39 | 0,09 |
| ADD22 T1 | 20,99 | 20,15 | 18,78 | 13,67 | 14,05 | 8,65 |
| ADD22 T3 | 2,52 | 2,97 | 2,22 | 1,31 | 3,87 | 1,18 |
| ADD23 R1 | 7,45 | 9,99 | 3,87 | 3,95 | 5,01 | 0,50 |
| ADD23 R2 | 12,06 | 12,46 | 5,97 | 5,16 | 10,61 | 2,41 |
| SONAR | 1,43 | 0,48 | 1,19 | 0,66 | 5,19 | 1,92 |
| **Mean 8 tập** | 8,10 | 6,95 | 5,45 | **4,33** | 5,99 | 2,51 |
| Pooled 8 tập | 11,64 | 7,77 | 4,75 | **4,64** | — | — |
| Pooled Acc@0,5 | 86,88 | 92,70 | 95,30 | **95,61** | — | — |
| **Mean 7 tập (bỏ ITW)** | 9,18 | 7,88 | 6,03 | **4,79** | 6,67 | 2,59 |
| Pooled 7 tập (bỏ ITW) | 12,03 | 8,02 | 4,87 | **4,74** | — | — |

⚠ **In-the-Wild bị lẫn với May/Nov.**

- Protocol `15_May_full.txt` có 2.241 clip ITW trong split `train` (cộng bản trim) và 2.219 clip trong split `dev`. Recipe May và replay của Nov chỉ lấy split `train`.
- Bỏ 4.460 trial trùng ID thì EER ITW của May/Nov chỉ tăng nhẹ: 0,52 → 0,60 và 0,46 → 0,53.
- Tuy vậy ITW chỉ có 58 người nói, nên May/Nov vẫn lẫn ở mức người nói/miền.
- V6 đã loại các file này khỏi train, audit cho 0 trùng.
- Vì vậy, khi so với May/Nov, nên dùng bản **7 tập bỏ ITW**.

Nhận xét:

- Pilot tốt hơn Nov ở 6/7 tập không lẫn. Riêng FoR thì Nov tốt hơn (0,57 so với 1,63).
- So với Nov: pooled EER trên 7 tập giảm từ 8,02 xuống 4,74, mean từ 7,88 xuống 4,79.
- May/Nov vẫn rất mạnh trên FoR và SONAR, nhưng yếu rõ trên ASV5, ADD22 T1 và ADD23.
- ADD23 R1 của Nov chỉ đạt bona recall 80,0%.

## Audit lẫn dữ liệu (v6.0.0 train + dev, 3.761.465 hàng)

Khớp theo ID utterance đã chuẩn hóa: bỏ hậu tố trim `_r*_s*_t*-*_len*`, `_mic1/2`, `_16k` và đuôi file. Việc khớp giới hạn trong cùng họ corpus với các tập có tên file dạng số (ITW, SONAR, FoR, DFADD, LibriSeVoc, Codecfake). Ngoài ra, ánh xạ nguồn dựa trên metadata CM của ASVspoof2021.

- **ASVspoof2021 LA:** dsd pool `FEB_dataset/asvspoof2021_la_eval` chứa 52.419 file eval, gồm 5.467 bona và 47.040 spoof, đã trim. Các trial còn lại dùng cùng câu nguồn 2019 LA eval qua kênh khác.
- **ASVspoof2019 LA:** chính là câu nguồn của 2021 LA eval. Các ID trùng `LA_E_` (1.521) là va chạm namespace giữa 2019 và 2021, không phải cùng file: kiểm 0/40 file tồn tại trong 2019 eval.
- **DF21:** 81.795 trial có `source=asvspoof` trong metadata thuộc cùng nguồn LA eval. Phần VCC2018/VCC2020 sạch.
- **LibriSeVoc:** toàn bộ corpus đã nạp vào v6. Arena dùng cả tập, nên VeriSpoof cũng lẫn phần split train.
- **Codecfake / DFADD:** bona là câu VCTK/AISHELL-3, đã có trong v6 qua AISHELL-3, CoRS và bona CodecFake-Xie. Spoof C1–C6 resynthesize từ câu nguồn mà v6 đã thấy ở dạng bona. Bản clean vẫn giữ các spoof này, vì đây là liên kết yếu: model chỉ thấy bản bona.
- **In-the-Wild:** 0 trùng. `ITW_Spoof_Dec25_toys` là spoof Sora/Veo3 nội bộ, chỉ trùng tên số với In-the-Wild, nên ban đầu bị báo nhầm và đã loại.

## Sự cố dữ liệu đã xử lý

- **Bản ASVspoof2021 LA eval trên `/AISRC6_nvme3/ASVspoof2021_LA_eval`:** 65.530/148.176 file không decode được. `flac -t` báo `FLAC__STREAM_DECODER_ABORTED`.
- **Bản DF21 eval trên aisrc8 `/data/hungdx/mdt_paper/ASVspoof2021_DF_eval`:** 228.403/533.928 file hỏng, cùng kiểu lỗi.
- **Cách xử lý:** thay cả hai bằng bản Arena trên HF (`SpeechAntiSpoofingBenchmarks/ASVspoof2021_{LA,DF}`). Bản HF trùng PCM với 100% các file NAS còn đọc được: 178/178 với LA, 165/165 với DF.
- **Cảnh báo:** các benchmark cũ từng dùng hai thư mục NAS này có thể đã âm thầm bỏ ~44% trial.
- **Codecfake C1/C2/C5/C6 và C7 z03/z04:** tải từ Zenodo (records 11169781 và 11125029), đều khớp md5. DFADD và SONAR lấy từ HF của Arena.

## Hệ quả cho bước tiếp

1. **ASV5 là gap lớn nhất về khối lượng:** 7,12% so với 2,59%, chiếm 29% số trial pooled. Gap tập trung ở neural codec C04/C07, như các phân tích trước.
2. **ADD22 T1 (13,67% so với 8,65% của Plus):** Plus có ADD2022 dev, còn v6 chưa có.
3. **Codecfake C7:** cần codec mới hoặc codec-based TTS ngoài F01–F06.
4. **Calibration:** khoảng cách pooled–mean ~1,4 điểm. Nên chọn ngưỡng trên dev đa miền, hoặc thêm temperature/bias theo dev.
5. Muốn báo cáo công khai với Arena, nên dùng **strict 8 tập** làm số chính, kèm full 14 tập có chú thích lẫn dữ liệu.

## Lượt A (2026-12-05): thêm split train còn thiếu + codec trên cả hai nhãn

### Kiểm tra trước khi train

- **Probe:** 800 bona + 800 spoof ASV5 eval không qua codec, cho đi qua EnCodec, DAC và Mimi.
- **v6/pilot:** gọi gần như mọi audio đã qua neural codec là spoof.
  - EnCodec ≤6 kbps: bona recall 0–3%.
  - Mimi: 0%.
  - EER 23–55%.
- **Theo điều kiện codec của ASV5:** EER ≤1,5% ở 9/11 điều kiện. Toàn bộ gap nằm ở C04/C07 (EnCodec), EER 26–38%.
- **Nguyên nhân:** v6 học quy tắc "dấu vết codec = spoof" từ CoRS và CodecFake-Xie, tổng ~452k file giọng thật encode/decode lại nhưng gán nhãn spoof.

### Recipe

- **Khởi đầu:** pilot full-1500, 20k bước, lr 5e-6.
- **Quota:** legacy 30, new 25, short 10, partial 10, gap 12, codec 13.
- **`gap`:** FoR-norm train+val (64.664 file) và ADD2022 dev (28.324 file). SHA trùng 0/471.041 với các tập test.
- **`codec`:** 40k clip, nửa bona (16 corpus) nửa spoof (97 generator), qua EnCodec 1,5–24 kbps hoặc DAC (đủ / 4 codebook). Mimi được giữ riêng.
- **Checkpoint báo cáo:** chốt trước là bước 20.000.
- Config: `configs/experiment/dec2026/v6_runA_gap_codec.yaml`. Thư mục chạy: `/data/hungdx/v6-runA/`.

### Kết quả, pilot → lượt A (EER %)

| Tập | pilot | lượt A | Plus |
| --- | ---: | ---: | ---: |
| ASV5 | 7,12 | **0,86** | 3,40 |
| ASV5 C04 / C07 | 26,3 / 27,5 | **2,5 / 3,1** | — |
| FoR | 1,63 | **0,00** | 0,09 |
| SONAR | 0,66 | 0,46 | 1,92 |
| ITW | 1,16 | 3,96 | 1,90 |
| ADD22 T1 | 13,67 | 15,87 | 8,65 |
| ADD22 T3 | 1,31 | 1,58 | 1,18 |
| ADD23 R1 | 3,95 | 6,89 | 0,50 |
| ADD23 R2 | 5,16 | 8,56 | 2,41 |
| Mean strict-8 | **4,33** | 4,77 | 2,51 |
| Pooled strict-8 | 4,64 | **4,01** | — |
| DF21 (full) | 1,48 | 6,19 | 1,24 |
| Codecfake C7 | 5,42 | 12,98 | — |
| Tiếng Trung 16 kHz / 8 kHz | 1,76 / 3,02 | 4,66 / 7,58 | — |

Spoof recall:

- ElevenLabs Dec2026: 87,5 → 77,3%.
- MLAAD v10: 96,0 → 84,6%.
- MLAAD v9: 99,5 → 89,2%.

Probe bona recall:

- EnCodec 1,5 kbps: 0 → 87,6%.
- DAC: 26 → 83%.
- **Mimi (giữ riêng): 0 → 0%.**

### Kết luận

- **Không dùng lượt A.**
- Model học thuộc từng codec cụ thể, không tổng quát sang codec mới.
- Model giảm độ nhạy với dấu vết vocoder/codec nói chung, nên spoof recall tụt ở ADD, ITW, DF21 và TTS mới.
- Gap ở ADD22/ADD23 tăng dù đã thêm ADD2022 dev. Điều này cho thấy nguyên nhân chính là pool codec, chưa phải pool `gap`. Cần một lượt đối chứng không có pool codec để xác nhận.

## Lượt A0 (đối chứng): chỉ pool `gap`, không pool codec

Giống hệt lượt A, nhưng bỏ pool codec và chia lại 13% của nó cho legacy/new. Config: `configs/experiment/dec2026/v6_runA0_gap_only.yaml`. Thư mục chạy: `/data/hungdx/v6-runA0/`.

| EER (%) | pilot | A0 (gap) | A (gap + codec) | Plus |
| --- | ---: | ---: | ---: | ---: |
| ITW | 1,16 | 1,35 | 3,96 | 1,90 |
| ASV5 | 7,12 | 7,12 | **0,86** | 3,40 |
| FoR | 1,63 | **0,00** | **0,00** | 0,09 |
| ADD22 T1 | **13,67** | 14,73 | 15,87 | 8,65 |
| ADD22 T3 | **1,31** | 1,32 | 1,58 | 1,18 |
| ADD23 R1 | **3,95** | 5,05 | 6,89 | 0,50 |
| ADD23 R2 | **5,16** | 6,78 | 8,56 | 2,41 |
| SONAR | 0,66 | **0,31** | 0,46 | 1,92 |
| Mean strict-8 | **4,33** | 4,58 | 4,77 | 2,51 |
| Pooled strict-8 | 4,64 | 4,64 | **4,01** | — |
| DF21 | **1,48** | 2,03 | 6,19 | 1,24 |
| Codecfake C7 | **5,42** | 6,02 | 12,98 | — |
| Tiếng Trung 16 / 8 kHz | **1,76 / 3,02** | 3,14 / 5,48 | 4,66 / 7,58 | — |
| Spoof recall MLAAD v10 | **96,0** | 90,8 | 84,6 | — |
| Spoof recall ElevenLabs Dec2026 | **87,5** | 84,5 | 77,3 | — |

Chẩn đoán trên checkpoint trung gian của A0 (tập con 20k trial, không dùng để chọn checkpoint):

- ADD23 R1: 4,02 (pilot) → 4,13 (2k) → 4,30 (6k) → 4,92 (10k) → 5,06 (20k).
- Tiếng Trung 16 kHz: 1,76 → 2,20 → 2,18 → 3,02 → 3,14.

Kết luận:

- **Pool `gap`** đưa FoR về 0, gần như không ảnh hưởng ITW và ASV5.
- **Pool codec** sửa ASV5 C04/C07, nhưng gây phần lớn regression ở ITW, DF21, Codecfake C7 và TTS mới.
- **Phần regression còn lại tăng dần theo số bước.** Đây là drift/quên khi fine-tune dài (20k bước, lr 5e-6) trên mix replay, không phải do dữ liệu mới.
- Chồng nhiều lượt fine-tune dài lên pilot không phải hướng tốt.

## Lượt B1 (2026-12-06): thử codec ngắn, tỷ lệ 4%

Công thức A0 (pool `gap`) cộng pool codec của lượt A ở tỷ lệ 4%, dừng ở 4k bước. Lịch learning rate giống A0 (tính theo 20k bước), nên so trực tiếp được với checkpoint bước 4k của A0. Đánh giá trên tập con stratified. Config: `configs/experiment/dec2026/v6_runB1_codec4.yaml`. Thư mục chạy: `/data/hungdx/v6-runB1/`.

| | pilot | A0 @4k | B1 @4k (codec 4%) |
| --- | ---: | ---: | ---: |
| ASV5 C04/C07 EER | 27,10 | 27,28 | **8,35** |
| ASV5 C04/C07 bona recall | 32,8 | 29,8 | **67,5** |
| ASV5 các codec khác, EER | 0,37 | 0,41 | 0,42 |
| DF21 EER (20k) | **1,34** | 1,58 | 5,43 |
| Codecfake C7 EER (20k) | **5,43** | 6,15 | 8,50 |
| ADD23 R1 EER (20k) | **4,02** | 4,17 | 5,11 |
| ADD22 T1 EER (20k) | **13,37** | 13,59 | 14,71 |
| ITW EER | **1,16** | 1,35 | 3,78 |
| FoR EER | 1,63 | **0,04** | **0,04** |
| Probe bona recall EnCodec 3k / DAC / **Mimi** | 0 / 26 / **0** | 0 / 25 / **0** | 31 / 49 / **0** |
| Tiếng Trung 16 kHz EER | **1,76** | 2,16 | 2,72 |
| Spoof recall MLAAD v10 / ElevenLabs Dec2026 | **96,0** / 87,5 | 94,5 / **88,3** | 92,8 / 82,2 |

Kết luận:

- Chỉ 4% bona qua codec trong 4k bước đã đủ làm DF21 (×3,4), ITW (×2,8) và ElevenLabs tụt.
- Vấn đề nằm ở bản chất của việc dạy model rằng "dấu vết neural codec có thể là bona". Model tách các dấu vết vocoder/codec dùng chung khỏi quyết định spoof, nên bắt TTS kém đi.
- Mimi vẫn 0% bona recall, nên không có tổng quát sang codec chưa gặp.
- **Không đưa pool codec kiểu này vào v7.**

## Lượt B2 (2026-12-06): bỏ CoRS và CodecFake-Xie khỏi lấy mẫu

Công thức A0 nhưng index replay bỏ 451.683 dòng CoRS/CodecFake-Xie (giọng thật qua codec, gán nhãn spoof). Dừng ở 4k bước, lịch learning rate như A0. Config: `configs/experiment/dec2026/v6_runB2_no_resynth.yaml`. Thư mục chạy: `/data/hungdx/v6-runB2/`.

| | pilot | A0 @4k | B1 @4k (codec 4%) | B2 @4k (bỏ resynth) |
| --- | ---: | ---: | ---: | ---: |
| ASV5 C04/C07 EER | 27,10 | 27,28 | **8,35** | 28,60 |
| ASV5 C04/C07 bona recall | 32,8 | 29,8 | **67,5** | 29,3 |
| DF21 EER (20k) | **1,34** | 1,58 | 5,43 | 1,75 |
| Codecfake C7 / C1–C6 | **5,43** / 0,01 | 6,15 / 0,02 | 8,50 / 0,08 | 8,24 / 0,05 |
| ADD23 R1 / ADD22 T1 (20k) | **4,02** / 13,37 | 4,17 / 13,59 | 5,11 / 14,71 | 4,84 / **13,12** |
| ITW | **1,16** | 1,35 | 3,78 | 1,23 |
| Tiếng Trung 16 kHz | **1,76** | 2,16 | 2,72 | 2,88 |
| Spoof recall MLAAD v10 / ElevenLabs Dec2026 | **96,0** / 87,5 | 94,5 / **88,3** | 92,8 / 82,2 | 91,8 / 86,7 |
| CoSG EER (1.797, spoof recall 100% ở cả bốn) | 4,04 | 3,35 | **2,54** | 4,18 |

Kết luận:

- Bỏ dữ liệu resynthesis không cải thiện C04/C07, lại làm C7, tiếng Trung và MLAAD v10 kém hơn A0 một chút.
- Cùng với số liệu May/Nov (không train CodecFake/CoRS nhưng C04 bona recall cũng chỉ 20–32%), lỗi C04/C07 nhiều khả năng là bản chất: bộ giải mã EnCodec chính là một neural vocoder. Fine-tune ngắn không loại bỏ được hành vi này.
- Tuy vậy, B2 là fine-tune 4k bước từ pilot, vốn đã học sẵn quy tắc "codec = spoof". Một model train từ đầu không có dữ liệu resynthesis có thể cho kết quả khác; điều này chưa được kiểm chứng.
- **Đề xuất cho v7:** giữ CoRS/CodecFake-Xie, không dùng pool codec cho bona, chấp nhận gap ASV5 C04/C07 ở vòng này.

## v7 (2026-12-07): train lại từ đầu, lấy mẫu theo generator, trộn lớp XLS-R

- **Thông tin chạy:** config `configs/experiment/dec2026/v7_hf_xlsr_tcm_balanced.yaml`, thư mục `/data/hungdx/v7/`. 140k bước; checkpoint báo cáo chốt trước là `averaged_top5.ckpt`.
- **Dữ liệu:** 3,56 triệu utterance. Gồm v6 bỏ `asvspoof2021_la_eval` và LibriSeVoc, thêm FoR, ADD2022 dev và ElevenLabs v4 (96 giọng train).
- **Dev, macro EER cân bằng ở bước 140k:** 0,21% (v6: 0,35%).

### Arena

| EER (%) | Nov | pilot | v7 | Base | Plus | Whispeak V2 (top-1) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ITW | 0,46* | 1,16 | 1,01 | 1,20 | 1,90 | 0,56 |
| ASV5 | 8,55 | 7,12 | 6,78 | 2,59 | 3,40 | 0,71 |
| FoR | 0,57 | 1,63 | 0,04 | 5,39 | 0,09 | 0,09 |
| ADD22 T1 | 20,15 | **13,67** | 15,87 | 14,05 | 8,65 | 4,10 |
| ADD22 T3 | 2,97 | 1,31 | 0,84 | 3,87 | 1,18 | 0,42 |
| ADD23 R1 | 9,99 | 3,95 | 3,74 | 5,01 | 0,50 | 0,68 |
| ADD23 R2 | 12,46 | **5,16** | 5,64 | 10,61 | 2,41 | 1,55 |
| SONAR | 0,48 | 0,66 | 0,30 | 5,19 | 1,92 | 0,05 |
| **Mean strict-8** | 6,95 | 4,33 | **4,28** | 5,99 | 2,51 | — |
| **Pooled strict-8** | 7,77 | 4,64 | **4,39** | — | — | — |
| Pooled / mean full-14 | — | 4,42 / **2,99** | **4,27** / 3,25 | 4,43 / 4,28 | 2,14 / 1,79 | 0,91 / 0,67 |
| Codecfake (C7) | — | **3,93 (5,42)** | 6,24 (8,85) | 4,97 | 0,12 | 0,02 |
| DF21 | — | **1,48** | 2,33 | 0,97 | 1,24 | 0,20 |
| LA21 (v7 không còn train trên eval) | — | 1,24 | 1,63 | 5,48 | 3,44 | 0,98 |
| DFADD | — | **0,23** | 0,57 | 0,00 | 0,00 | 0,00 |

\* ITW đã lẫn vào train của Nov.

### TTS mới và các bộ khác (pilot → v7)

- Tiếng Trung 16 kHz / 8 kHz EER: 1,76 / 3,02 → **1,02 / 1,66**.
- Spoof recall MLAAD v10: 96,0 → 97,5%. MLAAD v7–v9: ≥99,2%.
- ElevenLabs v4, 64 giọng chưa gặp: spoof recall 86,8 → **100%**. Riêng tiếng Trung 59,1 → 100%. Đây là generator đã có trong train.
- CoSG EER: 4,04 → 3,81.
- Ultrashort EER: 5,07 → **3,65**. Riêng nhóm 0,5–1 giây theo VAD: 11,29 → 10,08.
- Probe codec: bona qua EnCodec/DAC/Mimi vẫn bị gọi là spoof. Không có gì thay đổi về codec, như dự kiến.

### Kết luận

- v7 là model tốt nhất trên strict-8 và full-14 pooled, và cải thiện rõ trên TTS mới, tiếng Trung và ultrashort.
- Đổi lại, v7 tụt ở Codecfake C7, DF21, DFADD và ADD22 T1/ADD23 R2.
- Hai lỗi codec ngược chiều nhau (ASV5 C04/C07 và Codecfake C7) vẫn là phần chặn pooled EER lớn nhất.
