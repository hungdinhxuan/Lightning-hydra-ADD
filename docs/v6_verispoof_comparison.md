# Anti-spoof May2026, Nov2026, v6 và VeriSpoof

## Đánh giá detector tổng cục theo protocol công khai

Mục tiêu chính là pooled EER và mean EER trên 14 tập Speech-DF-Arena. Mốc VeriSpoof Base là 4,43% pooled / 4,28% mean. Mốc Plus là 2,14% / 1,79%. SpoofRadar v1.0 là phép đo bổ sung với 16 tập và pooled EER 4,23% / 4,04% cho Base / Plus. Các phép đo dưới đây kiểm tra từng lát của benchmark. Hiện chưa có pooled EER đủ 14 tập cho v6. [Speech-DF-Arena](https://github.com/Speech-Arena/speech_df_arena/tree/97a4445bc82638d7b0ebd62cc4d21f1d55ffb824) · [VeriSpoof, Bảng 1–2](https://arxiv.org/pdf/2611.04634v1#page=10)

### Phần đã đối chiếu với protocol Arena

| Tập · EER (%) | Trial | May | Nov | v6 gốc | VeriSpoof Base | VeriSpoof Plus |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ASVspoof5 full | 680.774 | 19,13 | 8,55 | — | 2,59 | 3,40 |
| ADD2022 Track 1 full | 109.199 | — | — | 18,77 | 14,05 | 8,65 |

Đối chiếu ID May/Nov phủ đủ ASVspoof5 chính thức, dùng score TensorRT FP16 lưu trữ. Đối chiếu khóa và nhãn ADD2022 phủ đủ 109.199 trial, dùng score v6 native PyTorch BF16 lưu trữ. So theo tên file gốc cho 0 trùng giữa ADD2022 eval và hai manifest v6. V6 trên ADD có 72,80% Accuracy@0.5, 97,48% bona recall và 62,87% spoof recall. Với CodecFake, score hiện có khớp 52.912/304.241 trial của Arena. EER trên phần đã khớp là 0,008%. Cần score phần còn thiếu trước khi so số này với kết quả toàn tập của VeriSpoof. [Protocol đã ghim](https://github.com/Speech-Arena/speech_df_arena/tree/97a4445bc82638d7b0ebd62cc4d21f1d55ffb824/protocol_files) · [Bảng 1](https://arxiv.org/pdf/2611.04634v1#page=10) · [ID ADD2022 đã ghép](/data/hungdx/v6-verispoof-review/public-detection/add22t1.intersection.tsv)

### Chấm trên cùng trial của VeriSpoof-Bench

Chấm May, Nov, v6 gốc và pilot full trên 10.000 trial ASVspoof5 và 1.797 trial CoSG, dùng cửa sổ 8 giây và lặp clip ngắn theo cách hiện thực benchmark công khai. Tất cả đầu vào khớp MD5 của tập phát hành. Giữ đủ trial theo protocol, với 11.761 SHA-256 audio riêng biệt và 0 trùng byte với train/dev v6. Hai cột VeriSpoof lấy từ score trực tiếp từng trial. EER tính lại cho tất cả các model trên cùng code xử lý điểm đồng hạng, nên có chênh lệch nhỏ so với số làm tròn trong Bảng 3. [Bản phát hành VeriSpoof-Bench](https://huggingface.co/datasets/AustinXiao/VeriSpoof-Bench/tree/7e8c1407b10cad28b91880fb5d30c0b3a41da67f) · [Điểm và protocol chạy lại](/data/hungdx/v6-verispoof-review/public-detection)

| EER / Accuracy@0.5 (%) | May | Nov | v6 gốc | v6 pilot full | VeriSpoof Base | VeriSpoof Plus |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ASVspoof5 · 10.000 | 18,94 / 88,83 | 7,34 / 98,84 | 5,83 / 98,67 | 5,97 / 98,54 | 2,24 / 99,04 | 3,41 / 95,69 |
| CoSG · 1.797 | 5,89 / 96,55 | 5,54 / 96,55 | 3,93 / 96,16 | 3,87 / 95,27 | 4,85 / 90,82 | 2,36 / 97,72 |

ASVspoof5 có 586 bona và 9.414 spoof. Ở C04/C07, 1.369 trial có 79 bona. EER của v6 gốc / pilot full / VeriSpoof Base / Plus lần lượt là 25,08 / 23,08 / 8,86 / 6,36%. Bona recall ở ngưỡng 0,5 lần lượt là 31,65 / 34,18 / 86,08 / 93,67%. Trên nhóm codec cổ điển, EER tương ứng là 1,17 / 1,71 / 1,64 / 3,41%. Các số này giúp ưu tiên codec thần kinh thay vì tăng mọi dạng augmentation đồng loạt. [Metadata ASVspoof5](/data/hungdx/v6-verispoof-review/public-detection/asv5.original.protocol.tsv)

### Recipe nên ưu tiên để cạnh tranh tổng cục

1. **Khóa phép đo trước khi chỉnh sampler.** Chấm v6 gốc và pilot trên đúng 14 protocol, giữ một cột May/Nov khi có trial khớp và dùng cùng đường inference nếu chấm mới. Báo cáo pooled EER, mean EER, EER từng corpus cùng Accuracy@0.5 và recall hai lớp. Chọn checkpoint và ngưỡng vận hành trên dev tách theo người nói, audio nguồn và họ generator. Khi nhập corpus, kiểm tra cả hash file và dấu vân tay PCM để phát hiện bản chuyển mã.
2. **Ưu tiên ADD2022 Track 1 và ASVspoof5.** V6 đang có 24.072 spoof và 3.012 bona trong nhóm ADD2022 train. Nhóm ASVspoof5 có 228.122 spoof, với 43.943 bona trong nhóm MLS dùng cho ASVspoof5. Tăng độ phủ kênh, nhiễu và độ đa dạng bona của các ô đang thiếu, giữ tỉ lệ hai nhãn trong từng điều kiện. Dùng official train hoặc nguồn bổ sung được phép. Với C04/C07, đưa neural-codec round-trip áp trên cả hai nhãn vào recipe. Với ADD, thử nhóm audio chất lượng thấp có nhiều kênh/nhiễu thực hơn, kèm phân phối biến đổi đối xứng. [Registry v6](/data/hungdx/registry_shards/data/development/manifests/v6.0.0/train.parquet) · [ADD2022](https://arxiv.org/abs/2202.08433)
3. **Nhập thêm nguồn theo khoảng trống và test theo cùng ngân sách.** V6 đã có 228.122 CoRS spoof và 223.561 CodecFake Xie spoof. Ưu tiên nguồn CoSG có generator hoặc kiến trúc mới, bona fide cùng bối cảnh, hoặc nhãn nguồn đáng tin từ train của CodecFake+/ST-Codecfake sau dedup. Tách nhãn codec dùng để truyền tín hiệu khỏi nhãn nguồn tổng hợp và nhãn proxy codec resynthesis. Có thể thêm nguồn ghi lại qua loa/mic như ReplayDF nếu giấy phép phù hợp, và FoR-norm train sau khi đối chiếu gap FoR trên Arena. Mỗi lượt so giữ nguyên checkpoint đầu và số bước. Lượt A cân lại sampler trên kho hiện có, lượt B thêm nguồn train mới, lượt C thử trộn vài lớp XLS-R và đầu ra frame/generator nếu vẫn còn gap. [CodecFake+](https://huggingface.co/datasets/CodecFake/CodecFake_Plus_Dataset) · [ST-Codecfake](https://zenodo.org/records/14631091) · [ReplayDF](https://deepfake-demo.aisec.fraunhofer.de/replay_df) · [Ablation VeriSpoof](https://arxiv.org/pdf/2611.04634v1#page=16)

## VeriSpoof dùng dữ liệu gì và huấn luyện ra sao?

| Hạng mục | VeriSpoof-Base | VeriSpoof-Plus |
| --- | --- | --- |
| Dữ liệu | Khoảng 0,38 triệu utterance. Split train chính thức của ASVspoof 2019 LA, ASVspoof 5, SpoofCeleb, MLAAD, STOPA, DFADD, LibriSeVoc và CodecFake+. Thêm PartialSpoof, HAD và PartialEdit với nhãn đoạn tổng hợp cho rationale. | Khoảng 4,4 triệu utterance. Giữ dữ liệu Base, thêm 7 nguồn spoof (ASVspoof 2015, ADD 2022 train/dev, Fake-or-Real, ReplayDF, SpeechFake, WaveFake, Codecfake F01–F06) và 5 nguồn bona fide (Common Voice 15.0, LibriSpeech, AISHELL-3, GigaSpeech, CN-Celeb2). Cân bằng nửa spoof theo 211 nguồn và nửa bona fide theo 18 dataset. |
| Lịch train | Perception alignment / forensic question tuning / grounded rationale tuning: 8k / 20k / 10k bước, global batch 32. | 79,2k / 20k / 10k bước, global batch 64. Perception alignment chạy sáu epoch với sampling cân bằng. |
| Holdout | Tác giả chỉ dùng split train, giữ riêng generator và kiến trúc MLAAD trong các protocol unseen. | Giữ cùng holdout, loại cả ChatTTS, FireRedTTS, Parler-TTS và StyleTTS 2 khỏi phần SpeechFake bổ sung. |

Qwen3-ASR đọc cửa sổ 8 giây, trộn học được 25 lớp và tạo 16 token mức utterance, 52 token mức frame. Perception alignment học audio tokenizer và DoRA của encoder khi LLM đóng băng. Forensic question tuning đóng băng encoder, thêm LoRA vào MiniCPM5-2B và học câu hỏi authenticity, nguồn, cặp cùng nguồn và điều kiện kênh. Grounded rationale tuning dùng learning rate thấp hơn, replay câu hỏi trước đó và thêm nhãn đoạn tổng hợp. Trong 20% ví dụ rationale, mô hình nhận một đoạn định vị bị đảo và chỉ học verdict tương ứng. Loss gồm next-token cross-entropy, OC-Softmax mức utterance (trọng số 0,1) và loss phân loại frame khi huấn luyện rationale (0,3). Tác giả báo cáo cập nhật 29,7 triệu trên tổng 2,85 tỷ tham số. [Bài báo, §3–4, Hình 4 và Bảng 19](https://arxiv.org/pdf/2611.04634v1#page=5)

Augmentation online lấy lại mẫu nhiễu MUSAN (noise/music/babble), RIR và codec, kể cả codec băng hẹp. Base dùng log augmentation làm nhãn cho nhiệm vụ điều kiện ghi âm. Cả hai lớp nhận cùng chính sách hậu xử lý gồm cắt/đệm silence, gain/clipping và lọc thông cao/thông dải. Dữ liệu bổ sung của Plus vẫn được augment nhưng không dùng nhãn augmentation này. Phiên bản tái tạo benchmark sử dụng audio mono 16 kHz, lấy 8 giây đầu và lặp clip ngắn. Với bản biến đổi, tham số kênh và seed có trong manifest. [Bài báo, §4 và §6.4](https://arxiv.org/pdf/2611.04634v1#page=8) · [Mã tái tạo audio](https://huggingface.co/datasets/AustinXiao/VeriSpoof-Bench/blob/7e8c1407b10cad28b91880fb5d30c0b3a41da67f/scripts/vsbench_audio.py)

## v6 tổ chức dữ liệu và train như thế nào?

- Bản v6 gốc dùng 3.550.276 utterance train và 211.189 dev. Bản phát hành loại 6.044 hàng trùng eval và 58.057 bản trùng byte. Audit trên 10 manifest eval lúc phát hành cho 0 trùng SHA/path. Dev vẫn trùng người nói với train ở sáu corpus, trong đó có SpeechFake, CodecFake Xie, EchoFake, VCTK và AISHELL-3. V6 cân bằng hai lớp trong batch và có macro EER cân bằng theo cell để chọn checkpoint. VeriSpoof-Plus cân bằng theo nguồn sinh spoof và corpus bona fide ngay ở sampler, đồng thời giữ riêng generator cùng họ kiến trúc xuyên corpus. [Audit registry](../plan/v6_pretraining_readiness.md#108-v600-release-and-production-launch-2026-12-03) · [VeriSpoof §4](https://arxiv.org/pdf/2611.04634v1#page=8)
- V6 gốc train 140k bước trên hai RTX 5090 với XLS-R 300M và Conformer-TCM. Frontend lấy lớp cuối, đầu ra utterance dùng class token qua CE hai lớp. Batch theo độ dài, tối đa 240 giây audio đã pad mỗi GPU. Trong 7,34 triệu lượt mẫu ở phần log sau khi resume, chín lựa chọn augmentation đều chiếm khoảng 11,1%. Các lựa chọn gồm hai RawBoost, telephony, codec ASV5 cổ điển, adversarial filter, filter kèm codec ASV5, MUSAN, RIR và nhánh giữ audio gốc. Cả hai nhãn dùng cùng phân phối. C04/C07 vắng trong tập codec round-trip ASV5 này. [Config v6](../configs/experiment/dec2026/v6_hf_xlsr_tcm_bucket.yaml) · [Chọn augmentation](../src/data/dataset_optimized.py#L163) · [Codec](../src/data/components/augwrapper.py#L908) · [Frontend và pooling](../src/models/components/xlsr_hf_conformertcm.py)
- Pilot kho đầy đủ đã nạp 97.645 nguồn v6 riêng biệt trong 1.500 bước. Pool short tạo 36.720 lượt, chia đều tiếng Trung/ngôn ngữ khác, bona/spoof và native/8 kHz mô phỏng. Trong **16.702 nguồn riêng biệt** đã lấy vào pool này, **15.264** dài từ hai giây và chỉ **44** có độ dài gốc 0,5–1 giây. Manifest train có **44.788** clip gốc 0,5–1 giây trên mọi corpus trước khi lọc vào pool short. Sampler chia đều ba dải độ dài đầu ra và thường chọn nguồn dài để crop. Nó tạo cặp 8 kHz bằng resample, còn nhánh short bỏ qua menu augmentation chung. [Sampler](../src/data/replay_pilot.py) · [Log mẫu đã cấp](/data/hungdx/v6-replay-pilot-full-1500/repair/csv/version_0/sampling_counts.json)
- Manifest có VoxCPM2 **20.991** mẫu, MOSS-TTS-Local-Transformer **1.050**, và nhóm tên chung Qwen3-TTS **1.824**. Cả ba nhóm có trường language trống và không có clip gốc 0,5–1 giây. Đây là các số đếm theo trường source. Cần chuẩn hóa phiên bản generator và bổ sung ngôn ngữ đã xác minh để biết số mẫu train ứng với từng ô benchmark, nhất là MOSS-1.7B và các bản Qwen3 Base. [Manifest đang dùng](/data/hungdx/registry_shards/data/development/manifests/v6.0.0/train.parquet)

### May và Nov

- **May2026** là checkpoint XLS-R + TCM-MDT. Recipe May còn trong repo dùng DSD Large Corpus, các view 1/2/3/4 giây, crop vị trí ngẫu nhiên, lặp audio ngắn và chọn RawBoostdf, RawBoost12 hoặc giữ nguyên. Đây là cấu hình May có thể đối chiếu. Log train đầy đủ gắn với checkpoint phát hành chưa được xác minh. [Cấu hình May](../configs/experiment/cnsl/May2026/17th_xlsr_conformertcm_mdt.yaml) · [Cấu hình dữ liệu](../configs/data/normal_largecorpus_multiview_cnsl.yaml)
- **Nov2026** tiếp tục từ May bằng LoRA rank 8. Batch 32 lấy 12 mẫu ASVspoof5 mới, 12 replay spoof và 8 replay bona fide. Replay lấy từ manifest DSD tháng 5 có 956.585 hàng mọi split. Pool mới gồm 17.544 bona và 35.088 spoof từ ASVspoof5 train/dev. Validation dùng phần người nói dev giữ riêng, có bản clean và bản qua codec. Stage 2c chạy 4.000 bước và thêm telephony vào mix. Stage 2d chạy thêm 1.000 bước với filter và codec cổ điển. C04/C07 vẫn nằm ngoài augmentation codec. Trên full ASVspoof5, EER May → Nov đi từ 19,13% xuống 8,55%, còn EER 4 ngôn ngữ 8 kHz tăng từ 0,69% lên 0,98%. [Lineage và recipe Nov](continual_training_asv5_nov2026.md)

## EER và Accuracy theo giao thức công khai

| Giao thức và metric (%) | Base | Plus |
| --- | ---: | ---: |
| Speech-DF-Arena, pooled EER / mean EER, 14 tập | 4,43 / 4,28 | 2,14 / 1,79 |
| SpoofRadar v1.0, pooled EER / mean EER, 16 tập | 4,23 / 3,76 | 4,04 / 1,65 |
| SpoofRadar v1.0, Accuracy / macro-F1 tại ngưỡng pooled EER | 95,77 / 94,29 | 95,96 / 94,54 |

Bảng 1 dùng toàn bộ trial của 14 protocol, khoảng 2,34 triệu lượt. EER theo tập (Base → Plus) trên các tập thường dùng để đối chiếu là LA19 0,49 → 0,22%, LA21 5,48 → 3,44%, DF21 0,97 → 1,24%, ASV5 2,59 → 3,40% và ITW 1,20 → 1,90%. Gains lớn trùng với nguồn được bổ sung như Codecfake 4,97 → 0,12% và Fake-or-Real 5,39 → 0,09%. Tác giả tự chấm bằng protocol công khai và so với snapshot ngày 31/10/2026. [Bài báo, §5, §6.1 và Bảng 1](https://arxiv.org/pdf/2611.04634v1#page=10)

Bảng 2 thêm XMAD-Bench và SpoofCeleb vào SpoofRadar v1.0, đồng thời dùng split test của LibriSeVoc. Accuracy ở bảng này lấy **ngưỡng pooled EER**. Riêng XMAD-Bench, EER tăng từ 0,24% lên 1,33% khi chuyển Base → Plus. Tại ngưỡng chung, Plus đánh dấu spoof 92,9% audiobook tiếng Nga bona fide, dù EER trong từng ngôn ngữ thấp (≤1,95%). Mean EER đo khả năng tách lớp theo tập, pooled EER và Accuracy ở ngưỡng cố định còn phản ánh độ ổn định của ngưỡng giữa các miền. [Bài báo, Bảng 2 và §6.1](https://arxiv.org/pdf/2611.04634v1#page=11)

## Accuracy@0.5 và 500 trial của Bảng 13

`detect()` cộng log-probability từng token của hai câu trả lời ứng viên, gồm token kết thúc `<|im_end|>`. Điểm trực tiếp là `log P(câu spoof | audio, prompt) − log P(câu bona fide | audio, prompt)`. VeriSpoof gán spoof khi điểm `> 0`, tương đương `sigmoid(điểm) > 0,5`. Trường hợp bằng ngưỡng được gán bona fide. Sigmoid ở đây chuẩn hóa giữa hai câu trả lời ứng viên. Chấm rationale bằng verdict sinh ở trường `DECISION`. [Bài báo, §3.1–3.3, §6.7](https://arxiv.org/pdf/2611.04634v1#page=5) · [Mã inference chính thức](https://github.com/swagshaw/verispoof/blob/cd98143d59bdf0e90276ab792e8df240cd76020b/verispoof/inference.py#L139-L219)

| Tập (500 trial mỗi dòng) | Bona fide / spoof | Base trực tiếp | Plus trực tiếp | Base rationale | Plus rationale |
| --- | ---: | ---: | ---: | ---: | ---: |
| LA19 | 250 / 250 | 99,2% | 100,0% | 99,6% | 99,0% |
| ASVspoof 5 | 250 / 250 | 97,6% | 97,4% | 97,0% | 98,8% |
| In-the-Wild | 250 / 250 | 99,4% | 98,4% | 98,8% | 98,0% |
| CoSG | 250 / 250 | 91,8% | 97,8% | 97,6% | 98,2% |
| MLAAD, unseen model | 0 / 500 | 85,8% | 99,4% | 97,4% | 99,4% |
| PartialSpoof | 250 / 250 | 90,2% | 80,0% | 91,2% | 89,2% |
| HAD | 0 / 500 | 99,0% | 48,4% | 99,0% | 97,6% |
| PartialEdit | 0 / 500 | 78,4% | 94,4% | 99,6% | 99,6% |
| LlamaPartialSpoof | 250 / 250 | 87,4% | 88,4% | 92,2% | 90,2% |
| LA19+proc | 250 / 250 | 98,4% | — | 99,0% | — |
| ITW+proc | 250 / 250 | 98,8% | — | 98,0% | — |

HAD, PartialEdit và MLAAD chỉ có spoof nên Accuracy trên ba dòng đó chính là spoof recall, và mỗi lỗi thay đổi điểm 0,2 điểm phần trăm. Các giá trị trong bảng lấy từ báo cáo v1. Khi chấm lại text công khai bằng parser chính thức, verdict rationale khớp các dòng có số trong bài báo. Artifact còn có verdict rationale của Plus cho LA19+proc (98,8%) và ITW+proc (98,6%). [Bài báo, Bảng 13](https://arxiv.org/pdf/2611.04634v1#page=20) · [VeriSpoof-Bench, artifact gốc](https://huggingface.co/datasets/AustinXiao/VeriSpoof-Bench/tree/7e8c1407b10cad28b91880fb5d30c0b3a41da67f)

Manifest công khai nằm ở `data/ad_reasoning__<subset>.parquet`. Dùng `item_id` để ghép output VeriSpoof với manifest. Để ghép score v6, dùng corpus cùng `audio[0].utt_id` hoặc tên file từ `audio_path_a` nếu ID nội bộ tương ứng, rồi kiểm tra nhãn và biến thể. Với bản `+proc`, đối chiếu thêm `audio[0].md5` của file nguồn và thông số `post_processing`/seed. Trùng ID xác nhận cùng trial nguồn. Muốn so cùng waveform đầu vào còn cần cùng preprocessing, cửa sổ và biến đổi kênh. [Manifest tại revision đã kiểm tra](https://huggingface.co/datasets/AustinXiao/VeriSpoof-Bench/tree/7e8c1407b10cad28b91880fb5d30c0b3a41da67f/data)

Các Parquet `reference_results/*/ad_reasoning__*.parquet` chứa text rationale và không có điểm trực tiếp. Có thể lấy điểm trực tiếp từ `reference_results/*/authenticity__*.parquet` khi audio và nhãn khớp manifest. Đã xác minh CoSG khớp 500/500 và tái lập Base 459/500, Plus 489/500 ở ngưỡng 0. ASV5 khớp 179/500, ITW 165/500 và LA19 59/500 trong các file detection công khai. Không có file điểm trực tiếp tương ứng cho PartialSpoof, PartialEdit, HAD, MLAAD, LlamaPartialSpoof và các bản `+proc`. Các tỷ lệ tổng hợp của bài báo vẫn cho phép so Accuracy nếu v6 có đủ chính xác các trial của từng dòng. [Điểm Base](https://huggingface.co/datasets/AustinXiao/VeriSpoof-Bench/tree/7e8c1407b10cad28b91880fb5d30c0b3a41da67f/reference_results/verispoof_base) · [Điểm Plus](https://huggingface.co/datasets/AustinXiao/VeriSpoof-Bench/tree/7e8c1407b10cad28b91880fb5d30c0b3a41da67f/reference_results/verispoof_plus)

## So trực tiếp trên trial Bảng 13

Đã kiểm tra MD5 của file gốc theo bản phát hành VeriSpoof-Bench và chấm May, Nov cùng hai checkpoint v6 trên đúng 500 trial của mỗi tập bên dưới. Các số 8 giây dùng cửa sổ đầu và lặp tín hiệu nếu quá ngắn, như cách hiện thực benchmark công khai. Các số native dùng audio gốc. May/Nov chạy TCM-MDT batch 1 và v6 dùng batch có mask. Tất cả đều chạy PyTorch BF16 và so logit ở ngưỡng 0,5. Với PartialEdit, 479 file có hash khác và 21 file vắng trên bản NAS. Điểm VeriSpoof là tỷ lệ trực tiếp công bố ở Bảng 13. [Paper, Bảng 13](https://arxiv.org/pdf/2611.04634v1#page=20) · [Trial đã đối chiếu](/data/hungdx/v6-verispoof-review/exact.meta.tsv)

| Accuracy@0.5 (%) | May native / 8 s | Nov native / 8 s | v6 gốc native / 8 s | Pilot full native / 8 s | VeriSpoof Base trực tiếp | VeriSpoof Plus trực tiếp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PartialSpoof, 250 bona / 250 spoof | 78,6 / 78,0 | 82,8 / 83,2 | 92,4 / 82,0 | **94,2 / 91,0** | 90,2 | 80,0 |
| HAD, 500 spoof | 13,8 / 15,0 | 18,6 / 19,6 | 100,0 / 100,0 | 100,0 / 100,0 | 99,0 | 48,4 |
| ASVspoof5, 250 bona / 250 spoof | 83,4 / 84,6 | 91,2 / 90,4 | 95,2 / 95,4 | 95,6 / 95,4 | **97,6** | 97,4 |

Ở cửa sổ 8 giây, pilot full cao hơn Base 0,8 điểm accuracy ở PartialSpoof và thấp hơn 2,2 điểm ở ASVspoof5. HAD đo spoof recall. Trên 500 trial PartialSpoof native, v6 gốc → full tăng bona recall 95,6 → 99,6%, spoof recall 89,2 → 88,8%. Ép đầu vào full thành 8 giây làm spoof recall PartialSpoof giảm 88,8 → 83,6%. Với ASVspoof5 native, pilot full đạt 91,6% bona recall và 99,6% spoof recall. Đối chiếu SHA-256 của 1.500 file cho 0 bản trùng byte trong train và dev v6. Kết quả dùng tập con 500 mẫu cho từng corpus. Cần cùng protocol nếu muốn đặt v6 vào bảng xếp hạng pooled Speech-DF-Arena hoặc SpoofRadar. [Điểm May 8 giây](/data/hungdx/v6-verispoof-review/may.exact.tile8.tsv) · [Điểm Nov 8 giây](/data/hungdx/v6-verispoof-review/nov.exact.tile8.tsv) · [Điểm v6 gốc 8 giây](/data/hungdx/v6-verispoof-review/base.exact.tile8.tsv) · [Điểm full 8 giây](/data/hungdx/v6-verispoof-review/full.exact.tile8.tsv)

### Benchmark nội bộ ở ngưỡng 0,5

| Accuracy@0.5 (%) | Mẫu | May | Nov | v6 gốc | 40/40/20 | Pilot full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trung 8 kHz | 10.000 | 98,57 | 97,76 | 93,89 | 96,83 | 97,02 |
| Ultrashort | 80.000 | 97,23 | 97,06 | 93,39 | 95,13 | 94,90 |
| VAD 0,5–1 s | 3.986 | 94,03 | 94,61 | 84,19 | 88,46 | 87,68 |
| PartialSpoof | 71.237 | — | 72,85 | 89,64 | 79,43 | 93,06 |
| ASVspoof5 | 20.000 | 87,12 | 96,24 | 97,84 | 97,89 | 97,96 |
| ASVspoof5 C04/C07 | 2.744 | 81,16 | 86,15 | 85,75 | 86,92 | 87,10 |

| EER (%) | May | Nov | v6 gốc | Pilot full |
| --- | ---: | ---: | ---: | ---: |
| Trung 8 kHz | 1,50 | 1,90 | 7,10 | 3,02 |
| Ultrashort | 2,65 | 3,14 | 6,51 | 5,07 |
| VAD 0,5–1 s | 5,91 | 6,26 | 13,44 | 11,29 |
| PartialSpoof | — | 8,61 | 8,40 | 3,52 |
| ASVspoof5 | 18,36 | 8,03 | 7,03 | 6,92 |
| ASVspoof5 C04/C07 | 46,14 | 39,60 | 38,71 | 28,02 |

Các hàng dùng cùng ID giữa các checkpoint có số. ASVspoof5 dùng score TensorRT FP16 lưu trữ cho May/Nov và score PyTorch BF16 cho v6. May ultrashort lấy từ score native BF16 đã lưu, ghép đủ 80.000 tên file duy nhất. May PartialSpoof chỉ có phép chấm mới trên 500 file của Bảng 13. C04/C07 của pilot full đạt **35,40% bona recall** so với 18,98% của May và 30,66% của Nov. Tỷ lệ spoof cao che bớt lỗi báo giả trên giọng thật khi nhìn accuracy tổng. [Score May ultrashort](/data/hungdx/v6-verispoof-review/may.short.historical.tsv) · [Báo cáo ASVspoof5 May/Nov](continual_training_asv5_nov2026.md#result) · [Benchmark pilot](/data/hungdx/v6-replay-pilot-full-1500/report.md)

Trên tiếng Trung 8 kHz, pilot full nhận đúng 69,76% spoof VoxCPM2 và 65,53% MOSS-TTS-1.7B. May đạt 98,05% và 80,10%, Nov đạt 98,05% và 83,98% trên đúng hai nhóm này. Trên ultrashort, spoof recall May / Nov / full lần lượt là 96,90 / 97,45 / 91,01% cho MLAAD v7, 95,21 / 94,00 / 90,71% cho v10 và 95,26 / 94,63 / 96,52% cho v9. [Score May](/data/hungdx/v6-verispoof-review/may.chinese8.historical.tsv) · [Score Nov](/data/hungdx/v6-verispoof-review/nov.chinese8.historical.tsv) · [Điểm pilot](/data/hungdx/v6-replay-pilot-full-1500/test_scores)

### Probe biến đổi kênh

Lấy 1.000 bona và 1.000 spoof không codec từ tập ASVspoof5 nội bộ, seed 261104634. Mỗi file có bản gốc, high-pass 2 kHz Butterworth bậc 4 zero phase, thêm 0,5 giây im lặng cuối clip, và gain +10 dB giới hạn ở ±1. Áp cùng phép biến đổi lên cả hai lớp. Đây là phép đo nội bộ theo ý tưởng Bảng 9 trên tập mẫu và triển khai riêng. [Manifest probe](/data/hungdx/v6-verispoof-review/probe.meta.tsv) · [Bảng 9](https://arxiv.org/pdf/2611.04634v1#page=17)

| Điều kiện | Accuracy@0.5 May (%) | Nov (%) | v6 gốc (%) | Full (%) |
| --- | ---: | ---: | ---: | ---: |
| Gốc | 92,55 | 99,90 | 99,85 | 99,90 |
| High-pass 2 kHz | 92,00 | 93,80 | 92,30 | 96,55 |
| Pad 0,5 s | 93,55 | 99,85 | 99,10 | 96,85 |
| Gain +10 dB, clip | 88,50 | 99,65 | 99,95 | 100,00 |

| Điều kiện | Lỗi bona May / Nov / v6 gốc / full (%) | Lỗi spoof May / Nov / v6 gốc / full (%) |
| --- | ---: | ---: |
| Gốc | 0,1 / 0,2 / 0,3 / 0,2 | 14,8 / 0,0 / 0,0 / 0,0 |
| High-pass 2 kHz | 4,3 / 12,3 / 14,5 / 5,0 | 11,7 / 0,1 / 0,9 / 1,9 |
| Pad 0,5 s | 0,2 / 0,3 / 1,8 / 6,3 | 12,7 / 0,0 / 0,0 / 0,0 |
| Gain +10 dB, clip | 0,3 / 0,4 / 0,1 / 0,0 | 22,7 / 0,3 / 0,0 / 0,0 |

Thêm im lặng cuối clip làm lỗi bona của pilot full tăng từ 0,2% lên 6,3% trên cùng file, còn Nov tăng từ 0,2% lên 0,3%. Pilot full giảm lỗi bona sau high-pass so với Nov. May giữ lỗi bona thấp qua ba biến đổi và thường bỏ sót spoof ASVspoof5 hơn, rõ nhất sau gain/clipping. [Điểm May](/data/hungdx/v6-verispoof-review/may.probe.tsv) · [Điểm Nov](/data/hungdx/v6-verispoof-review/nov.probe.tsv) · [Điểm gốc](/data/hungdx/v6-verispoof-review/base.probe.tsv) · [Điểm full](/data/hungdx/v6-verispoof-review/full.probe.tsv)

## Ưu tiên cho pilot kế tiếp

1. **Đổi cách lấy nguồn trong pool short.** Dành một quota riêng cho clip có 0,5–1 giây tiếng nói theo VAD, chia bona/spoof rồi cân theo ngôn ngữ và generator. Bổ sung cặp 16/8 kHz với bản resample và codec điện thoại thật. Ưu tiên VoxCPM2, VoxCPM-0.5B, MOSS-1.7B và MLAAD v7/v10 ở những nguồn train đã xác minh. Đo cân bằng theo family và tách dev theo người nói, câu nguồn, generator và họ kiến trúc xuyên corpus. Báo cáo riêng source tự ngắn và crop từ source dài. [Sampler hiện tại](../src/data/replay_pilot.py) · [Recall theo generator](/data/hungdx/v6-replay-pilot-full-1500/report.md)
2. **Chạy ablation kênh cùng ngân sách.** Tách phép thử đổi sampler short và phép thử thêm hậu xử lý silence/filter đối xứng. Với C04/C07, dùng round-trip neural codec trên cả bona và spoof từ train, kèm bản native cùng nguồn, rồi đo bona recall và EER theo codec trên eval. Giữ lại phép kiểm tra trước/sau 0,5 giây im lặng, report ngưỡng 0,5 và một ngưỡng khóa từ dev. [Bảng 8–9](https://arxiv.org/pdf/2611.04634v1#page=16)
3. **Tách rõ codec truyền tín hiệu khỏi generator và giữ nhãn span.** Với metadata đáng tin, thử nhánh dự đoán họ generator/codec tổng hợp trên spoof, tách trường codec truyền dẫn, và kiểm soát số bước lẫn số mẫu binary. Với PartialSpoof, thử đầu ra frame từ Conformer với nhãn span căn theo crop và kết hợp điểm các đoạn nghi vấn với điểm utterance hiện có. Đo miss theo độ dài span và false alarm trên bona cùng miền. Nếu vẫn vướng biểu diễn sau ablation dữ liệu, thử trộn vài tầng XLS-R với head hiện có. [Bảng 8, 10 và 13](https://arxiv.org/pdf/2611.04634v1#page=16)

## Bằng chứng ablation từ VeriSpoof

- **Giữ augmentation kênh đối xứng giữa hai lớp.** Ở Bảng 9, hậu xử lý hai lớp giảm spoof lọt sau high-pass 2 kHz trên ITW 11,9 → 3,7%, ASV5 11,6 → 1,7% và LA19 26,8 → 7,4%. Với bona fide ASV5, lỗi sau pad silence 0,5 giây giảm 12,4 → 4,0%, sau gain +10 dB gây clipping giảm 15,6 → 8,4%. Gắn nhãn hậu xử lý không giúp nhất quán. Có thể tái dùng năm phép thử này để đo miss/false alarm của v6 ở ngưỡng 0,5. [Bài báo, Bảng 9](https://arxiv.org/pdf/2611.04634v1#page=17)
- **Đo tác động từng nhóm augmentation và độ dài.** Bảng 8 ghi nhận thêm codec băng hẹp giảm EER ASV5 từ 5,95 xuống 4,27% và mean EER detection degraded từ 6,33 xuống 5,91%. Thêm hậu xử lý hai lớp ở bước cuối giảm mean EER detection clean từ 2,61 xuống 1,84% nhưng degraded tăng 6,20 → 6,62%. Đổi cửa sổ 4 → 8 giây cải thiện mean degraded 9,80 → 8,35% trong khi EER ASV5 tăng 8,06 → 8,54%. So v6 theo bin thời lượng và theo codec sẽ cho biết mỗi biến đổi tác động vào nhóm nào. [Bài báo, Bảng 8](https://arxiv.org/pdf/2611.04634v1#page=16)
- **Thử nhãn nguồn trên codec giả và kiểm tra tác động chéo.** Bảng 10 so multi-task với binary-only tại cùng số câu authenticity và tại cùng số bước. Với CodecFake+, EER lần lượt là 2,24%, 8,40% và 12,62%. So cùng số bước trên CoSG, 4,51% so với 5,29% với khoảng tin cậy bao gồm 0. Trên ASVspoof 2021 LA, multi-task tăng lỗi (3,40% so với 1,77% hoặc 2,09%). Một nhánh thử dự đoán generator/codec từ metadata hiện có nên dùng hai đối chứng này và tách generator chưa thấy. [Bài báo, Bảng 10](https://arxiv.org/pdf/2611.04634v1#page=18)
- **Thử giám sát mức frame cho giả mạo một phần.** Thử đầu ra theo frame với nhãn span rồi đo khả năng phát hiện đoạn ngắn trên PartialEdit, HAD và PartialSpoof. Bảng 13 cho thấy lợi ích rõ nhất khi verdict dựa vào định vị trên các tập này. Ví dụ Base trên PartialEdit tăng từ 78,4% trực tiếp lên 99,6% với rationale. Giữ thêm một tập bona fide cùng miền để đo false alarm đi kèm. [Bài báo, §6.6–6.7 và Bảng 13](https://arxiv.org/pdf/2611.04634v1#page=19)
