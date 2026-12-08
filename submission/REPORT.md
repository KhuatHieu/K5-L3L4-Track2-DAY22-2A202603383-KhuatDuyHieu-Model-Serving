# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

**Nhóm** Khuất Duy Hiếu

**Máy** Intel Core Ultra 7 155H, 15 GiB RAM theo hệ điều hành, NVIDIA GeForce RTX 4060 Laptop GPU (8.188 MiB VRAM), Fedora Linux 45

**Hồ sơ nguồn** `powersave` theo thiết lập người dùng giữ ở cả hai đợt. Trên Fedora, `tuned-adm active` xác nhận `powersave` trong đợt cắm sạc.

**Engine** llama.cpp 1.1.1-dev, build 12977 (`1579b0254`), CUDA 13.5. Bản build nhận RTX 4060 Laptop là `CUDA0`.

**Model** Qwen3-4B · **Ngày đo** 08/12/2026

Chọn 4B để dành bộ nhớ cho KV cache và compute buffer khi tăng số slot. Các GGUF lấy ở revision `22c9fc8a8c7700b76a1789366280a6a5a1ad1120`. [unsloth/Qwen3-4B-GGUF](https://huggingface.co/unsloth/Qwen3-4B-GGUF/tree/22c9fc8a8c7700b76a1789366280a6a5a1ad1120)

Thiết lập server khi đo là `LLAMA_ARG_N_GPU_LAYERS=all`, `LLAMA_ARG_FIT=off`, `LLAMA_ARG_CACHE_RAM=0` và `LLAMA_ARG_CACHE_REUSE=0`. Task 2 ghi đè reuse bằng cờ riêng cho từng biến thể. Log xác nhận cả 37 lớp tính cả lớp đầu ra của Q4_K_M được offload sang GPU. Mức VRAM cao nhất lấy mẫu mỗi 3 giây trong chuỗi đo KV, prompt và sweep là 4.896 MiB.

## Khuyến nghị

Dùng **llama.cpp b12977 CUDA, Qwen3-4B-Q4_K_M, 2 slot** và đặt khối system cùng tool schema ở đầu prompt. Cấu hình đạt knee **0.784 req/s** với goodput **0.697 req/s**, TTFT p95 **1.803 s** và ITL p95 **54.4 ms**. Q4_K_M qua gate với mean KLD 0.015048, top-1 trùng 91.569% và 25/30 câu tiếng Việt, kém Q8_0 một câu.

Q4_K_M với 2 slot lặp lại knee **0.784 req/s** khi cắm sạc. Cùng đợt đo đó, Q8_0 với 2 slot đạt **0.627 req/s**. Hai slot Q4_K_M là cấu hình mặc định có kết quả nhất quán ở hai đợt.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-4B-Q4_K_M.gguf | `results/quant.json` |
| Số slot (-np) | 2 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0.784 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL p95 ≤ 100 ms | `results/sweep.json` |

## 1 · KV calculator

Với attention của Qwen3, mỗi layer lưu một vector K và một vector V cho mỗi KV head. Chi phí theo token bằng `2 × số layer × số KV head × head_dim × số byte mỗi phần tử`. Kiểu f16 dùng 2 byte/phần tử, còn q8_0 dùng 34 byte cho mỗi khối 32 phần tử.

| Cấu hình | Số layer | KV head | Head dim | Byte/token (f16) | MiB tại 4096 token (f16) |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 28 | 8 | 128 | 114688 | 448 |
| Qwen3-1.7B | 28 | 8 | 128 | 114688 | 448 |
| Qwen3-4B | 36 | 8 | 128 | 147456 | 576 |
| Qwen3-8B | 36 | 8 | 128 | 147456 | 576 |
| Qwen3-14B | 40 | 8 | 128 | 163840 | 640 |

Đối chiếu với `Qwen3-4B-Q4_K_M.gguf` ở `-c 4096 -np 1`. KV f16 tính được **576,00 MiB**, server cấp **576,00 MiB**. KV q8_0 tính được **306,00 MiB**, server cấp **306,00 MiB**. Cả hai lệch **0,00%**. Đổi kiểu KV từ f16 sang q8_0 giảm 270 MiB, tương đương 46,875% ở context này.

## 2 · Thứ tự prompt

**Dự đoán trước khi đo (08/12/2026).** A giữ khối system và tool schema ở đầu nên sẽ tái sử dụng phần lớn prompt. B đổi giờ ở đầu nên phải prefill gần như toàn bộ và TTFT trung vị dự kiến cao hơn A ít nhất 5 lần. B với `--cache-reuse 256` dự kiến vẫn gần B với reuse 0 vì token giờ đã đổi ở phía trước khối cố định.

Mỗi biến thể chạy 20 lượt đo sau một lượt warm-up, với `-np 1 -c 8192` và tối đa 8 token đầu ra.

| Biến thể | TTFT trung vị (ms) | `cache_n` trung vị | `prompt_n` trung vị |
|---|---:|---:|---:|
| A · reuse 0 | 107 | 2990 | 42 |
| B · reuse 0 | 3634 | 14 | 3018 |
| B · reuse 256 | 3642 | 14 | 3018 |

TTFT của B cao gấp khoảng 34 lần A. Kết quả khớp dự đoán về chiều thay đổi và vượt mức 5 lần dự đoán ban đầu. Ở B, token giờ đổi ngay đầu prompt nên phần khớp liên tục với cache dừng sau 14 token. Trong bản b12977, cơ chế reuse có thể bỏ qua token cũ trong cache khi tìm đoạn khớp. Token giờ mới vẫn nằm ở đầu prompt và chặn khối system phía sau. Hai đường B có cùng số token cache và prefill, TTFT chỉ chênh 8 ms. [Mã nguồn llama-server b12977](https://github.com/ggml-org/llama.cpp/blob/b12977/tools/server/server-context.cpp)

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng chốt trong `submission/gate.json` trước khi đo gồm mean KLD ≤ 0,05, top-1 trùng ≥ 90% và giảm tối đa 5 điểm phần trăm trên tập tiếng Việt. Với 30 câu, ngưỡng cuối cho phép mất tối đa một đáp án đúng.

Logits tham chiếu được tạo từ Qwen3-4B BF16 trên `data/logix/kld_text.txt` với `llama-perplexity -c 512 --chunks 8 -ngl 24 -t 6 -tb 6`. Hai bản quant dùng cùng logits, context và số chunk. Tốc độ lấy mean ± độ lệch chuẩn của 3 lần chạy `llama-bench -p 512 -n 128 -r 3`. Task tiếng Việt chạy greedy với tối đa 32 token, tính chênh lệch điểm so với Q8_0.

| Bản | GiB | Prefill pp512 (token/s) | Decode tg128 (token/s) | Mean KLD | Top-1 trùng | PPL quant / BF16 | Đúng tiếng Việt | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-4B-Q4_K_M | 2.33 | 951.0 ± 4.3 | 25.0 ± 0.08 | 0.015048 | 91.569% | 1.008611 | 25/30 | Qua |
| Qwen3-4B-Q8_0 | 3.99 | 1029.2 ± 19.4 | 21.6 ± 0.05 | 0.000627 | 97.941% | 1.001098 | 26/30 | Qua |

Q4_K_M tăng tốc decode khoảng **16%** so với Q8_0 và giảm kích thước file khoảng **42%**. Prefill pp512 của Q4_K_M thấp hơn khoảng **8%** trong phép đo này. Q8_0 bám sát phân phối BF16 hơn và trả lời đúng thêm một câu tiếng Việt. Mức giảm **3.33 điểm phần trăm** của Q4_K_M nằm trong ngưỡng 5 điểm đã chốt.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO chốt trước khi đo (08/12/2026).** TTFT p95 ≤ 2 s và p95 của ITL trung bình theo request ≤ 100 ms. Dự kiến 2 slot nâng knee so với 1 slot nhờ xử lý đồng thời, còn 4 slot có thể làm ITL cao hơn.

### Đợt đầu khi chạy pin

Q4_K_M, tải open-loop Poisson với cùng seed 22 ở mọi mức và 20 request mỗi mức. Warm-up hai lượt trên từng slot với prefix chung. Mỗi request yêu cầu 32 token đầu ra và bật `ignore_eos`. Context là `4096 × -np`, KV dùng f16. Dãy rate lấy theo thời gian của một request chạy riêng ở mức một slot.

| Tải đến (req/s) | 1 slot TTFT p95 (s) / ITL p95 (ms) | 2 slot TTFT p95 (s) / ITL p95 (ms) | 4 slot TTFT p95 (s) / ITL p95 (ms) |
|---:|---:|---:|---:|
| 0.314 | 2.572 / 48.1 | 1.201 / 54.0 | 0.204 / 66.6 |
| 0.471 | 3.430 / 48.3 | 1.435 / 54.2 | 0.215 / 82.0 |
| 0.627 | 4.869 / 48.4 | 1.714 / 54.0 | 0.306 / 100.3 |
| 0.784 | 7.778 / 48.6 | 1.803 / 54.4 | 0.360 / 101.4 |
| 0.941 | — | 2.443 / 54.7 | 0.310 / 102.8 |
| 1.255 | — | 3.982 / 54.8 | 0.720 / 103.7 |
| 1.569 | — | 5.939 / 54.8 | 0.910 / 70.8 |
| 1.882 | — | — | 1.334 / 63.9 |

Knee được lấy tại mức cao nhất trong dãy liên tục đạt hai ngưỡng độ trễ, không có lỗi và qua kiểm tra ổn định của starter. Một slot đã vượt TTFT ở mức thấp nhất 0.314 req/s. Hai slot đạt knee **0.784 req/s**, xử lý xong **0.733 req/s**, goodput **0.697 req/s** và có 19/20 request đạt cả hai ngưỡng tại mức này. Bốn slot đạt knee **0.471 req/s** vì ITL p95 đã lên **100.3 ms** ở 0.627 req/s. Hai mức cao nhất của 4 slot lại có p95 dưới ngưỡng, nhưng dãy tải đã trượt ITL ở bốn mức trước đó. Cần mẫu dài hơn để xác nhận vùng tải này.

Ở cùng mức 0.784 req/s, thêm slot giảm TTFT p95 từ 7.778 s xuống 1.803 s rồi 0.360 s. ITL p95 tăng từ 48.6 ms lên 54.4 ms rồi 101.4 ms. Điều này giải thích vì sao 2 slot cho knee cao nhất trong phép đo Q4_K_M dù 4 slot xử lý nhiều request hơn ở các mức tải cao.

![Knee](../results/sweep.svg)

### So sánh hai bản quant khi cắm sạc

Hai bản chạy lần lượt trên cùng RTX 4060, profile `powersave`, với 20 request mỗi mức, seed 22, hai lượt warm-up mỗi slot, prefix chung, 32 token đầu ra và KV f16. Dùng chung dãy tải 0.314, 0.471, 0.627, 0.784, 0.941, 1.255, 1.569, 1.882 và 2.350 req/s. Các đường quá tải dừng sớm theo starter. Peak VRAM lấy mẫu trong đợt này là 6.598 MiB.

| Bản | Slot | Knee theo starter (req/s) | TTFT p95 tại knee (s) | ITL p95 tại knee (ms) | Hoàn tất tại knee (req/s) | Goodput tại knee (req/s) |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K_M | 2 | 0.784 | 1.704 | 52.1 | 0.736 | 0.699 |
| Q8_0 | 2 | 0.627 | 1.855 | 58.6 | 0.592 | 0.563 |
| Q4_K_M | 4 | 2.350 | 1.864 | 66.1 | 1.613 | 1.533 |
| Q8_0 | 4 | 0.471 | 0.260 | 97.0 | 0.452 | 0.429 |

Với một slot, cả hai đã vượt TTFT ở 0.314 req/s. Ở cùng tải 0.784 req/s và 2 slot, Q4_K_M đạt TTFT p95 1.704 s còn Q8_0 vượt ngưỡng ở 2.235 s. Với 4 slot, Q8_0 gặp giới hạn ITL trước. Ở 0.627 req/s, TTFT p95 chỉ 0.307 s nhưng ITL p95 lên 108.8 ms.

Q4_K_M với 4 slot đạt hai ngưỡng độ trễ ở 2.350 req/s, mức cao nhất đã thử. Hệ thống hoàn tất 1.613 req/s tính cả thời gian xả hàng chờ. Trung vị e2e của 10 request sau tăng từ 2.315 s lên 3.380 s so với 10 request đầu. Cờ ổn định của starter dựa trên thời gian xả ước tính, nên kết quả 20 request này chỉ là số đo tải ngắn. Đợt pin cũng cho thấy ITL của 4 slot có thể vượt ngưỡng từ 0.627 req/s.

[Số đo Q4_K_M](../results/sweep-q4-ac.json) · [Biểu đồ Q4_K_M](../results/sweep-q4-ac.svg) · [Số đo Q8_0](../results/sweep-q8-ac.json) · [Biểu đồ Q8_0](../results/sweep-q8-ac.svg)

## Giới hạn

- Máy chạy pin khi đo prompt. Các lần đo tải chạy pin và cắm sạc diễn ra ở hai thời điểm, trên cùng profile `powersave` theo thiết lập người dùng. Kết quả giữa hai đợt không đủ để quy chênh lệch riêng cho trạng thái cắm sạc.
- Kết quả áp dụng cho Qwen3-4B, dữ liệu LogiX và 4.096 token context mỗi slot ở phép đo tải. Prefix chung đã được warm-up, nên workload đổi prefix liên tục có thể cho TTFT và knee khác.
- Mỗi mức tải có 20 request. p95 theo nearest-rank là giá trị thứ 19 trong 20 request thành công, nên mẫu ngắn dễ dao động. Gate có 30 task tiếng Việt và một tập KLD nhỏ. Cửa 2 về độ chính xác ở context dài chưa được đo.
- ITL được đo ở client theo các sự kiện SSE có nội dung. Một số chữ tiếng Việt được gửi gộp trong một sự kiện, vì vậy số đoạn nhận ở client có thể thấp hơn 32 token decoder sinh. Dùng request/giây để so thông lượng tại knee.
