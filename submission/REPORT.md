# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: MID 1 người: Trần Thanh Long - 2A202603674 · Máy: Intel Core Ultra 9 275HX, 32 GB RAM, NVIDIA GeForce RTX 5070 Ti Laptop GPU (Windows 11) · Engine + phiên bản: llama.cpp 1.1.1-dev (build 13043, commit 6606b17dd, llama-server)
Model: Qwen3-8B · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng `llama.cpp` (`llama-server` build 13043) với **Qwen3-8B-Q8_0**, **`-np 4`**, và bố cục prompt A (đặt system prompt + 18 tool schema cố định ở đầu). Dưới SLO (`TTFT p95 ≤ 2 s · ITL ≤ 100 ms`), `-np 4` đạt knee **0,8** req/s và goodput tối đa **0,668** req/s (ITL p50 `89,5` ms). `Qwen3-8B-Q8_0` **qua gate** (`23/30` task tiếng Việt), còn `Qwen3-8B-Q4_K_M` dù decode nhanh hơn 44% nhưng trượt nhẹ cửa 1 (`same_top_pct = 89,90 % < 90 %`).

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-8B-Q8_0 | `results/quant.json` |
| Số slot (-np) | 4 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0.8 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

![alt text](image.png)

Công thức: `bytes/token = 2 (K và V) × layers × kv_heads × head_dim × bytes_per_element` (với `f16` là `2` byte, `q8_0` là `34/32 = 1,0625` byte).
- **Qwen3-0.6B / 1.7B** (`28 × 8 × 128`): `114.688` B/token (`112` KiB/token), ở `-c 4096` tốn `448,0` MiB (`3.584` MiB ở 32k).
- **Qwen3-4B / 8B** (`36 × 8 × 128`): `147.456` B/token (`144` KiB/token), ở `-c 4096` tốn `576,0` MiB (`4.608` MiB ở 32k).
- **Qwen3-14B** (`40 × 8 × 128`): `163.840` B/token (`160` KiB/token), ở `-c 4096` tốn `640,0` MiB (`5.120` MiB ở 32k).

Đối chiếu với `llama-server` trên `Qwen3-8B-Q4_K_M.gguf` ở `-c 4096`:
- **KV `f16`**: tính `576,0` MiB, `llama-server` báo `576,0` MiB (**lệch 0,0 %**).
- **KV `q8_0`** (`-fa on`): tính `306,0` MiB, `llama-server` báo `306,0` MiB (**lệch 0,0 %**).

Lệch 0 % vì Qwen3 dùng full attention chuẩn (GQA), không có sliding window, hybrid layer hay MLA, nên công thức khớp chính xác bộ nhớ KV server cấp phát (hàm trong `servekit/kv.py` từ chối các kiến trúc hybrid/MLA/sliding-window thay vì trả số sai).

## 2 · Thứ tự prompt

**Dự đoán trước khi đo:** Layout A sẽ có TTFT nhanh hơn nhiều lần so với Layout B (`reuse 0`) vì giữ nguyên phần prefix cố định (~3.000 token) ở đầu nên dùng lại được KV cache (`cache_n` cao), còn Layout B đổi token giờ ngay đầu prompt khiến cache bị vô hiệu hoá mỗi lượt (`cache_n` rất thấp); kỳ vọng `--cache-reuse 256` có thể giúp B tái sử dụng phần cố định phía sau.

**Kết quả thực tế** (20 lượt, `-np 1`, `Qwen3-8B-Q4_K_M`):
- **A (`reuse 0`)**: TTFT trung vị **68** ms (`prompt_n` trung vị `42`, `cache_n` trung vị `2.990`).
- **B (`reuse 0`)**: TTFT trung vị **1.429** ms (`prompt_n` trung vị `3.018`, `cache_n` trung vị `14`).
- **B (`reuse 256`)**: TTFT trung vị **1.425** ms (`prompt_n` trung vị `3.018`, `cache_n` trung vị `14`).

**So với dự đoán:** Đúng ở nửa đầu (A nhanh hơn B khoảng **21 lần** vì giữ được gần như toàn bộ prefix trong cache), nhưng **sai ở nửa sau**: `--cache-reuse 256` **không** cứu được B (`cache_n` vẫn là `14`, `prompt_n` vẫn là `3.018`, TTFT gần như y hệt `B·reuse 0`). Lý do là vòng `--cache-reuse` của `llama-server` chỉ bỏ qua token thừa nằm trong cache (ví dụ khi cắt bớt lịch sử), chứ không bỏ qua token mới bị đổi ở đầu prompt, nên một token giờ thay đổi ngay đầu B đã chặn toàn bộ phần khớp phía sau.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): `max_mean_kld ≤ 0,05`, `min_same_top_pct ≥ 90 %`, `max_vi_drop_pts ≤ 5` điểm % so với `Q8_0` — vì trợ lý vận hành gọi tool và trả lời tiếng Việt nên cần giữ ≥ 90% đồng thuận top-1 và không tụt quá 1–2/30 câu.

| Bản | GiB | tg128 t/s | pp512 t/s | mean KLD | top-1 % | VN /30 | Gate |
|---|---|---|---|---|---|---|---|
| Qwen3-8B-Q4_K_M | 4.68 | 64.6 ± 1.5 | 2879 | 0.0131 | 89.90 | 23 (76.7%) | trượt |
| Qwen3-8B-Q8_0 | 8.11 | 44.7 ± 0.9 | 2844 | 0.0000 | 100.00 | 23 (76.7%) | qua |

Quant tăng tốc pha **decode** (`tg128`: `44,7 → 64,6` t/s, nhanh hơn 44% do decode bị giới hạn băng thông bộ nhớ khi đọc trọng số), nhưng **không** tăng tốc pha **prefill** (`pp512`: `2.844` vs `2.879` t/s, chênh ~1% trong mức nhiễu do prefill bị giới hạn năng lực tính toán). `Q4_K_M` trượt sát ngưỡng cửa 1 (`89,90 % < 90 %`), nên `Q8_0` là bản qua gate.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Open-loop Poisson, 20 request mỗi mức (`--rates 0.15 0.3 0.45 0.6 0.8 1.0 1.2`, `--stop-factor 6`, cùng seed `22`, prefix chung đã warm-up trong từng slot) trên `Qwen3-8B-Q8_0`:
- **`-np 1`**: knee **None** (ngay tại `0,15` req/s p95 TTFT đã là `2,214` s > `2,0` s SLO; `0,30`→`1,0` req/s p95 TTFT tăng từ `2,778` s lên `14,499` s; goodput tối đa `0,279` req/s).
- **`-np 2`**: knee **0,15** req/s (p95 TTFT `1,202` s, ITL p50 `55,6` ms; từ `0,30` req/s p95 TTFT vượt SLO lên `2,770` s → `11,943` s; goodput tối đa `0,360` req/s).
- **`-np 4`**: knee **0,8** req/s (p95 TTFT từ `0,410` s ở `0,15`/s lên `1,048` s ở `0,8`/s rồi vượt SLO tại `1,0`/s với `2,219` s; goodput tối đa **0,668** req/s).

**Đánh đổi ITL khi thêm slot:** Khi nhiều request chạy song song trong `-np 4`, mỗi bước decode phải xử lý nhiều chuỗi cùng lúc nên ITL p50 tăng dần theo tải: từ `39,7` ms (`0,15`/s) lên `64,4` ms (`0,6`/s), `89,5` ms tại knee `0,8`/s và `93,8` ms ở `1,0`/s — tiệm cận ngưỡng SLO `100` ms.

![Knee](../results/sweep.svg)

## Giới hạn

- **Base KLD:** Task 3 dùng `--base-model models/Qwen3-8B-Q8_0.gguf` (8-bit) thay vì file `Qwen3-8B-base.kld` (16-bit BF16) của GV, nên `Q8_0` mặc định có `KLD = 0` / `same-top = 100 %` và `Q4_K_M` chỉ đo độ lệch so với `Q8_0`.
- **Cửa 2 (context dài):** Chưa đo needle-in-a-haystack ở 16k/32k.
- **Kích thước mẫu:** KLD chỉ đo trên 8 chunk × 512 token; bộ task tiếng Việt chỉ gồm 30 câu nên chưa đủ phân biệt sai khác nhỏ; mỗi mức rate trong sweep có 20 request (p95 là giá trị thứ 19 nên có dao động mẫu nhỏ).
- **Giả định prefix:** Sweep chạy với `--prefix shared` (giả định cache hit cao); nếu thực tế mỗi request có prefix khác nhau (`--prefix unique`), knee sẽ giảm mạnh. Laptop chạy Windows có thể có tác vụ nền ảnh hưởng nhẹ tới độ ổn định từng lượt đo.
