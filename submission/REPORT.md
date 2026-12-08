# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: MID 1 người · Máy: Intel Core Ultra 9 275HX, 32 GB RAM, NVIDIA GeForce RTX 5070 Ti Laptop GPU (Windows 11) · Engine + phiên bản: llama.cpp 1.1.1-dev (build 13043, commit 6606b17dd, llama-server)
Model: Qwen3-8B · Ngày đo: 08/12/2026

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức: `bytes/token = 2 (K và V) × layers × kv_heads × head_dim × bytes_per_element` (với `f16` là `2` byte, `q8_0` là `34/32 = 1,0625` byte).
- **Qwen3-0.6B / 1.7B** (`28 × 8 × 128`): `114.688` B/token (`112` KiB/token), ở `-c 4096` tốn `448,0` MiB (`3.584` MiB ở 32k).
- **Qwen3-4B / 8B** (`36 × 8 × 128`): `147.456` B/token (`144` KiB/token), ở `-c 4096` tốn `576,0` MiB (`4.608` MiB ở 32k).
- **Qwen3-14B** (`40 × 8 × 128`): `163.840` B/token (`160` KiB/token), ở `-c 4096` tốn `640,0` MiB (`5.120` MiB ở 32k).

Đối chiếu với `llama-server` trên `Qwen3-8B-Q4_K_M.gguf` ở `-c 4096`:
- **KV `f16`**: tính `576,0` MiB, `llama-server` báo `576,0` MiB (**lệch 0,0 %**).
- **KV `q8_0`** (`-fa on`): tính `306,0` MiB, `llama-server` báo `306,0` MiB (**lệch 0,0 %**).

Lệch 0 % vì Qwen3 dùng full attention chuẩn (GQA), không có sliding window, hybrid layer hay MLA, nên công thức khớp chính xác bộ nhớ KV server cấp phát (hàm trong `servekit/kv.py` từ chối các kiến trúc hybrid/MLA/sliding-window thay vì trả số sai).

## 2 · Thứ tự prompt

[điền: TTFT trung vị của A, B (reuse 0), B (reuse 256) và cache_n. Trước khi đo bạn dự đoán gì? Kết quả có khác dự đoán không, vì sao?]

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): [điền ba ngưỡng và một câu lý do]

[điền: bảng kích thước, tg t/s ± độ lệch, pp t/s, mean KLD, same-top %, điểm tiếng Việt, qua/trượt gate. Quant tăng tốc pha nào, không tăng tốc pha nào?]

![Quant ladder](../results/quant.svg)

## 4 · Knee

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
