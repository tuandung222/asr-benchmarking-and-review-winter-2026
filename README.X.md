# ASR Benchmarking & Review (`winter-2026`)

Giáo trình tiếng Việt thực chiến kèm mã nguồn kiểm chứng chạy trên CPU về **Benchmarking mô hình ASR (chia đều 50/50 giữa Offline / Non-streaming và Streaming)** và **Hướng dẫn đọc, soi, phản biện báo cáo giải trình của Speech Scientist** trước khi phê duyệt đưa lên production.

- **Website (GitHub Pages):** https://tuandung222.github.io/asr-benchmarking-and-review-winter-2026/
- **Báo cáo Sign-off Gate tự động:** https://tuandung222.github.io/asr-benchmarking-and-review-winter-2026/reports/latest-benchmark-review.html
- **Tác giả:** `tuandung222`

## Cấu trúc 8 Module

1. **Kiến trúc bộ Benchmark ASR chuẩn**: tách bạch bài toán chất lượng và bài toán hệ thống, phân tầng tập test (clean, noisy, far-field, domain entities, long-form, silence).
2. **Thước đo chất lượng & Bẫy chuẩn hóa văn bản**: `WER`, `CER`, `MER`, `WIL`, phân rã `Sub / Del / Ins`, `Entity Recall`, và bẫy Unicode NFD/NFC tiếng Việt.
3. **Kiểm định thống kê cho ASR**: Matched-Pairs Sentence-Segment Word Error (**MAPSSWE**, Gillick & Cox 1989) và **Paired Bootstrap Resampling** (Bisani & Ney 2004).
4. **Benchmarking Offline (Non-streaming) ASR**: `RTF`, `RTFx`, batch throughput scaling, độ trễ theo độ dài clip (5s-120s), long-form chunking và đường cong Pareto.
5. **Benchmarking Streaming ASR**: `First-Token Latency`, `Chunk Latency p50/p95/p99`, `Endpoint Latency`, `Partial Flicker (UER)` và bão hòa concurrency nhiều luồng đồng thời.
6. **Hướng dẫn đọc & phản biện báo cáo giải trình của Speech Scientist**: khung đọc 15 phút, 8 dấu hiệu "làm đẹp số", bộ câu hỏi phản biện trực diện và phân tích 3 mẫu báo cáo thực tế.
7. **Nhận diện Con số "Phông bạt", Làm quá & Thổi phồng**: giải phẫu 7 thủ thuật làm quá (Relative WERR trên nền clean, cắt outlier âm thầm, Oracle VAD, model-only RTFx, Mean latency, p-hacking) kèm mã nguồn chứng minh định lượng.
8. **Capstone: Automated A/B Harness & Sign-off Gate**: chạy chấm điểm, kiểm định thống kê, đối chiếu `v1` vs `v2` và xuất quyết định phê duyệt fail-closed.

## Chạy nhanh trên máy cá nhân

```bash
uv sync
make lint
make test
make gate
```

## Lưu ý & Tuyên bố miễn trừ (Disclaimer)

> Toàn bộ nội dung trong repository này được tổng hợp và hệ thống hóa từ các tài liệu học thuật (academic papers), mã nguồn mở và tài liệu kỹ thuật công khai của **cộng đồng Open-source Academic**, phục vụ mục đích học tập và nghiên cứu. Dự án này **không thuộc về, không đại diện cho và không liên kết với bất kỳ tổ chức hay doanh nghiệp nào**.
