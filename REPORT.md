# Báo cáo Day 16 · Buổi 1 Track 4

**Mã số:** 2A202603910 (Vũ Văn Trường)   **Seed (in từ `set_student`):** 1062191040 · session tag `351b05ab`
**Mã phiên:** D16-KFQ7RNPNJJ   Dữ liệu: train 22 770 / val 3 870 · 1 812 đặc trưng (HOG 1 764 + màu 48).

## 0. Kết quả

Accuracy val của bản nộp (**final**, `seed_offset = 0`): **92,17%** · macro-F1 **90,09%** · STOP (lớp 14) precision 0,98 / recall 1,00.
Số lần chạy trong `runs.csv`: **23** (mọi dòng đều có dự đoán, kể cả `final`). `submission/model.pt`, `submission/config.json`
và `submission/predictions.csv` (12 630 dự đoán trên `test_images.npz` từ release `day16-test-images`) đã được tạo.

## 1. Vì sao bản khởi điểm (A) học kém?

- **Loss bước 0 = 3,76 ≈ ln 43**: khởi tạo/lớp cuối/hàm loss đúng; loại trừ lỗi scale khởi tạo và sai nhãn ngay từ đầu.
- **Overfit một batch 16 ảnh**: A chỉ xuống 3,78 → **1,93** sau 200 bước (không thuộc được), còn `normalize=True` xuống
  3,88 → **0,0176**. Loại trừ lỗi code huấn luyện/backprop; lỗi nằm ở thang đo đầu vào.
- **`feature_stats`**: HOG mean cột 0,019…0,318 / std 0,047…0,205; màu mean 0,267…0,390 / std 0,186…0,275. Đặc trưng
  không có mean 0, std 1 → gradient nhỏ, `lr = 0,01` gần như không đủ.
- **A**: train 50,8% / val 45,6%, gap 5,3, gradient ổn (0,832) → underfit, 2 106/3 870 ảnh sai. Cặp nhầm chủ yếu cùng nhóm
 biển giới hạn tốc độ tròn (5→2: 105; 9→10: 97; 1→2: 86; 7→2: 84), không phải ảnh tối.
- **B (chỉ bật normalize)**: train 97,4% / val **89,5%** → xác nhận nguyên nhân là thang đo input.

## 2. Bảng thí nghiệm (mỗi lần chỉ đổi một thứ)

| Mã | Lượt tham chiếu | Tham số thay đổi | Dự đoán val (%) | Kết quả val (%) | Hiện tượng | Vì sao |
|---|---|---|---|---|---|---|
| A | Khởi điểm | — | 45,0 | 45,58 | underfit | input chưa chuẩn hoá, SGD không momentum |
| B | A | `normalize=True` | 89,0 | 89,48 | ổn | input mean 0/std 1 → học nhanh hơn hẳn |
| C | B | `momentum=0.9` | 91,0 | 91,37 | overfit nhẹ | loss dốc/mượt hơn, vượt ngưỡng nộp |
| D | C | `lr=0.03` | 92,0 | 91,86 | overfit nhẹ | vẫn trong vùng lr tốt, nhỉnh hơn C |
| D-lo | C | `lr=0.001` | 65,0 | 89,59 | ổn | lr nhỏ nhưng chuẩn hoá + momentum vẫn học được |
| D-hi | C | `lr=0.1` | 55,0 | 80,34 | dao động (gần phân kỳ) | gradient max 5,77 (gấp ~3 lần mức thường) |
| D-ext | C | `lr=0.3` | 6,0 | 56,15 | **phân kỳ** | loss NaN, gradient 2,97×10¹⁸; val không phản ánh hỏng |
| E | C | `optimizer=adam` | 85,0 | 88,11 | overfit | giữ lr 0,01 của SGD → quá lớn với Adam |
| E-lr | E | `lr=0.001` | 92,0 | 91,60 | overfit nhẹ | lr riêng cho Adam → hồi phục |
| F | C | `batch_size=512` | 90,5 | 91,32 | overfit nhẹ | ít bước hơn, gradient mượt hơn |
| F-lr | F | `lr=0.03` | 91,5 | 91,52 | overfit nhẹ | tăng lr để bù ít bước cập nhật |
| G | C | `hidden=(512,256)` | 92,5 | 91,42 | overfit nhẹ | mạng rộng hơn nhưng val chỉ nhỉnh |
| H | G | `epochs=30` | 92,0 | 91,47 | overfit | train 100%, val đi ngang dù thêm 20 epoch, gap 8,5 |
| M | C | `hidden=(256,)*6` | 80,0 | 83,54 | overfit | quá sâu, gap 15,3 |
| M-sigmoid | M | `activation=sigmoid` | 5,4 | 4,65 | không học | gradient lớp đầu/lớp cuối 6,16×10⁻⁵ |
| M-tanh | M | `activation=tanh` | 65,0 | 86,05 | overfit | đỡ biến mất hơn sigmoid, vẫn thua C |
| I | C | `dropout=0.4` | 91,5 | 91,60 | overfit nhẹ | regularisation nhẹ |
| J | C | `weight_decay=5e-4` | 91,5 | 91,32 | overfit nhẹ | weight nhỏ hơn, gap ~8,7 |
| K | C | `scheduler=cosine` | 92,0 | 91,45 | overfit nhẹ | lr giảm dần, val ổn định |
| L | C | `input_noise=0.1` | 89,5 | 91,68 | overfit nhẹ | nhiễu giúp tổng quát hoá, val cao nhất trong nhóm C |
| X | H | `dropout=0.4` | 93,0 | **92,20** | overfit nhẹ | mạng rộng 30 epoch + dropout → val tốt nhất |
| X2 | X | `weight_decay=5e-4` | 93,5 | 92,17 | overfit nhẹ | thêm weight decay, val gần như giữ nguyên |
| final | X2 | chạy lại, `seed_offset=0` | 93,0 | **92,17** | overfit nhẹ | tái lập được từ config + seed |

*Quy ước:* "overfit nhẹ" = train ≈ 100% nhưng val dừng quanh 91–92% (gap ≈ 8–9 điểm, val không giảm);
"overfit" = gap lớn hơn hoặc thêm epoch/capacity mà val không tăng.

Đoán đúng trong ±2 điểm: **16/23** lần (biểu đồ ở ô "Bạn đoán giỏi đến đâu?"). Sai lệch trung bình **+5,5 điểm**
(sai số tuyệt đối trung bình 6,0 điểm) → tôi đoán thấp hơn thực tế; bất ngờ nhất là D-ext vì val 56,1% dù mô hình đã phân kỳ.

### 2b. Ba hình đã chọn để trình chiếu

1. **Underfit — A**: `L.viz.report(rA)`, train 50,8 / val 45,6, loss bước 0 đúng ln 43 → sửa bằng normalize + momentum.
2. **Overfit — M**: `L.viz.report(rM)`, train 98,9 / val 83,5, gap 15,3 → sửa bằng dropout + weight decay.
3. **Phân kỳ — D-ext**: `L.viz.curves(rD_ext)` + `L.viz.gradients(rD_ext)`, gradient 10¹⁸ → giảm lr 10 lần.

## 3. Cấu hình cuối

`hidden=(512,256)`, `activation=relu`, `optimizer=sgd`, `lr=0,01`, `momentum=0,9`, `batch_size=128`, `epochs=30`,
`dropout=0,4`, `weight_decay=5e-4`, `normalize=True`, không scheduler/noise/label smoothing, `seed_offset=0`.

- `normalize` + `momentum`: từ B/C, hai thay đổi lớn nhất đưa val 45,6% → 91,4%.
- `hidden=(512,256)`, `epochs=30`: từ H, train đạt 100%, val 91,5% (đủ capacity, val đã bão hoà).
- `dropout=0,4` + `weight_decay=5e-4`: từ X/X2, kéo val lên 92,2% dù train vẫn 100%.
- 3 lần tốt nhất: **X 92,20 · X2 92,17 · final 92,17**. 3 lần tệ nhất: **M-sigmoid 4,65 · D-ext 56,15 (phân kỳ) ·
  D-hi 80,34**.

## 4. Điều tôi KHÔNG chắc

- Xổ số seed (ô tương ứng trong notebook) cho thấy cùng cấu hình dao động vài phần mười điểm; X và X2 chênh 0,03 điểm là
  **không đủ để kết luận** cái nào tốt hơn thật sự.
- val chỉ là 3 870 ảnh của GTSRB; test do coach giữ có thể khác. Macro-F1 90,09% thua accuracy 92,17% → lớp hiếm yếu hơn.
- Chưa thử AdamW riêng, OneCycle, label smoothing, mix-up, hay early stopping đúng nghĩa; chưa tối ưu từng cặp biển dễ nhầm.

## 5. Nếu có thêm 30 phút, tôi sẽ thử gì và dự đoán kết quả

1. Giữ X2, thêm `label_smoothing=0,1`: dự đoán val ~92,3%, macro-F1 tăng nhờ giảm tự tin quá mức.
2. Giữ X2, thử `scheduler="onecycle"` với `lr=0,02`: dự đoán ~92,2–92,5%, hội tụ nhanh hơn mà không overfit thêm.
3. Thêm `epochs=45` + `dropout=0,5` để đẩy recall của lớp 40 (Roundabout mandatory): dự đoán macro-F1 cải thiện ~1 điểm,
   accuracy thay đổi ít vì lớp này chỉ chiếm 0,8% val.
