# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO). Cả ba vòng đều bắt đầu từ weight này và dùng 50 epoch, `imgsz=640`, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh với 94 box, gồm 80 `car`, 6 `truck` và 8 `pedestrian`. Bộ test đã được chốt trước khi train và được dùng cho cả bốn lượt đo.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Tôi dùng `al.py init --seed 42` để lấy 20 ảnh từ 7 đoạn ghi, mỗi đoạn có 2–3 ảnh. Hai ảnh thuộc cùng một đoạn ghi cách nhau ít nhất 3 giây. Cách này giúp tập train ban đầu có nhiều bối cảnh hơn và giảm số ảnh liên tiếp quá giống nhau.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) `N/A` vì tôi áp dụng quy ước trong guideline cho cả bộ test và các vòng train. Ví dụ, ở `d19_124.jpg`, tôi giữ một box `car` cho chiếc pickup thùng thấp.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.636 | 0.765 | 0.798 | 0.781 | 0.886 | 0.286 | 0.736 |
| round0 | 20 | 0.558 | 0.782 | 0.840 | 0.810 | 0.939 | 0.339 | 0.396 |
| round1 | 35 | 0.657 | 0.822 | 0.883 | 0.851 | 0.938 | 0.440 | 0.594 |
| round2 | 50 | 0.637 | 0.810 | 0.862 | 0.835 | 0.941 | 0.333 | 0.639 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 45 / 10 / 7 / 8 / 11 | `d19_086.jpg` có điểm bất định 0,9507. Model gợi ý cả `car` lẫn `truck` ở cùng vị trí trong dãy xe bên trái. Các vật ở sát nhau và vùng sáng tối chênh lệch có thể làm model khó xác định ranh giới và lớp. |
| round2 | 15/15 | 27 / 2 / 1 / 10 / 8 | `d19_124.jpg` có điểm bất định 0,8672. Hai box `car` và `truck` cho chiếc pickup chồng nhau khoảng 97%. Kiểu dáng pickup có thể khiến model phân vân giữa hai lớp. Tôi giữ lại một box `car` và chỉnh cạnh cho sát xe. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) mAP50 lần lượt là 63,59% ở baseline, 55,76% ở vòng 0, 65,74% ở vòng 1 và 63,75% ở vòng 2. So với baseline, AP50 ở vòng 2 của `car` tăng từ 88,56% lên 94,05%, `truck` tăng từ 28,62% lên 33,33%, còn `pedestrian` giảm từ 73,57% xuống 63,86%. Vòng 1 có mAP50 cao nhất. Sang vòng 2, AP50 của `truck` giảm từ 44,05% xuống 33,33%, trong khi `pedestrian` tăng từ 59,35% lên 63,86%.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? So với baseline, `car` tăng nhiều nhất ở vòng 2, khoảng 5,49 điểm phần trăm. `truck` có AP50 thấp nhất ở vòng cuối. Tập train có 17 box `truck` so với 125 box `car`, và mẫu xe bán tải gắn thùng chuyên dụng trong `d19_070.jpg` cho thấy model có thể nhầm `truck` với `car`. Bộ test chỉ có 6 box `truck`, nên kết quả của lớp này nhạy với từng dự đoán.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Ở `d19_042.jpg`, model vòng 2 bỏ sót người đi bộ bên phải đường tại ngưỡng tin cậy 0,25. Người ở xa, hẹp trong ảnh và nằm trong vùng bóng cây nên có thể khó tách khỏi nền. Ở `d19_070.jpg`, model nhận nhầm xe `truck` thành `car` với độ tin cậy 0,6404. Box dự đoán có IoU khoảng 0,92 với box test. Đầu xe giống pickup và phần thùng chuyên dụng nằm sát mép phải ảnh, có thể làm model nhầm.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 chia đều ảnh theo đoạn ghi. Vòng 1 và 2 ưu tiên ảnh có điểm bất định cao sau khi lọc ảnh gần trùng, nên ảnh có thể tập trung vào một số đoạn. Ví dụ, 6/15 ảnh vòng 1 đến từ đoạn `R07`. Các ảnh như `d19_086.jpg` và `d19_124.jpg` cho thấy việc xem lại ảnh bất định giúp tìm ra box sai lớp, box trùng và vật bị sót. mAP50 giảm ở vòng 2 cho thấy hiệu quả cần được theo dõi theo từng lớp và từng vòng.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Các ảnh cùng đoạn ghi có thể giống nhau về góc nhìn, ánh sáng và bối cảnh, nên kết quả chủ yếu phản ánh ba đoạn đó. Với 6 box `truck` và 8 box `pedestrian`, vài dự đoán đúng hoặc sai có thể làm điểm theo lớp thay đổi đáng kể. Cần thêm dữ liệu từ các đoạn ghi và điều kiện khác để đánh giá khả năng tổng quát.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng sau vòng 2 vì đã hoàn thành các vòng bắt buộc và đã train trên tổng cộng 50 ảnh. Nếu có thêm hai giờ, tôi sẽ duyệt các ảnh model đã chọn cho vòng 3, chú ý rà xe tải và người đi bộ, rồi train lại với cùng cấu hình. Tôi sẽ giữ nguyên bộ test và so sánh AP50 từng lớp sau vòng 3.
