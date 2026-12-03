# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (YOLO26 nano, trọng số COCO), dùng chung cho baseline và mọi vòng. Cấu hình train giữ nguyên: 50 epoch, `imgsz=640`, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test từ các đoạn R04, R05, R06, tổng 109 box: `car` 92, `truck` 6, `pedestrian` 11.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Tôi dùng `al.py init --seed 42` và giữ nguyên danh sách. Công cụ lấy lần lượt một ảnh từ mỗi đoạn ghi, nên 20 ảnh trải đều cả 7 đoạn của pool (R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 có 2 ảnh). Hai ảnh trong cùng đoạn cách nhau ít nhất 3 giây. Tôi muốn tập train đầu tiên có nhiều bối cảnh khác nhau (đường phố, bãi đỗ, ngược sáng, bóng râm) thay vì nhiều khung hình gần giống nhau. Chọn ngẫu nhiên cũng tạo một mốc khách quan để so với ảnh do model chọn ở các vòng sau. Danh sách có 2 ảnh không có vật nào đạt tiêu chí (d19_039, d19_278). Tôi vẫn giữ hai ảnh này vì chúng dạy model những cảnh không có vật.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có)
  - d19_286 (round2): xe hở có khung sắt bao quanh khoang ngồi và thùng thấp phía sau. Tôi xem đây là pickup có giá nên gán `car`. Xe tương tự ở d19_030 (round1) được xử lý giống vậy.
  - d19_024 (test): xe van trắng có giá nóc ở mép trái. Ảnh mờ, không xác định chắc thân xe có kính bên hay không, nên tôi giữ `car` theo quy tắc "không rõ → `car`".
  - d19_037 (test): pickup thùng thấp có khung giá sắt và đang kéo rơ-moóc. Tôi gán `car`, box chỉ ôm pickup, không gán rơ-moóc.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.555 | 0.806 | 0.725 | 0.763 | 0.799 | 0.281 | 0.584 |
| round0 | 20 | 0.695 | 0.830 | 0.807 | 0.819 | 0.880 | 0.453 | 0.754 |
| round1 | 35 | 0.765 | 0.872 | 0.872 | 0.872 | 0.918 | 0.533 | 0.842 |
| round2 | 50 | 0.771 | 0.825 | 0.862 | 0.843 | 0.907 | 0.570 | 0.836 |

TP / FP / FN theo lớp (từ `metrics.json`):

| Model | car TP/FP/FN | truck TP/FP/FN | pedestrian TP/FP/FN |
|---|---|---|---|
| baseline | 69 / 6 / 23 | 4 / 11 / 2 | 6 / 2 / 5 |
| round0 | 79 / 9 / 13 | 4 / 8 / 2 | 5 / 1 / 6 |
| round1 | 83 / 9 / 9 | 4 / 4 / 2 | 8 / 1 / 3 |
| round2 | 82 / 16 / 10 | 4 / 2 / 2 | 8 / 2 / 3 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 57 / 7 / 2 / 10 / 9 | **d19_089** (độ bất định 0,933; 9 box conf ≥ 0,05): ảnh ngược sáng rất mạnh, mặt đường bị chói trắng, các xe đều nhỏ và xa nên đường viền xe mờ. **d19_030** (0,923; 9 box): giữa ảnh có một xe hở khung sắt nhìn từ phía sau, hình dạng không giống car hay truck điển hình. Cạnh đó là pickup trắng và vài xe nhỏ bị che một phần. |
| round2 | 15 / 15 | 49 / 8 / 0 / 5 / 2 | **d19_153** (0,792; 10 box): cụm xe đỗ nhỏ, xa và chồng lên nhau ở mép phải, khó tách từng xe. **d19_286** (0,760; 5 box): lại là kiểu xe hở khung sắt như d19_030. Model vẫn chưa chắc vì tập train chỉ có rất ít ví dụ loại xe này. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Sau 50 ảnh, mAP50 tăng từ 0,555 lên 0,771 (+0,216). AP50 tăng ở cả ba lớp: `car` từ 0,799 lên 0,907, `truck` từ 0,281 lên 0,570, `pedestrian` từ 0,584 lên 0,836. Recall tăng từ 0,725 lên 0,862, chủ yếu vì `car` bỏ sót ít hơn (FN từ 23 xuống 10). Phần lớn mức tăng đến từ 20 ảnh đầu (+0,140) và vòng 1 (+0,070). Vòng 2 chỉ thêm +0,006, nhỏ hơn mức dao động có thể có của một bộ test 30 ảnh.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `truck` tăng nhiều nhất (+0,289 AP50) nhưng vẫn là lớp kém nhất. Phần tăng gần như hoàn toàn đến từ việc giảm nhận nhầm: FP từ 11 xuống 2, còn TP và FN giữ nguyên 4 và 2 qua cả bốn lần đo. Giả thuyết của tôi: COCO định nghĩa "truck" rộng hơn guideline (thường gồm cả pickup và van), nên baseline gọi nhiều pickup là truck. Sau khi train, đầu phân loại học được quy ước "pickup thùng thấp → `car`" nên bớt nhận nhầm. Tuy vậy, tập train chỉ có 17 box `truck` (7 + 7 + 3), nên model chưa học đủ để tìm thêm 2 truck còn sót. `car` tốt nhất (0,907) vì có nhiều dữ liệu nhất, cả ở train lẫn test.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - *Bỏ sót:* **d19_272**, `truck` [57–126, 129–182]. Model round2 dự đoán `car` (conf 0,66) đúng vị trí đó, nên đây là lỗi sai lớp, tính thành một FN của truck. Xe nhìn từ phía sau và bị một xe con phía trước che phần dưới, chỉ thấy phần thùng cao. Giả thuyết: từ phía sau, phần đuôi xe tải nhỏ giống đuôi van hoặc SUV, và tập train có quá ít truck nhìn từ phía sau để model phân biệt.
  - *Nhận nhầm:* **d19_253**, `pedestrian` (conf 0,56) ở [440–466, 123–182], mép phải ảnh, không có nhãn test. Đây là một người **đang đạp xe đạp** cạnh cột biển báo. Guideline không gán người đang đạp xe, nhưng COCO gộp mọi người vào lớp "person". Giả thuyết: model thừa hưởng khái niệm "person" của COCO, và tập train có quá ít ví dụ người đạp xe không được gán để model học cách bỏ qua.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? 20 ảnh vòng 0 được chọn ngẫu nhiên, trung bình 2,9 box mỗi ảnh, và có 2 ảnh không có vật nào. Ảnh model chọn đông vật hơn: vòng 1 trung bình 5,1 box mỗi ảnh, vòng 2 là 4,1. Không ảnh nào trống. Đó thường là cảnh khó: ngược sáng (d19_089), xe đỗ chồng nhau ở xa (d19_153), loại xe lạ (d19_030, d19_286). Pre-label vòng 1 cần sửa nhiều (thêm 10, xóa 9, đổi lớp 2), cho thấy model đúng là đang yếu ở các ảnh này. Đến vòng 2, số sửa giảm còn thêm 5, xóa 2, không đổi lớp, nghĩa là pre-label đã đáng tin hơn sau khi train trên 35 ảnh.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test chỉ có 6 `truck` và 11 `pedestrian`. Chỉ cần đúng hay sai thêm một box, recall của truck đổi khoảng 0,17 và của pedestrian khoảng 0,09. Vì vậy chênh lệch AP50 của hai lớp này giữa các vòng không đủ tin cậy. Ở vòng 2, mAP50 tăng 0,006 nhưng precision giảm từ 0,872 xuống 0,825 (FP của `car` tăng từ 9 lên 16). Tôi không kết luận được vòng 2 tốt hơn hay kém hơn vòng 1. Ba đoạn R04 đến R06 cũng không đại diện cho mọi điều kiện ánh sáng và loại đường. Mỗi vòng chỉ train một lần với một seed, nên tôi không đo được dao động do ngẫu nhiên khi train. Ngoài ra, nhãn test có lỗi tôi phát hiện sau khi chốt: ở d19_266, một người có hai box (một box toàn thân và một box chỉ phần đầu, [325, 132–150]). Box thừa luôn bị tính là một FN của `pedestrian`. Tôi giữ nguyên test theo quy tắc, nhưng recall của `pedestrian` bị thấp hơn thực tế một box.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở round2 vì rubric yêu cầu đến vòng 2 và mức tăng mAP50 ở vòng 2 đã rất nhỏ (+0,006). Model đã chọn sẵn 15 ảnh cho round3 (`selections/round3.txt`). Nếu có thêm hai giờ, tôi sẽ: (1) gán round3 để xem đường cong học có đi ngang thật không; (2) train lại round1 và round2 với vài seed khác nhau để biết chênh lệch 0,006 có nằm trong mức dao động không; (3) bổ sung có chủ đích ảnh pool có `truck` nhìn từ phía sau và người đạp xe, vì đây là hai lỗi tôi thấy trên test; (4) xem các FP mới của `car` ở vòng 2 (ví dụ d19_070, d19_115) để biết đó là lỗi model hay là xe tôi đã bỏ khi gán test.
