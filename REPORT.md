# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202604064
Link fork GitHub: https://github.com/letuananhcntt05-star/K5-L2B-DAY18-LeTuanAnh-2A202604064-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân Windows 11, GPU NVIDIA GeForce RTX 4050 Laptop 6 GB (CUDA, torch 2.11 + ultralytics 8.4.214)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 105 | 29 | 126 | 1 | 7 | 16 |
| real_train (30 ảnh) | 144 | 14 | 148 | 0 | 10 | 29 |
Lỗi hay gặp nhất của YOLO26x có bốn loại. Thứ nhất, người đang đi xe đạp bị gán `person`: r014, r018, r025, r029, r031, r033 và r034 (thấy rõ mũ bảo hiểm, bánh xe và dáng cúi người), nên tôi xóa theo quy tắc. Thứ hai, nắp capô xe của chính mình ở đáy ảnh (y khoảng 268–300) bị gán `car`: r019 và r030 trong tập test, và gần như mọi ảnh train từ r045 đến r069 (29 box bị xóa ở tập train chủ yếu là lỗi này). Thứ ba, vật không phải xe bị gán `car`: biển chữ "Google" và bức tường trắng ở r029 (3 box), tấm biển xanh ở r031, và người mặc áo trắng bị gán nhầm thành `car` ở r030 (đây là box "chỉnh" duy nhất: đổi lớp sang `person`). Thứ tư, box trùng trên cùng một xe (r028, r032) và vật bị bỏ sót: người đứng sau xe ở r011 và r015, người đứng ở r026, xe khuất ở r012, r021, xe tải trắng sau bụi cây ở r053, xe đậu ở r056, r059, r064, hai người đi bộ ở r058 và một người ở r068.

Trường hợp khó nhất là r029 và r021: có người đứng trên vỉa hè, đang giữ xe đạp nhưng chân chạm đất. Tôi coi người ở r029 là người đi xe (đứng giữa hai bánh, tư thế sẵn sàng đạp) nên xóa, còn người ở r021 nằm trong bóng tối và quá mờ để chắc là người nên tôi không thêm. Ở r058 mặt người bị che bằng ô xám ẩn danh rất lớn, nên tôi chỉ vẽ box theo phần thân và chân nhìn thấy. Ở r077 box gán sẵn của xe phía trước chiếc Prius phủ cả phần bị che, nên tôi thu box lại chỉ còn phần nhìn thấy bên phải. Ngoài ra ảnh train thật có trời xanh và màu bão hòa hơn ảnh test (test xám và âm u hơn), và tập train chỉ có 14 person so với 29 ở test. Hai quan sát này định hướng các thử nghiệm ở mục 3.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 70.7

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 42.5 | 65.9 | 19.1 | 78.8 |
| synth_only | 28.5 | 43.8 | 13.2 | 99.2 |

Model chỉ train bằng 448 ảnh mô phỏng gần như hoàn hảo trên ảnh mô phỏng (99,2) nhưng chỉ đạt 28,5 trên ảnh thật, nên gap là 99,2 − 28,5 = 70,7 điểm. Recall trên ảnh thật chỉ còn 24,6%. Trong `results/synth_only_misses.jpg`, ảnh r028 (bãi đỗ xe) gần như toàn khung đỏ: hơn chục xe đậu sát nhau, che nhau một phần, và chiếc bán tải trắng ở gần bị cắt ở mép phải đều bị bỏ sót. Ở r015, dãy xe đậu bên phải cùng ba người đi bộ nhỏ trong bóng râm bên trái cũng bị bỏ sót. Khác biệt chính là ảnh CARLA thường chỉ có 0–2 xe tách rời trên mặt đường sạch, ánh sáng đồng đều, và người mẫu 3D có màu rực. Ảnh thật thì có xe đậu san sát, che khuất nhau, ngược sáng, bóng cây loang lổ và người mặc đồ tối. Một nửa số ảnh mô phỏng còn là ban đêm, mưa hoặc sương mù, trong khi ảnh thật đều là ban ngày trời khô. Ngoài ra 217/448 ảnh synthetic không có ô tô nào và phần lớn là một chiếc xe buýt to chắn ngang khung kèm một người; xe buýt đúng là không được gán nhãn, nhưng vì vậy model ít thấy ô tô.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mọi lượt dùng seed 0, `iterations` 400, `freeze` 10 trừ khi ghi khác. Tôi không sửa `scripts/augment.py`. AP50 dưới đây là AP50 trên 24 ảnh test_real (real_only = 42,5).

**Trộn synthetic.** `thu1` thêm 200 ảnh synthetic chọn ngẫu nhiên: 50,4 (+7,9), person tăng từ 19,1 lên 30,7. Như vậy synthetic chủ yếu bù cho việc ảnh thật có quá ít person. `thu2` giảm xuống 100 ảnh: 49,2, gần như bằng thu1, nên ở giai đoạn này số lượng 100 hay 200 chưa quan trọng. `thu3` chỉ bật `fliplr` 0.5 trên thu2: 48,2, không tăng (chênh 1 điểm nằm trong mức nhiễu seed). Trong `thu3_batch.jpg`, ảnh train-s-01-0030 và train-s-01-0056 đã bị lật (chữ "CARLA" ngược) mà box người vẫn khớp, nên lật ngang không làm sai nhãn, chỉ là một mình nó không đủ. Cũng trong batch đó, 6/8 ảnh là cảnh xe buýt chắn ngang khung chỉ có một người, nên lượt sau tôi lọc dữ liệu. `thu4` lọc `min_car: 1` (còn 231 ảnh, lấy 200) để bỏ cảnh xe buýt: 51,5, tăng nhẹ so với thu1 (car 70,4, person 32,5). Giữ bộ lọc này vì nó hợp lý về dữ liệu: ảnh xe buýt không dạy được gì về ô tô, và có ảnh như train-s-03-0028 có ô tô đỏ ở góc không được gán nhãn.

**Augmentation đơn giản.** `thu5` bật trên thu4 các phép `hsv_h` 0.015, `hsv_s` 0.5, `hsv_v` 0.4, `translate` 0.1, `scale` 0.3, `fliplr` 0.5. Giả thuyết là ảnh train thật bão hòa hơn ảnh test, nên đổi màu sẽ giúp model bớt phụ thuộc màu. Kết quả 59,7 (+17,2), person nhảy từ 32,5 lên 51,6. Đây là bước có ích nhất ở imgsz 480. Trong `thu5_batch.jpg` ảnh bị thu nhỏ hoặc dịch (viền xám), người và xe vẫn nhận ra được, và box vẫn bám đúng vật.

**Augmentation nâng cao.** Ba lượt, mỗi lượt thêm một phép vào thu5. `thu6` thêm `mosaic` 1.0: 54,4 (−5,3). Trong `thu6_batch.jpg` bốn ảnh ghép lại khiến người vốn đã nhỏ còn nhỏ hơn, và phần lớn ô ghép là cảnh sương mù xám, nên tôi bỏ mosaic. `thu7` tạo 2 bản sao mỗi ảnh thật (60 ảnh) có dán 1–2 ô tô và 0–3 người cắt từ simulator: 59,9, bằng thu5, car tăng lên 74,9 nhưng person giảm còn 44,8. Trong `thu7_augmented.jpg` người dán vào r045 và r055 đứng đúng phối cảnh, nhưng ô tô dán vào r065 nhạt màu và lơ lửng ở lề đường, nhìn rõ là đồ dán. `thu8` tạo bản sao các ảnh synthetic đổi màu bằng `style: hist` theo ảnh train thật: 51,3 (−8,4). `thu8_augmented.jpg` cho thấy lý do: ảnh tham chiếu quá xanh và bão hòa nên bản sao bị cháy trời, mặt đường vàng xanh, nhòe như poster, xa cả ảnh test, nên tôi bỏ hướng này.

**Cấu hình train.** Mỗi lượt đổi một mục so với thu5. `thu9` tăng `iterations` lên 1200: 57,1, không tăng, có lẽ model bắt đầu khớp quá sát 30 ảnh thật. `thu10` tăng `imgsz` lên 640: 64,7 (+5,0 so với thu5), car lên 78,1, vì vật nhỏ ở xa được phóng to. `thu11` đặt `freeze` 0: 40,2, tệ hơn cả real_only (person 15,4), vì train cả backbone với ít ảnh thật làm hỏng đặc trưng đã học sẵn. `thu12` lặp ảnh thật 3 lần (`real: 3`): 61,7 (+2,0).

**Kết hợp.** `thu13` = imgsz 640 + real 3 (200 synthetic có xe): 66,2. `thu14` thêm dán vật thể vào thu13: 65,2, car tăng (80,7) nhưng person giảm (49,7) giống thu7, nên tôi bỏ dán vật. `thu15` là thu13 với 100 ảnh synthetic (`min_car: 1`, chọn theo seed): 69,8. `thu16` lọc thêm `night: 0` (chỉ ảnh ban ngày, 100/116 ảnh): 67,2. Để không chọn nhầm theo nhiễu, tôi chạy lại thu13, thu15, thu16 và real_only với seed 1 và 2 (các file `*_seed1`, `*_seed2` có cùng cấu hình). Trung bình 3 seed: real_only 44,9 (42,5/43,5/48,6), thu13 67,3, thu15 68,8, thu16 68,5. Mức dao động theo seed khoảng ±3 điểm, nên thu15 và thu16 coi như ngang nhau. Tôi chọn thu15 vì trung bình cao nhất và dùng ít bộ lọc hơn.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 42.5 | 65.9 | 19.1 | 55.2 | 69.2 | 78.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 28.5 | 43.8 | 13.2 | 24.6 | 75.0 | 99.2 |
| thu15 | 90+100+0 | 400 | 640 | 10 | 69.8 | 80.8 | 58.7 | 68.7 | 74.8 | 100.0 |
| thu16_seed2 | 90+100+0 | 400 | 640 | 10 | 69.4 | 79.3 | 59.5 | 65.7 | 75.9 | 100.0 |
| thu16_seed1 | 90+100+0 | 400 | 640 | 10 | 68.8 | 80.4 | 57.1 | 66.4 | 74.8 | 100.0 |
| thu15_seed1 | 90+100+0 | 400 | 640 | 10 | 68.4 | 78.6 | 58.3 | 66.4 | 76.7 | 100.0 |
| thu13_seed1 | 90+200+0 | 400 | 640 | 10 | 68.1 | 76.6 | 59.6 | 64.9 | 79.1 | 99.9 |
| thu15_seed2 | 90+100+0 | 400 | 640 | 10 | 68.1 | 80.6 | 55.6 | 69.4 | 75.0 | 99.9 |
| thu13_seed2 | 90+200+0 | 400 | 640 | 10 | 67.5 | 74.2 | 60.9 | 61.9 | 80.6 | 99.8 |
| thu16 | 90+100+0 | 400 | 640 | 10 | 67.2 | 80.0 | 54.3 | 67.2 | 78.3 | 100.0 |
| thu13 | 90+200+0 | 400 | 640 | 10 | 66.2 | 76.9 | 55.5 | 64.9 | 74.4 | 100.0 |
| thu14 | 90+200+60 | 400 | 640 | 10 | 65.2 | 80.7 | 49.7 | 67.2 | 74.4 | 99.9 |
| thu10 | 30+200+0 | 400 | 640 | 10 | 64.7 | 78.1 | 51.2 | 61.9 | 79.0 | 99.9 |
| thu12 | 90+200+0 | 400 | 480 | 10 | 61.7 | 71.0 | 52.4 | 56.0 | 74.3 | 100.0 |
| thu7 | 30+200+60 | 400 | 480 | 10 | 59.9 | 74.9 | 44.8 | 59.0 | 74.5 | 100.0 |
| thu5 | 30+200+0 | 400 | 480 | 10 | 59.7 | 67.8 | 51.6 | 54.5 | 73.7 | 99.8 |
| thu9 | 30+200+0 | 1200 | 480 | 10 | 57.1 | 69.5 | 44.8 | 61.9 | 73.5 | 99.8 |
| thu6 | 30+200+0 | 400 | 480 | 10 | 54.4 | 68.1 | 40.8 | 52.2 | 82.4 | 99.8 |
| thu4 | 30+200+0 | 400 | 480 | 10 | 51.5 | 70.4 | 32.5 | 50.0 | 72.8 | 99.8 |
| thu8 | 30+200+200 | 400 | 480 | 10 | 51.3 | 64.3 | 38.3 | 53.0 | 77.2 | 99.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 50.4 | 70.1 | 30.7 | 53.0 | 78.0 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 49.2 | 65.8 | 32.7 | 50.7 | 79.1 | 100.0 |
| real_only_seed2 | 30+0+0 | 400 | 480 | 10 | 48.6 | 65.5 | 31.7 | 52.2 | 69.3 | 82.2 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 48.2 | 66.2 | 30.2 | 56.0 | 70.1 | 99.8 |
| real_only_seed1 | 30+0+0 | 400 | 480 | 10 | 43.5 | 62.6 | 24.3 | 51.5 | 71.9 | 77.2 |
| thu11 | 30+200+0 | 400 | 480 | 0 | 40.2 | 64.9 | 15.4 | 40.3 | 73.0 | 96.2 |

Cấu hình đã chọn: **thu15** (`experiments/thu15.json`). Cấu hình này dùng 30 ảnh thật lặp 3 lần cộng 100 ảnh synthetic có ít nhất một ô tô, augmentation đơn giản lúc train (HSV, dịch, thu phóng, lật ngang), không mosaic, không ảnh offline, imgsz 640, freeze 10 và 400 bước. AP50 trên 24 ảnh thật là 69,8, hơn real_only 27,3 điểm (42,5 → 69,8). Car tăng từ 65,9 lên 80,8, person từ 19,1 lên 58,7 và recall từ 55,2% lên 68,7%. Theo trung bình ba seed, mức cải thiện là 68,8 − 44,9 = 23,9 điểm. Đó là con số tôi tin hơn, vì riêng real_only đã dao động từ 42,5 đến 48,6 khi đổi seed.

Kết luận theo số liệu: ba yếu tố đóng góp nhiều nhất là augmentation màu và hình học (+8,2 từ thu4 lên thu5), imgsz 640 (+5,0) và tăng tỉ trọng ảnh thật (+2,0). Synthetic chủ yếu bù cho lớp person; nên lọc bỏ cảnh xe buýt không có ô tô. Các phép nâng cao (mosaic, dán vật thể, đổi phong cách) không giúp trong bối cảnh này, vì vật vốn đã nhỏ, vật dán còn trông giả, và ảnh tham chiếu màu lệch so với ảnh test.

Giới hạn: tôi đã thử khoảng 20 lượt và chọn cấu hình theo chính 24 ảnh test_real (105 car, 29 person). Vì vậy 69,8 là ước lượng lạc quan: một phần chênh lệch giữa các cấu hình gần nhau (thu13, thu15, thu16 chênh dưới 2 điểm) có thể chỉ do nhiễu seed hoặc do cách chọn ảnh, và cấu hình được chọn có thể khớp với đặc điểm riêng của 24 ảnh này. Chỉ 29 person nên mỗi người phát hiện thêm hay bỏ sót làm AP50 person đổi vài điểm. Nhãn test do chính tôi rà, nên các ca khó (người dắt xe đạp, xe khuất) cũng ảnh hưởng tới điểm. Kết quả thật sự cần được kiểm trên tập chấm riêng của Coach. Tôi kỳ vọng mức tăng ở đó nhỏ hơn, nhưng vẫn dương vì ba yếu tố chính đều ổn định qua ba seed.
