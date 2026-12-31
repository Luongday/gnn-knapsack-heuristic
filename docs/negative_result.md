# Báo cáo kết quả âm: GNN/RL không vượt được heuristic tham lam trên 0/1 Knapsack

*Phụ lục A của [báo cáo chính](bao_cao.md).*

*Ngày: 2026-10-23, kiểm toán lại số liệu 2026-12-31 · Nhánh: `dev` · Phần cứng: RTX 5060 Laptop 8 GB, WSL2 4 CPU*

> **Hiệu chỉnh 2026-12-31.** Đối chiếu lại từng số với kết quả đã lưu:
> năm nhận định của bản đầu sai và đã được sửa. Các bảng ratio giữ nguyên, cột thời gian được đo lại:
>
> - "DQN tốt nhất" là mạng **chưa huấn luyện**: `dqn_best.pt` trùng từng bit với trọng số khởi tạo
>   ngẫu nhiên. Nó trùng Greedy vì item được sắp sẵn theo v/w, không phải vì học được (§4).
> - B&B trên Pisinger **không** tối ưu ở mọi instance: 68/200 chạm giới hạn 2 triệu node (§5).
> - "Mọi mô hình hội tụ về Greedy" quá mạnh: S2V-DQN kém xa Greedy, REINFORCE hơn Greedy ở n nhỏ (§3).
> - Khi mô hình khác Greedy, nó không phải lúc nào cũng tệ hơn; nay có thắng/thua từng instance (§3).
> - "GNN nhanh hơn DP" **sai** ở ba trong bốn tập. DP cũ là vòng lặp Python thuần (59–2246 ms). Bản dùng NumPy cho đúng
>   lời giải cũ trên cả 803 instance trong 0.3–9 ms, còn GNN mất 1.9–7.3 ms (§5).

## Tóm tắt

Chúng tôi huấn luyện một GNN có giám sát và ba phương pháp RL (REINFORCE, DQN,
S2V-DQN) cho bài toán 0/1 knapsack, rồi so sánh với DP, Branch & Bound (B&B),
Greedy theo tỉ lệ v/w và GA. Thí nghiệm dùng hai họ dữ liệu: dữ liệu tương quan yếu
với n từ 10 đến 210 (cross_scale) và Pisinger type 5 "almost strongly correlated"
với n = 100.

Kết luận chính:

1. **Không mô hình học được nào hơn Greedy một cách nhất quán.** Xác suất mà GNN và REINFORCE
   xuất ra có tương quan hạng Spearman 0.78–0.97 với tỉ lệ v/w. Ở n100 và n200 cả hai kém Greedy
   có ý nghĩa thống kê (p ≤ 0.016, chưa hiệu chỉnh). Trên Pisinger chúng thắng 1 và thua 51 trên 200 instance. Huấn luyện DQN
   làm nó *tệ hơn* mạng khởi tạo, và S2V-DQN kém Greedy 5–10%.
2. **Phần cải thiện thật đến từ bước tìm kiếm (DP trên top-m), không đến từ GNN.**
   Xếp hạng item bằng tỉ lệ v/w rồi chạy cùng bước DP cho kết quả gần như bằng
   GNN+DP (trung bình chênh không quá 0.0005, và không mô hình nào hơn có ý nghĩa).
3. **Solver chính xác vừa tối ưu vừa nhanh hơn GNN trên mọi tập đã thử.** Trên cross_scale, B&B chứng minh
   tối ưu cả 603 instance trong 0.2–2.6 ms, so với 1.9–7.3 ms của GNN. Trên Pisinger t5, B&B chỉ chứng minh tối ưu
   132/200 instance với giới hạn 2 triệu node (trung bình 257 ms), nhưng DP giải chính xác cả 200 instance trong
   1.4 ms, so với 4.2 ms của GNN.
4. Chỉ có một trường hợp mô hình học được vượt Greedy khi đứng một mình:
   REINFORCE trên n nhỏ (0.9937 so với 0.9889; 97 thắng, 44 thua, p = 4e-7). Nhưng ratio+DP đạt 0.9993 trong
   0.44 ms, và B&B giải chính xác trong 0.20 ms.

Đây là một kết quả âm hợp lệ. Trên các phân phối và cấu hình đã thử, chúng tôi không tìm thấy
trường hợp nào mà bộ chấm điểm học được có ích hơn v/w kèm một bước tìm kiếm nhỏ.

## 1. Thiết lập

### Dữ liệu

| Bộ | Sinh bằng | Số instance | n | Ghi chú |
|---|---|---|---|---|
| `cross_scale/train_small` | `Generate_Data.py`, seed 0 | 1001 | 10–50 | dùng để train |
| `cross_scale/val_small` | seed 100 | 201 | 10–50 | |
| `cross_scale/test_small` | seed 200 | 201 | 10–50 | |
| `cross_scale/test_n100` | seed 300 | 201 | 90–110 | chỉ test (tổng quát hoá theo kích thước) |
| `cross_scale/test_n200` | seed 400 | 201 | 190–210 | chỉ test |
| `pisinger_t5/{train,val,test}` | `Generate_Hard.py --type 5` | 1000 / 200 / 200 | 100 | almost strongly correlated |

Trong `Generate_Data.py`, trọng số w ~ U{1..1500} và giá trị v = ⌊w · U(0.8, 1.3)⌋.
Đây là phân phối tương quan yếu. Dung lượng C tăng tuyến tính theo chỉ số
instance, từ gần 0 đến gần Σw. Nghiệm tối ưu được tính bằng ILP (PuLP).

Với Pisinger, `genhard` seed theo id instance. Vì vậy chúng tôi sinh một pool
1400 instance bằng một lệnh duy nhất rồi chia theo chỉ số file. Cách này tránh
việc train/val/test bị trùng instance.

### Solver

- **DP**: quy hoạch động O(nC), viết bằng NumPy, cho nghiệm tối ưu và dùng làm mốc (ratio = 1).
- **B&B**: branch & bound với cận LP, viết bằng Python thuần, timeout 5 s, tối đa 2 triệu node. Trên cross_scale mọi instance
  được chứng minh tối ưu. Trên Pisinger, 68/200 chạm giới hạn node sau khoảng 0.6 s (§5).
- **Greedy**: sắp item theo v/w giảm dần, nhét item nào còn vừa.
- **GA**: thuật toán di truyền.
- **GNN**: GNN có giám sát (hidden 256, 4 layer, đồ thị kNN k = 16), giải mã
  greedy theo xác suất.
- **GNN+DP**: DP trên top-m item theo xác suất GNN, sau đó lấp dung lượng còn lại
  theo xác suất (m = 30).
- **REINFORCE**: khởi tạo từ GNN có giám sát rồi fine-tune bằng policy gradient.
- **DQN**: duyệt item theo thứ tự v/w giảm dần, mỗi bước quyết định lấy hay bỏ. Chính sách
  "luôn lấy nếu còn vừa" vì vậy chính là Greedy.
- **S2V-DQN**: dựng nghiệm tuần tự, mỗi bước chọn một item.

Đặc trưng nút của GNN gồm `w_norm`, `v_norm` và **`ratio_norm` = (v/w)/max(v/w)**
(`src/gnn/Knapsack_GNN/Graph_builder.py:133`). Như vậy mô hình được cho sẵn khoá
sắp xếp của Greedy trong đầu vào.

Chỉ số đánh giá là **ratio** = giá trị lời giải / giá trị tối ưu DP, lấy trung bình
trên tập test. Tất cả solver đều cho lời giải khả thi trên 100% instance.

## 2. Kết quả

### 2.1 cross_scale (train trên n 10–50)

| Solver | small (n 10–50) | n100 | n200 | thời gian ở n200 |
|---|---|---|---|---|
| DP | 1.0000 | 1.0000 | 1.0000 | 9.1 ms |
| **B&B** | **1.0000** | **1.0000** | **1.0000** | **2.6 ms** |
| GNN+DP | 0.9995 | 0.9992 | 0.9995 | 7.6 ms |
| GA | 0.9983 | 0.9980 | 0.9959 | 53.9 ms † |
| REINFORCE | 0.9937 | 0.9984 | 0.9991 | 4.8 ms † |
| **Greedy** | 0.9889 | 0.9986 | 0.9996 | **0.10 ms** |
| DQN (`dqn_best.pt`, chưa có cập nhật gradient nào, §4) | 0.9889 | 0.9986 | 0.9996 | 57.6 ms † |
| DQN (`dqn.pt`, sau 60k bước) | 0.8612 | 0.8890 | 0.8923 | — |
| GNN | 0.9850 | 0.9975 | 0.9989 | 7.3 ms |
| S2V-DQN | 0.9385 | 0.8963 | 0.8957 | 169 ms † |

† Số của lần chạy đầu, không đo lại: không gồm thời gian dựng đồ thị, và thiết bị (CPU hay GPU) không được ghi lại. Không so
các số này với cột còn lại. Các số không có † đo cùng điều kiện (§5).

Nhận xét:

- Ở n100 và n200, Greedy đứng trên mọi mô hình học được khi các mô hình này
  đứng một mình.
- `dqn_best.pt` cho đúng lời giải của Greedy trên 100% / 99% / 97% instance (small / n100 / n200).
  Đây không phải kết quả học được (§4).
- Khoảng cách từ Greedy đến tối ưu giảm nhanh khi n tăng (1.1% → 0.14% → 0.04%).

### 2.2 Pisinger type 5, n = 100 (train và test cùng phân phối)

| Solver | ratio | thời gian |
|---|---|---|
| **DP** | **1.0000** | **1.4 ms** |
| B&B (giới hạn 2 triệu node) | 0.99998 | 257 ms |
| GA | 0.9977 | 44.9 ms † |
| GNN+DP | 0.9890 | 3.8 ms |
| GNN | 0.9864 | 4.2 ms |
| REINFORCE (baseline none) | 0.9864 | 5.6 ms † |
| REINFORCE (baseline polyak) | 0.9864 | — |
| Greedy | 0.9863 | 0.07 ms |
| DQN (`dqn_best.pt`, chưa có cập nhật gradient nào) | 0.9863 | 28.0 ms † |
| DQN (`dqn.pt`, sau 60k bước) | 0.8114 | — |
| S2V-DQN | 0.9172 | 78.8 ms † |

† Như ở §2.1.

Trên dữ liệu khó này, Greedy kém tối ưu 1.4%. Trung bình của GNN và REINFORCE chỉ hơn Greedy
0.00005, và mức đó đến từ đúng một instance: chúng thắng 1, thua 51, hoà 148 (p = 7e-9, nghiêng về
Greedy). Lời giải của REINFORCE trùng lời giải của GNN trên cả 200 instance, nên đây là một kết quả, không phải hai lần
xác nhận độc lập. GNN+DP hơn 0.0027 về trung bình nhưng thắng 18, thua 49 (p = 0.6). GA (không học gì)
hơn mọi phương pháp học được. Số của REINFORCE polyak lấy từ `greedy_equivalence.py`.

## 3. Phân tích: mô hình học được gần với Greedy đến đâu

Script `src/scripts/greedy_equivalence.py` so sánh trên từng instance. Với mỗi
mô hình, script đo:

- **same**: tỉ lệ instance mà lời giải greedy-theo-xác-suất trùng hệt lời giải
  greedy-theo-v/w;
- **ρ**: hệ số Spearman giữa xác suất mô hình và v/w;
- **ratio+DP30** so với **model+DP30**: cùng bước DP trên top-30 item, chỉ khác
  thứ tự xếp hạng (v/w hay xác suất mô hình).

| Tập | Greedy | ratio+DP30 | GNN | GNN+DP30 | GNN same | GNN ρ | RF | RF+DP30 | RF same | RF ρ |
|---|---|---|---|---|---|---|---|---|---|---|
| small | 0.9889 | 0.9993 | 0.9850 | 0.9995 | 0.59 | 0.81 | 0.9936 | 0.9996 | 0.30 | 0.78 |
| n100 | 0.9986 | 0.9991 | 0.9975 | 0.9992 | 0.40 | 0.87 | 0.9984 | 0.9990 | 0.08 | 0.85 |
| n200 | 0.9996 | 0.9997 | 0.9989 | 0.9995 | 0.25 | 0.89 | 0.9991 | 0.9992 | 0.01 | 0.87 |
| Pisinger t5 | 0.9863 | 0.9889 | 0.9864 | 0.9890 | 0.74 | 0.97 | 0.9864 | 0.9890 | 0.74 | 0.97 |

(RF trên Pisinger: số của cả hai biến thể none và polyak trùng nhau đến 4 chữ số;
ρ = 0.971.)

Diễn giải:

- **Không mô hình nào làm bước DP tốt hơn v/w có ý nghĩa** (bảng dưới). Chênh lệch trung bình lớn nhất
  là 0.0005. Ở n200, ratio+DP tốt hơn cả hai mô hình. Mức tăng của GNN+DP so với GNN vì vậy đến
  từ bước DP.
- **ρ cao (0.78–0.97)** cho thấy xếp hạng của mô hình gần với `ratio_norm`, một đặc trưng có
  sẵn trong đầu vào.
- Tỉ lệ "same" thấp ở n lớn (ví dụ GNN chỉ 0.25 ở n200) nghĩa là mô hình lệch khỏi Greedy trên
  nhiều instance. Khi lệch, nó thắng ít hơn thua ở n100, n200 và Pisinger. Ngoại lệ là REINFORCE
  trên small.

model+DP30 trừ ratio+DP30, theo cặp trên từng instance (Wilcoxon, chưa hiệu chỉnh):

| Tập | GNN: chênh | thắng/thua | p | RF: chênh | thắng/thua | p |
|---|---|---|---|---|---|---|
| small | +0.00021 | 12/7 | 0.05 | +0.00023 | 18/23 | 0.85 |
| n100 | +0.00010 | 67/48 | 0.27 | −0.00013 | 55/106 | 9e-4 |
| n200 | −0.00020 | 53/88 | 3e-4 | −0.00048 | 32/153 | 1e-19 |
| Pisinger t5 | +0.00006 | 1/49 | 1e-8 | +0.00006 | 1/49 | 1e-8 |

Từng solver trừ Greedy, theo cặp trên từng instance (`src/scripts/audit_kp01.py`):

| Solver | small | n100 | n200 | Pisinger t5 |
|---|---|---|---|---|
| GNN | −0.0039 (37/45, p = 0.21) | −0.0011 (48/71, p = 0.016) | −0.0007 (48/105, p = 1e-7) | +0.00005 (1/51, p = 7e-9) |
| REINFORCE | +0.0048 (97/44, p = 4e-7) | −0.0002 (73/110, p = 0.015) | −0.0006 (38/157, p = 8e-18) | +0.00005 (1/51, p = 7e-9) |
| GNN+DP | +0.0107 (149/3, p = 3e-26) | +0.0006 (86/50, p = 8e-5) | −0.0002 (61/93, p = 0.006) | +0.0027 (18/49, p = 0.59) |
| S2V-DQN | −0.050 (28/162) | −0.102 (1/200) | −0.104 (0/201) | −0.069 (15/185) |

Trong ngoặc là số instance thắng/thua so với Greedy. S2V-DQN có p < 1e-24 ở cả bốn tập. Trên Pisinger, chênh
trung bình và thắng/thua ngược dấu vì một vài instance có mức hơn lớn; p tính theo hạng nên theo thắng/thua.

### Vì sao không có chỗ để cải thiện

Gọi OPT là giá trị tối ưu. Khi sắp item theo v/w, cận LP cho:

OPT ≤ (tổng giá trị tiền tố greedy) + v_critical.

Từ đó:

Greedy ≥ OPT − max_i v_i.

Sai số tương đối của Greedy vì vậy bị chặn bởi v_max / OPT. Đại lượng này giảm
theo 1/(số item trong nghiệm), tức xấp xỉ O(1/n) khi C/Σw cố định. Hệ quả:

- Mọi bộ chấm điểm chỉ có thể kiếm thêm tối đa một item ở biên, và phần lợi đó
  co lại khi n tăng.
- Vị trí của item biên phụ thuộc tổ hợp vào C. Một bộ chấm điểm *độc lập theo
  từng item* (đầu ra GNN) rất khó nắm bắt điều này. Bước DP/tìm kiếm thì nắm bắt
  được, với chi phí 0.4–2 ms (§5).

Ở Pisinger type 5, giá trị xấp xỉ trọng số cộng một hằng số (v ≈ w + 100), nên v/w giảm khi w tăng (Spearman giữa
v/w và −w là 0.9996). Sắp theo v/w vì vậy gần như là sắp theo trọng số tăng dần. Tỉ lệ v/w không đồng đều: median
của từng instance khoảng 1.2, còn lớn nhất khoảng 14. GNN không tìm được tín hiệu nào tốt hơn thứ tự này: ρ = 0.97, lời giải trùng
Greedy trên 74% instance, và trong 52 instance có giá trị khác thì thua 51.

## 4. Quan sát khi huấn luyện RL

- **DQN: `dqn_best.pt` là mạng chưa huấn luyện.**
  - Validation đầu tiên ở bước 5000, còn cập nhật gradient chỉ bắt đầu ở bước 10000, khi replay
    buffer đủ mẫu. Checkpoint tốt nhất được lưu ở bước 5000, trên cả cross_scale và Pisinger.
  - Khởi tạo lại mạng với cùng seed 2025 cho trọng số trùng từng bit với `dqn_best.pt`.
  - Mạng này gần như luôn chọn lấy khi item còn vừa. Vì item được sắp sẵn theo v/w, nó trùng
    Greedy. Trong 20 mạng khởi tạo ngẫu nhiên khác, 7–9 mạng cho cùng ratio đó (4 chữ số, 50 instance
    đầu của mỗi tập test).
  - Sau khi học, mô hình *kém đi*. Từ bước 15000, val (50 instance đầu) nằm ở 0.85–0.88 trên cross_scale và
    0.57–0.85 trên Pisinger. Checkpoint cuối đạt 0.861 / 0.889 / 0.892 trên small / n100 / n200 và 0.811
    trên Pisinger.
  - Vậy thí nghiệm này không cho thấy DQN học được chính sách greedy. Nó cho thấy DQN với cấu
    hình này học ra một chính sách kém hơn Greedy 11–18 điểm %.
- **REINFORCE (Pisinger).** Mô hình được warm-start từ GNN. Với cả hai biến thể
  baseline (none, polyak), `val_avg_value` đứng yên ở 29793.6 suốt 41 epoch. Quan sát từ log:
  - Policy đã gần như tất định (entropy 0.12–0.15).
  - Với baseline polyak, độ lệch chuẩn của advantage (median ≈ 200) chỉ bằng ~0.6% reward (≈ 32 000). Với
    baseline none, nó vào khoảng 17 000.
  - Learning rate bắt đầu ở 2e-5 và giảm xuống 3e-7.
  - Thay đổi baseline không làm đổi kết quả. Vì sao policy không đổi thì chưa được kiểm chứng riêng;
    learning rate nhỏ là một khả năng.
- **GNN có giám sát (Pisinger).** Val ratio đứng yên ở 0.9871 suốt 61 epoch (Greedy 0.9872). So
  với Greedy trên tập val: 0 thắng, 61 thua, 139 hoà.
- **S2V-DQN.** Đây là phương pháp yếu nhất (0.89–0.94), tệ hơn Greedy rất xa. Val tốt nhất trên cross_scale
  là 0.9025 ở bước 35000, sau đó dao động trong 0.84–0.90. Trên Pisinger là 0.9104 ở bước 25000. Đường
  này không cho thấy mô hình còn đang cải thiện ở bước 60k.

## 5. So với solver chính xác

| | small | n100 | n200 | Pisinger t5 (n100) |
|---|---|---|---|---|
| Greedy | 0.04 ms | 0.05 ms | 0.10 ms | 0.07 ms |
| ratio+DP30 (xấp xỉ) | 0.44 ms | 1.0 ms | 2.0 ms | 0.9 ms |
| B&B (2 triệu node) | 0.20 ms | 0.9 ms | 2.6 ms | 257 ms |
| B&B chứng minh tối ưu | 201/201 | 201/201 | 201/201 | 132/200 |
| DP (chính xác) | 0.27 ms | 2.1 ms | 9.1 ms | 1.4 ms |
| GNN (xấp xỉ) | 1.9 ms | 3.4 ms | 7.3 ms | 4.2 ms |
| GNN+DP30 (xấp xỉ) | 2.1 ms | 3.8 ms | 7.6 ms | 3.8 ms |

Đo ngày 2026-12-31 bằng `src/scripts/time_kp01.py`: CPU, một luồng, một tiến trình, các phương pháp chạy xen kẽ trên từng
instance, thời gian GNN gồm cả dựng đồ thị. Mỗi số là trung bình trên mỗi instance của 3 lượt; các lượt lệch nhau tới khoảng
25% (Greedy, dưới 0.1 ms, tới 36%). Một lượt đo trước đó, lúc máy có việc khác, chậm hơn 2–4 lần. Ở lượt đó DP vẫn nhanh hơn
GNN trên small, n100 và Pisinger, và B&B vẫn nhanh hơn GNN trên cross_scale.

- **Trên cross_scale:** B&B với cận LP vừa *tối ưu chính xác* vừa *nhanh hơn* GNN, dù viết bằng Python thuần. DP cũng nhanh
  hơn GNN ở small và n100, và chậm hơn ở n200 vì O(nC) tăng theo cả n lẫn dung lượng.
- **Trên Pisinger t5:** GNN nhanh hơn B&B (4 ms so với 257 ms), nhưng chậm hơn DP (1.4 ms), mà DP tối ưu còn GNN chỉ đạt
  0.9864, ngang Greedy.
- **DP của bản đầu là một baseline yếu.** Nó là vòng lặp Python thuần, mất 59 / 562 / 2246 / 386 ms. Bản NumPy cho đúng tập
  item cũ trên cả 803 instance. Mọi so sánh thời gian với DP trước ngày 2026-12-31 đều không còn giá trị.
- **B&B không giải xong Pisinger t5.** Trong 68 instance chạm giới hạn node, 44 có nghiệm dưới tối ưu
  (kém nhất 0.99977). Chạy lại không giới hạn node, timeout 60 s, 3 tiến trình song song: 187/200 được
  chứng minh tối ưu, median 105 ms, trung bình 7.1 s, 6 nghiệm vẫn dưới tối ưu (kém nhất
  0.99983). DP giải chính xác cả 200 instance với trung bình 1.4 ms.

## 6. Hạn chế và mối đe doạ tính hợp lệ

- **Phân phối dữ liệu.** Mới thử dữ liệu tương quan yếu và Pisinger type 5. Chưa
  thử strongly correlated, inverse strongly correlated, subset-sum (type 6),
  spanner hay circle (các type khó nhất của Pisinger).
- **Kích thước.** Train ở n ≤ 50 (cross_scale) và n = 100 (Pisinger). Test tối đa
  n = 210. Chưa thử n ≥ 1000 hoặc C rất lớn, là vùng mà DP và B&B có thể chậm.
- **Siêu tham số.**
  - Bước DP trên tập con chỉ thử top_m = 30.
  - Các mô hình RL dùng cấu hình mặc định trong `configs/`, không tuning.
  - DQN và S2V-DQN chỉ chạy một cấu hình, nên kết quả kém của chúng không nói lên giới hạn của phương pháp.
  - Validation của DQN và S2V-DQN chỉ dùng 50 instance đầu của tập val.
  - REINFORCE có thể cần lr lớn hơn hoặc thêm entropy bonus để thoát khỏi warm start.
- **Thiết kế đặc trưng.** `ratio_norm` là đặc trưng đầu vào. Kết quả "mô hình
  bằng Greedy" một phần là do thiết kế này. Bỏ đặc trưng này *có thể* buộc mô hình
  học cách khác, nhưng không có lý do để kỳ vọng nó vượt v/w (mục 3).
- **Một lần chạy.** Mỗi cấu hình chỉ train một seed. Các p-value ở §3 chỉ đo phương sai giữa các
  instance, không đo phương sai giữa các lần train, và chưa hiệu chỉnh cho nhiều phép so.

## 7. Tái lập

```bash
# Dữ liệu cross_scale
G=".venv/bin/python src/scripts/Generate_Data.py --quiet"
$G 1001 10 50   -p data/cross_scale/train_small -s 0
$G 201  10 50   -p data/cross_scale/val_small   -s 100
$G 201  10 50   -p data/cross_scale/test_small  -s 200
$G 201  90 110  -p data/cross_scale/test_n100   -s 300
$G 201  190 210 -p data/cross_scale/test_n200   -s 400

# Dữ liệu Pisinger type 5: sinh một pool, rồi chia theo chỉ số file thành
# train/val/test = 1000/200/200 (các id phải khác nhau giữa các split)
.venv/bin/python src/scripts/Generate_Hard.py --type 5 --n_items 100 \
    --num_instances 1400 --series 2000 --seed 0 --out_dir data/pisinger_t5/pool

# Huấn luyện cross_scale (với Pisinger: trỏ các đường dẫn train/val/test sang
# data/pisinger_t5/* và --pretrained sang GNN của Pisinger). Config REINFORCE mặc định là 128/3
# với một file pretrained không có trong repo, nên phải truyền ba tham số dưới đây.
.venv/bin/python src/gnn/Run_train.py --config configs/gnn_supervised.yaml \
    --generated_dir data/cross_scale/train_small --val_dir data/cross_scale/val_small \
    --test_dir data/cross_scale/test_small --save_path results/GNN/gnn_best.pt
.venv/bin/python src/rl/REINFORCE/Train_gnn_reinforce.py --config configs/reinforce.yaml \
    --hidden_dim 256 --num_layers 4 --pretrained results/GNN/gnn_best.pt
.venv/bin/python src/rl/DQN/train_dqn.py --config configs/dqn.yaml --device cuda
.venv/bin/python src/rl/S2V_DQN/train_s2v_dqn.py --config configs/s2v_dqn.yaml --device cuda

# Bảng 2.1 (lặp lại cho t in small n100 n200)
.venv/bin/python src/scripts/Run_all_evaluations.py \
    --dataset_dir data/cross_scale/test_$t --results_dir results/compare_$t \
    --model_path results/GNN/gnn_best.pt --dqn_model results/DQN/dqn_best.pt \
    --s2v_model results/S2V_DQN/s2v_dqn_full/s2v_dqn_full_best.pt --s2v_graph_type full \
    --reinforce_model results/GNN_REINFORCE/gnn_reinforce_knn/gnn_reinforce_knn.pt \
    --bb_timeout 5

# Bảng mục 3
.venv/bin/python src/scripts/greedy_equivalence.py \
    --test_dirs data/cross_scale/test_small data/cross_scale/test_n100 data/cross_scale/test_n200 \
    --models GNN=results/GNN/gnn_best.pt \
             RF=results/GNN_REINFORCE/gnn_reinforce_knn/gnn_reinforce_knn.pt \
    --top_m 30
# Dòng Pisinger của mục 3 (file .npz nằm trong thư mục con theo type)
T5=type_05_almost_strongly_corr
.venv/bin/python src/scripts/greedy_equivalence.py --test_dirs data/pisinger_t5/test/$T5 \
    --models GNN=results/P5/GNN/gnn_best.pt RFn=results/P5/RF_none/rf.pt \
             RFp=results/P5/RF_polyak/rf.pt --top_m 30

# So theo cặp với Greedy (mục 3) và kiểm tra checkpoint DQN (mục 4), dưới 1 phút
.venv/bin/python src/scripts/audit_kp01.py

# Thời gian ở mục 5 (CPU, một luồng), khoảng 3 phút lúc máy rảnh
.venv/bin/python src/scripts/time_kp01.py

# B&B không giới hạn node trên Pisinger (mục 5), khoảng 25 phút với một tiến trình. Số trong mục 5 đo bằng
# 3 tiến trình song song và lưu ở results/P5/bb_nolimit.json (file, chứng minh, ratio, số node, ms)
.venv/bin/python src/solvers/BB/bb_baseline_eval.py --dataset_dir data/pisinger_t5/test/$T5 \
    --out_csv results/P5/bb_nolimit.csv --max_nodes 1000000000 --timeout_sec 60
```

## 8. Hướng tiếp theo

Hướng đi hợp lý là những bài toán mà Greedy *không* gần tối ưu và giải chính
xác thực sự đắt:

1. **Multi-dimensional knapsack (MKP).** Khi có nhiều ràng buộc, không còn một tỉ
  lệ v/w duy nhất. Greedy có thể kém tối ưu nhiều phần trăm, và B&B/ILP tăng
  theo hàm mũ. Đây là nơi GNN trên đồ thị item–ràng buộc có lý do để tồn tại.
2. **Dung lượng rất lớn / n rất lớn.** Ở đây DP O(nC) không khả thi. Nhưng lưu ý:
  với 0/1 knapsack một ràng buộc, B&B và Greedy vẫn mạnh, nên hướng này chỉ có
  ý nghĩa khi kết hợp với (1).
3. **ML-guided B&B.** Thay vì thay thế solver, dùng GNN để chọn biến rẽ nhánh hoặc
  đặt thứ tự node trong B&B/ILP (kiểu Gasse et al., 2019). Khi đó mô hình được đo
  bằng thời gian giải *chính xác*, không bằng chất lượng nghiệm xấp xỉ.
4. Nếu vẫn tiếp tục với 0/1 knapsack, mọi đề xuất nên được so với **ratio+DP** và
  **B&B** chứ không chỉ với Greedy hay DP. Đây là hai baseline mà báo cáo này cho
  thấy là then chốt.
