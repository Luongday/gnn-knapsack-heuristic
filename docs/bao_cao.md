# Mô hình học được có hơn khoá tham lam mạnh nhất không? Hai nghiên cứu trên 0/1 knapsack và knapsack nhiều chiều

*Báo cáo chính, 2026-12-31. Báo cáo nội bộ, chưa qua bình duyệt. Số liệu đầy đủ và lịch sử hiệu chỉnh nằm ở hai phụ lục:
[Phụ lục A](negative_result.md) (0/1 knapsack) và [Phụ lục B](mkp_result.md) (knapsack nhiều chiều, MKP).*

## Tóm tắt

Nhiều công trình dùng mạng nơ-ron đồ thị (GNN) hoặc học tăng cường (RL) cho bài toán knapsack nhưng không so với baseline
cổ điển mạnh nhất. Chúng tôi so các mô hình này với khoá tham lam mạnh nhất tìm được, trong cùng thủ tục và cùng cỡ cửa sổ, và so
một thủ tục cổ điển (core-ILP) với solver HiGHS ở cùng thời gian. Các phép so giữa những phương pháp chúng tôi tự chạy được kiểm định theo cặp trên từng
instance. Có ba kết quả chính:

1. **Mô hình học được không hơn khoá cổ điển mạnh nhất một cách nhất quán.** Trên 0/1 knapsack, GNN và REINFORCE kém greedy
   theo v/w ở n = 100 và 200; REINFORCE chỉ hơn ở n ≤ 50 (một seed). Trên MKP, GNN được cho nghiệm LP không hơn chắc chắn greedy theo khoá LP. Khi đặt trong một bước tìm kiếm
   chính xác nhỏ (core-ILP), nó có lợi thế lặp lại qua 5 seed ở một số cỡ cửa sổ trên dữ liệu tự sinh, nhưng chỉ tối đa khoảng 0.13 điểm phần
   trăm. Trên chín lớp OR-Library, không phép so nào trong 90 phép so cho thấy GNN hơn sau hiệu chỉnh Bonferroni.
   Khi khoá cổ điển chỉ được dùng thời gian của GNN (sáu lớp, cửa sổ 30 item), không lớp nào khác nhau có ý nghĩa sau Bonferroni. Khi nó được chạy hết cửa sổ,
   nó hơn GNN ở cả ba lớp m = 10. Trong một phép so có thiết kế cố định trước khi chạy (sau khi đã thấy kết quả OR-Library), với cùng một ngân sách thời gian trên sáu bộ test mới, GNN không hơn có ý nghĩa ở lớp nào và kém có ý nghĩa ở hai lớp
   (n = 250 và 500, m = 10). Lặp lại với mười seed train mới và dữ liệu mới, GNN kém ở cả ba lớp m = 10 (0.017–0.029 điểm phần trăm).
   Trong một lượt đo sau, mô hình train ở n = 250 với nhãn dựng từ khoá LP có mức kém nhỏ hơn 68–80% so với mô hình n = 50. Lượt đo lớn nhất của mô hình này (500 instance mới mỗi lớp) không thấy nó khác khoá LP có ý nghĩa ở n = 250 và 500.
2. **Core-ILP cổ điển hơn HiGHS ở cùng thời gian trong phần lớn phạm vi đã đo.** Trên dữ liệu tự sinh, nó hơn ở 19/20 phép so,
   từ 12 ms tới 0.9 s. Trên OR-Library, phạm vi phụ thuộc lớp: chỉ khoảng 15–35 ms ở 5.100, nhưng tới vài giây ở 10.100 và 5.250.
3. **Greedy Senju–Toyoda thuần có gap nhỏ hơn cả năm mô hình học của Rezoug và cộng sự (2022)** trên cả chín lớp OR-Library
   (trung bình 3.39% so với 3.93% của mô hình tốt nhất), dù các mô hình đó dùng chính điểm Senju–Toyoda làm đặc trưng.
   Kết quả này phụ thuộc cách hiểu bước dựng nghiệm của bài (§4.2). Greedy theo khoá LP đạt 0.73%.

Phần cải thiện chất lượng nghiệm chủ yếu đến từ tìm kiếm chính xác trên một tập con được chọn tốt, không đến từ học máy.

## 1. Giới thiệu

### 1.1 Bài toán

MKP có n item và m ràng buộc:

$$\max \sum_{i=1}^{n} v_i x_i \quad \text{với} \quad \sum_{i=1}^{n} w_{ij} x_i \le c_j \ (j = 1..m), \quad x_i \in \{0, 1\}.$$

0/1 knapsack là trường hợp m = 1. Khi m = 1, tỉ lệ v/w cho một thứ tự tham lam tự nhiên. Khi m > 1 không còn một tỉ lệ duy nhất,
nên có lý do để kỳ vọng mô hình học được thứ tự tốt hơn. Hai nghiên cứu ở đây kiểm tra lần lượt hai trường hợp.

### 1.2 Câu hỏi và giả thuyết

Các giả thuyết dưới đây được viết lại ở dạng kiểm chứng được sau khi đã có dữ liệu; chúng không được đăng ký trước. Trong Phụ
lục B §2.12, một phần phép so được chọn trước lần chạy đầu và phần còn lại được thêm sau; phụ lục ghi rõ phần nào.
Phép so cùng ngân sách (Phụ lục B §2.13) có thiết kế được commit trước khi chạy, sau khi đã thấy kết quả OR-Library. Lượt lặp lại với seed mới (§2.14) cũng vậy, sau khi đã thấy §2.13. Ba lượt với mô hình train ở n = 250 (§2.15) cũng vậy, mỗi lượt sau khi đã thấy các lượt trước.

- **H1.** Điểm item do GNN hoặc RL xuất ra cho nghiệm tốt hơn khoá tham lam cổ điển mạnh nhất, khi dùng cùng thủ tục giải mã.
- **H2.** Core-ILP với khoá cổ điển cho nghiệm tốt hơn HiGHS dừng ở cùng thời gian.
- **H3.** Các mô hình học đã công bố cho MKP hơn greedy thuần dùng chính đặc trưng của chúng.

Trả lời ngắn: H1 không được ủng hộ, trừ một số lợi thế nhỏ nêu ở §4.1 và §4.3. H2 được ủng hộ trong phạm vi nêu ở §4.4. H3 không đúng
với năm mô hình của Rezoug và cộng sự (2022), so theo gap trung bình từng lớp và dưới giả định về bước dựng nghiệm ở §4.2. Nghiệm tốt nhất trong bốn mô hình ở bài sau của họ có gap trung bình gần bằng greedy thuần. Chúng tôi chưa kiểm tra mô hình nào khác.

### 1.3 Đóng góp

- Một phép so mô hình học với khoá LP trong **cùng** thủ tục core-ILP và **cùng** cỡ cửa sổ. Trong các bài chúng tôi đọc được
  toàn văn, chưa thấy bài nào làm phép so này cho MKP.
- Một baseline greedy còn thiếu cho kết quả của Rezoug và cộng sự (2022).
- Phép đo core-ILP với HiGHS ở cùng thời gian, từ mili giây tới vài giây, có warm start và một luồng ở cả hai phía. Khái niệm core và
  lợi ích của nó **không mới** (§2.1); phần mới chỉ là phạm vi dưới 5 giây và solver.
- Một ablation tách phần đóng góp của điểm xếp hạng và của vị trí cửa sổ (§4.5).

## 2. Công trình liên quan

### 2.1 Khoá LP và bài toán core

Senju và Toyoda [1] đưa ra greedy sớm cho bài toán nhiều ràng buộc. Pirkul [2] dùng giá đối ngẫu để gộp các ràng buộc. Puchinger, Raidl và
Pferschy [3, 4] chứng minh rằng với hiệu quả đối ngẫu e, item có e > 1 nhận giá trị LP bằng 1, item có e < 1 nhận 0, còn mọi item phân
số có e = 1. Họ cũng cho thấy CPLEX chạy trên core cho kết quả trung bình tốt hơn CPLEX chạy trên bài toán đầy đủ ở cùng thời gian,
với giới hạn từ 5 tới 500 giây (n = 500; mục 4.1 của [4]). Dokka, Letchford và Mansoor [5] sắp item theo nghiệm LP rồi theo reduced cost, đạt gap 0.999% trên lớp 5.100; đây là
tiền lệ gần nhất của khoá `lpdual` dùng ở đây (0.97% trên cùng lớp). Vì vậy khoá LP và hiệu ứng core là kết quả đã có. Chúng tôi dùng chúng làm
baseline và xác nhận lại hiệu ứng core với một solver hiện nay, ở ngân sách ngắn hơn nhiều.

### 2.2 Học máy cho knapsack

Bello và cộng sự [6], POMO [7] và OR-Gym [8] thử RL trên knapsack. Neural Simulated Annealing [9] và Narita và cộng sự [10] nhận xét rằng chính
sách học được trở về gần quy tắc v/w. S2V-DQN [11] là khung RL trên đồ thị mà chúng tôi cài lại. Trên MKP, Rezoug và cộng sự [12] train năm
mô hình hồi quy với một đặc trưng là điểm Senju–Toyoda, không báo cáo greedy thuần theo điểm đó. Bài sau của nhóm [27] đưa nghiệm tốt nhất trong bốn mô hình vào một giải thuật di truyền và so với toán tử ngẫu nhiên, không so với greedy trên cùng đặc trưng hay khoá LP. Bushaj và Büyüktahtakın [13] kết hợp RL
với CPLEX và so với CPLEX và hai heuristic cổ điển (PECH, Adaptive Fixing), nhưng không ở cùng thời gian. Với bản bậc hai của MKP, hai bài năm 2026 [14, 15] dùng giá trị của LP relaxation làm đặc
trưng.

### 2.3 Dự đoán rồi giải phần còn lại

Neural Diving [16], Predict-and-Search [17] và Ding và cộng sự [18] dự đoán một phần nghiệm của MIP rồi để solver giải phần còn lại. Core-ILP
với điểm của GNN ở báo cáo này có cùng cấu trúc. Graph-SCP [19] làm tương tự với set cover và có baseline chọn tập con ngẫu nhiên. GNN hai phía
biến–ràng buộc theo cách biểu diễn của Gasse và cộng sự [20].

### 2.4 Phê bình về cách đánh giá

Nhiều bài đã chỉ ra rằng mô hình học thua baseline cổ điển đúng cách trên các bài toán đồ thị [21, 22, 23]. Yehuda và cộng sự [24] bàn về giới hạn lý
thuyết của việc học có giám sát trên bài toán NP-khó. Accorsi, Lodi và Vigo [25] đề nghị so với phương pháp tốt nhất, cùng nền tảng, cùng thời gian và có kiểm
định thống kê. Báo cáo này theo hướng dẫn đó cho knapsack.

## 3. Phương pháp

### 3.1 Khoá tham lam

- **v/w** (0/1 knapsack), và **scaled** (MKP): v_i / Σ_j (w_ij / c_j).
- **dual**: hiệu quả đối ngẫu e_i = v_i / Σ_j u_j w_ij, với u là nghiệm đối ngẫu của LP relaxation.
- **lpdual**: xếp theo giá trị LP x_i, hoà thì xếp theo e_i. Đây là khoá mạnh nhất tìm được tính theo trung bình (`dual` nhỉnh hơn ở hai lớp 5.100 và 5.500) và là **baseline chính trên MKP**. Theo
  định lý ở §2.1, hai thứ tự này không bao giờ mâu thuẫn, nên lpdual tương đương xếp theo e_i rồi phá hoà bằng x_i.

Mọi khoá đi qua cùng một thủ tục: duyệt item theo khoá giảm dần và lấy item nếu còn vừa.

### 3.2 Tìm kiếm trên tập con

- **DP30** (0/1 knapsack): DP chính xác trên 30 item đứng đầu, sau đó lấp chỗ còn lại theo khoá.
- **core-ILP cửa sổ M** (MKP): lấy M item quanh điểm mà greedy bắt đầu từ chối, cố định các item đứng trước bằng 1, giải ILP chính xác
  trên M item này, rồi lấp chỗ còn lại theo khoá.

Bước tìm kiếm nhận khoá bất kỳ. Nhờ vậy khoá học được và khoá cổ điển được so trong cùng một thủ tục.

### 3.3 Mô hình học

- **0/1 knapsack.** GNN có giám sát (4 lớp, hidden 256, đồ thị kNN), REINFORCE khởi tạo từ GNN đó, DQN và S2V-DQN. Tỉ lệ v/w chuẩn hoá có sẵn
  trong đầu vào của GNN.
- **MKP.** GNN hai phía item–ràng buộc (3 lớp, hidden 64), train bằng binary cross-entropy trên nghiệm tối ưu của 1000 instance n = 50. `gnn_lp` nhận
  thêm x_lp và phần cận LP của từng ràng buộc (tức giá đối ngẫu, sai khác một hệ số chung), gần đủ thông tin để dựng khoá `lpdual`. `gnn` không nhận đặc trưng LP nào. Mỗi loại
  có 5 seed. Phép so cùng ngân sách dùng thêm mười seed `gnn_lp` train ở n = 50 và mười seed train ở n = 250, đều với m = 10. Nhãn ở n = 250 gần tối ưu, không được chứng minh (Phụ lục B §2.15).

### 3.4 Dữ liệu

- **0/1 knapsack.** Bộ tương quan yếu: train trên n = 10–50, test trên n = 10–50, 90–110 và 190–210 (201 instance mỗi tập). Pisinger type 5 với
  n = 100: 200 instance test.
- **MKP tự sinh** theo Chu và Beasley [26]: 200 instance test cho mỗi cỡ n = 50 và n = 100, m = 5, thêm hai tập n = 50 với m = 10 và 30.
- **OR-Library** [26]: 270 instance, chín lớp m.n với m ∈ {5, 10, 30} và n ∈ {100, 250, 500}, 30 instance mỗi lớp.
- **Bộ test cùng ngân sách**: 200 instance mới mỗi lớp, n ∈ {100, 250, 500} và m ∈ {10, 30}, cùng kiểu sinh Chu–Beasley. Chỉ dùng cho Bảng 7b. Bảng 7c dùng thêm ba bộ mới khác với m = 10.

### 3.5 Quy tắc đánh giá

- **Chỉ số.** Ratio = giá trị nghiệm / giá trị tối ưu; gap = 1 − ratio, tính theo %. Ở lớp OR-Library chưa biết tối ưu và ở bộ test cùng ngân sách, mốc là giá trị tốt nhất đã
  thấy.
- **Thống kê.** So theo cặp trên từng instance bằng Wilcoxon signed-rank hai phía. Với nhiều seed trên OR-Library, lấy trung bình qua seed trước rồi mới
  kiểm định, nên đơn vị là instance. Riêng Bảng 7c lấy seed làm đơn vị (t-test một mẫu trên hiệu trung bình của từng seed). Hiệu chỉnh Bonferroni được nêu ở nơi áp dụng.
- **Thời gian.** CPU, gồm cả LP và chạy mô hình; riêng thời gian greedy của `gnn` và `gnn_lp` ở Bảng 4 chưa gồm bước giải mã cuối. Các phép so với HiGHS ở §4.4 dùng highspy 1.16.1, một luồng ở cả hai phía. Trên dữ liệu tự sinh, HiGHS
  được chạy lại với giới hạn đúng bằng thời gian core-ILP vừa dùng trên cùng instance. Trên OR-Library, chúng tôi lấy nghiệm HiGHS đang giữ tại thời điểm đó trong một lần chạy
  dài; nếu chưa có nghiệm thì tính giá trị 0. Phép so cùng thời gian giữa `gnn_lp` và `lpdual` (§4.3) giới hạn `lpdual` bằng thời gian `gnn_lp` vừa dùng, không có chiều ngược lại; Bảng 7b và 7c cho cả hai khoá cùng một ngân sách cố định. "warm" là HiGHS được cho nghiệm greedy lpdual làm điểm xuất phát.
- **Siêu tham số.** Checkpoint MKP chọn trên tập validation. Cỡ cửa sổ M không được chọn trên tập test: mọi M đã đo đầy đủ đều có trong phụ lục.

## 4. Kết quả

Các bảng dưới đây trích nguyên số từ phụ lục, chỉ bớt cột hoặc hàng. `src/mkp/check_tables.py` kiểm tra việc trích này (§7).

### 4.1 0/1 knapsack

**Bảng 1.** Ratio trung bình. RF là REINFORCE.

<!-- source: docs/negative_result.md ## 3. -->
| Tập | Greedy | ratio+DP30 | GNN | GNN+DP30 | RF | RF+DP30 |
|---|---|---|---|---|---|---|
| small | 0.9889 | 0.9993 | 0.9850 | 0.9995 | 0.9936 | 0.9996 |
| n100 | 0.9986 | 0.9991 | 0.9975 | 0.9992 | 0.9984 | 0.9990 |
| n200 | 0.9996 | 0.9997 | 0.9989 | 0.9995 | 0.9991 | 0.9992 |
| Pisinger t5 | 0.9863 | 0.9889 | 0.9864 | 0.9890 | 0.9864 | 0.9890 |

*Lệnh: `src/scripts/greedy_equivalence.py`. Checkpoint: `results/GNN/`, `results/GNN_REINFORCE/`, `results/P5/`. Phụ lục A §3.*

**Bảng 2.** Chênh lệch ratio so với Greedy, trong ngoặc là số instance thắng/thua và p Wilcoxon chưa hiệu chỉnh.

<!-- source: docs/negative_result.md ## 3. -->
| Solver | small | n100 | n200 | Pisinger t5 |
|---|---|---|---|---|
| GNN | −0.0039 (37/45, p = 0.21) | −0.0011 (48/71, p = 0.016) | −0.0007 (48/105, p = 1e-7) | +0.00005 (1/51, p = 7e-9) |
| REINFORCE | +0.0048 (97/44, p = 4e-7) | −0.0002 (73/110, p = 0.015) | −0.0006 (38/157, p = 8e-18) | +0.00005 (1/51, p = 7e-9) |
| GNN+DP | +0.0107 (149/3, p = 3e-26) | +0.0006 (86/50, p = 8e-5) | −0.0002 (61/93, p = 0.006) | +0.0027 (18/49, p = 0.59) |
| S2V-DQN | −0.050 (28/162) | −0.102 (1/200) | −0.104 (0/201) | −0.069 (15/185) |

*Lệnh: `src/scripts/audit_kp01.py` (đọc kết quả đã lưu trong `results/`). Phụ lục A §3.*

- **Khi đứng một mình,** GNN và REINFORCE kém Greedy ở n100 và n200. Trên Pisinger, hai mô hình cho cùng một lời giải ở cả 200 instance, nên đây là một kết quả chứ không phải hai:
  thắng 1, thua 51, trung bình vẫn dương nhờ một instance có mức hơn lớn. Ngoại lệ là REINFORCE trên n nhỏ (97 thắng, 44 thua), đo với một seed train.
- **Bước DP mới là phần có ích.** Xếp theo v/w rồi chạy cùng bước DP cho kết quả cách mô hình+DP không quá 0.0005 ở cả bốn tập.
- **Mô hình gần với đặc trưng đầu vào.** Tương quan hạng giữa điểm của mô hình và v/w là 0.78–0.97.
- **DQN không cho bằng chứng có lợi cho học máy.** Checkpoint DQN tốt nhất theo validation là mạng chưa có cập nhật gradient nào. Nó trùng Greedy vì item được
  duyệt theo v/w giảm dần. Sau 60 nghìn bước, DQN kém hơn nhiều (Phụ lục A §4).

**Bảng 3.** Thời gian trung bình mỗi instance.

<!-- source: docs/negative_result.md ## 5. -->
|  | small | n100 | n200 | Pisinger t5 (n100) |
|---|---|---|---|---|
| Greedy | 0.04 ms | 0.05 ms | 0.10 ms | 0.07 ms |
| ratio+DP30 (xấp xỉ) | 0.44 ms | 1.0 ms | 2.0 ms | 0.9 ms |
| B&B (2 triệu node) | 0.20 ms | 0.9 ms | 2.6 ms | 257 ms |
| B&B chứng minh tối ưu | 201/201 | 201/201 | 201/201 | 132/200 |
| DP (chính xác) | 0.27 ms | 2.1 ms | 9.1 ms | 1.4 ms |
| GNN (xấp xỉ) | 1.9 ms | 3.4 ms | 7.3 ms | 4.2 ms |
| GNN+DP30 (xấp xỉ) | 2.1 ms | 3.8 ms | 7.6 ms | 3.8 ms |

*Lệnh: `src/scripts/time_kp01.py`; dòng "chứng minh tối ưu" dùng `src/solvers/BB/bb_baseline_eval.py --max_nodes 2000000 --timeout_sec 5`. Phụ lục A §5.*

Trên mỗi tập, có ít nhất một solver chính xác nhanh hơn GNN: B&B trên ba tập đầu, DP trên Pisinger. Trên hai họ dữ liệu và các kích thước
đã thử, 0/1 knapsack không để lại chỗ cho heuristic học được. Đây là lý do chuyển sang MKP.

### 4.2 MKP: khoá tham lam và mô hình học đã công bố

**Bảng 4.** MKP tự sinh, m = 5, 200 instance mỗi cỡ. HiGHS ở bảng này chạy qua scipy với số luồng mặc định; phép so công bằng nằm ở §4.4.

<!-- source: docs/mkp_result.md ## 2. Kết quả -->
| Solver | n50 ratio | n50 ms | n100 ratio | n100 ms |
|---|---|---|---|---|
| greedy_se | 0.9519 | 0.2 | 0.9643 | 0.3 |
| greedy_dual | 0.9807 | 1.8 | 0.9899 | 2.1 |
| **greedy_lpdual** | **0.9832** | 1.4 | **0.9913** | 1.6 |
| gnn | 0.9726 | 1.2 | 0.9822 | 1.3 |
| gnn_lp | 0.9824 | 2.7 | 0.9910 | 2.9 |
| highs@200ms | 0.9983 | 200.3 | 0.9983 | 202.6 |
| **lpdual+core20** | **0.9990** | 144.2 | **0.9993** | 194.9 |
| gnn_lp+core20 | 0.9993 | 149.6 | 0.9993 | 198.1 |
| lpdual+core30 | 0.9998 | 392.7 | 0.9999 | 1570.6 |
| gnn_lp+core30 | 0.9999 | 384.8 | 0.9998 | 1486.5 |
| exact (HiGHS) | 1.0000 | 559 | 1.0000 | 5088 |

*Lệnh: `src.mkp.evaluate`. File: `results/MKP/eval_v2_m20.json`, `eval_v2_m30.json`. Phụ lục B §2. Dòng exact là trung vị thời gian lúc sinh dữ liệu
(gap 1e-4, 4 tiến trình song song); các dòng khác là trung bình.*

Khoá cổ điển nào được chọn làm baseline đổi chiều của chênh lệch. Lấy trung bình 5 seed, greedy theo `gnn_lp` hơn `greedy_dual` 0.19 điểm % ở n = 50 và 0.11 ở n = 100
(p = 0.20 và 0.07), nhưng kém `greedy_lpdual` 0.06 và 0.03 (p = 0.17 và 0.01). Bản đầu của nghiên cứu này đã kết luận sai vì dùng baseline yếu hơn (Phụ lục B §2.1).

**Bảng 5.** Gap trung bình (%) trên OR-Library.

<!-- source: docs/mkp_result.md ### 2.8 -->
| Phương pháp | 5.100 | 5.250 | 5.500 | 10.100 | 10.250 | 10.500 | 30.100 | 30.250 | 30.500 | Tất cả |
|---|---|---|---|---|---|---|---|---|---|---|
| Rezoug GPR (tốt nhất) | 4.34 | 3.14 | 2.54 | 5.01 | 3.98 | 2.82 | 5.37 | 4.45 | 3.71 | 3.93 |
| Rezoug BAR | 4.26 | 3.20 | 2.58 | 5.03 | 3.96 | 3.05 | 5.33 | 4.38 | 3.76 | 3.95 |
| greedy scaled | 3.56 | 2.46 | 1.99 | 4.46 | 3.38 | 2.24 | 5.36 | 3.90 | 2.96 | 3.37 |
| greedy Senju–Toyoda | 3.81 | 2.59 | 1.88 | 4.61 | 3.45 | 2.32 | 5.00 | 3.79 | 3.06 | 3.39 |
| greedy dual | 0.91 | 0.45 | 0.21 | 1.57 | 0.76 | 0.38 | 2.96 | 1.41 | 0.78 | 1.05 |
| **greedy lpdual** | 0.97 | 0.39 | 0.22 | 1.29 | 0.53 | 0.26 | 1.70 | 0.80 | 0.40 | **0.73** |

*Lệnh: `src.mkp.orlib`. File: `results/MKP/orlib_greedy.json`. Số của Rezoug và cộng sự lấy từ bài [12]. Phụ lục B §2.8.*

Greedy Senju–Toyoda có gap nhỏ hơn cả năm mô hình ở mọi lớp. Các mô hình đó dùng chính điểm này làm đặc trưng, nên có vẻ bước học không giúp
thứ tự tốt hơn. So với Table 5 của bài (27 instance n = 500), GPR gần như lặp lại greedy ở độ chặt 0.25 và 0.50, còn phần kém tập trung ở độ chặt 0.75.

Kết quả này phụ thuộc một giả định. Bước dựng nghiệm trong bài có thể hiểu theo hai cách. Chúng tôi bỏ qua item không vừa rồi đi tiếp, vì cách này khớp với Table 5 của bài. Nếu dừng ở item
đầu tiên không vừa, greedy Senju–Toyoda có gap 5.61% và kết luận đảo chiều. Ngoài ra, số của họ lấy từ bản thảo tác giả, chưa đối chiếu bản in, và bài 2022 không cho công thức gap. Chúng tôi không chạy lại mã của họ, nên chưa loại trừ khác biệt về cài đặt. `lpdual` hơn
Senju–Toyoda ở 264/270 instance và thua ở 4 (p = 1e-45). Bài 2022 không có đủ kết quả từng instance, nên phép so với năm mô hình ở Bảng 5 chỉ là so trung bình theo lớp, không có kiểm định.

Bài sau của nhóm [27] cho gap từng instance của nghiệm tốt nhất trong bốn mô hình, trên 135 instance.

**Bảng 5b.** Gap trung bình (%) theo độ chặt, 45 instance mỗi cột.

<!-- source: docs/mkp_result.md ### 2.8 -->
| Phương pháp | 0.25 | 0.50 | 0.75 | Tất cả |
|---|---|---|---|---|
| Rezoug 2025, tốt nhất trong bốn mô hình | 4.70 | 2.93 | 2.65 | 3.43 |
| Rezoug 2025, GAML (trung bình 20 lần chạy) | 0.68 | 0.50 | 0.26 | 0.48 |
| greedy Senju–Toyoda | 5.69 | 3.21 | 1.56 | 3.49 |
| greedy Senju–Toyoda, dừng ở item không vừa | 9.65 | 4.99 | 2.42 | 5.69 |
| **greedy lpdual** | 1.24 | 0.62 | 0.36 | **0.74** |

Ở độ chặt 0.25 và 0.50, greedy Senju–Toyoda khớp kết quả của họ trong phạm vi 0.1 điểm ở 52/90 instance; nếu dừng ở item không vừa thì chỉ khớp 1/90. Điều này củng cố cách hiểu
ở trên. Chọn nghiệm tốt nhất trong bốn mô hình cho gap trung bình gần bằng greedy thuần: greedy kém 0.06 điểm theo trung bình nhưng tốt hơn ở nhiều instance hơn (p = 0.016), nên không kết
luận bên nào hơn. `lpdual` tốt hơn ở 129/135 instance (p = 5e-22). GAML là tìm kiếm lặp và bài không báo thời gian chạy, nên không so được ở cùng thời gian. Chi tiết ở Phụ lục B §2.8.

### 4.3 MKP: GNN so với khoá LP trong cùng core-ILP

**Bảng 6.** `gnn_lp` trừ `lpdual`, cùng thủ tục, 5 seed train, dữ liệu tự sinh m = 5. "±" là độ lệch chuẩn giữa các seed.

<!-- source: docs/mkp_result.md ### 2.5 -->
| Tập | Thủ tục | chênh trung bình ± sd | khoảng [min, max] | seed có p < 0.05 |
|---|---|---|---|---|
| n50 | greedy | −0.00062 ± 0.00021 | [−0.00086, −0.00046] | 0/5 |
| n100 | greedy | −0.00032 ± 0.00017 | [−0.00056, −0.00018] | 2/5 (GNN thua) |
| n50 | core20 | **+0.00023 ± 0.00007** | [+0.00011, +0.00030] | 4/5 |
| n100 | core20 | −0.00004 ± 0.00007 | [−0.00014, +0.00003] | 0/5 |
| n50 | core30 | +0.00005 ± 0.00002 | [+0.00003, +0.00007] | 2/5 |
| n100 | core30 | −0.00002 ± 0.00001 | [−0.00003, −0.00001] | 0/5 |
| n50 | core10 | **+0.00110 ± 0.00027** | [+0.00086, +0.00157] | 5/5 |
| n100 | core10 | **+0.00039 ± 0.00013** | [+0.00029, +0.00062] | 4/5 |
| n50 | core15 | +0.00030 ± 0.00016 | [+0.00014, +0.00056] | 1/5 |
| n100 | core15 | +0.00009 ± 0.00014 | [−0.00013, +0.00023] | 1/5 |
| n50 | core25 | +0.00009 ± 0.00005 | [+0.00002, +0.00016] | 1/5 |
| n100 | core25 | +0.00002 ± 0.00003 | [−0.00004, +0.00003] | 0/5 |

*Lệnh: `src.mkp.seeds`; các dòng core25 dùng `src.mkp.core_highspy`. File: `results/MKP/eval_seeds_m*.json`, `core_highspy_r1.json`. Phụ lục B §2.5.*

**Bảng 7.** Số phép so trên OR-Library mà GNN **kém** `lpdual` có ý nghĩa sau Bonferroni (ngưỡng 5.6e-4 cho 90 phép so). Mỗi ô gồm ba lớp × M = 10, 20, 30.

<!-- source: docs/mkp_result.md ### 2.12 -->
|  | m = 5 | m = 10 | m = 30 |
|---|---|---|---|
| gnn_lp, train m = 5 | 0/9 | 7/9 | 8/9 |
| gnn_lp, train đúng m |  | 2/9 | 0/9 |
| gnn, train m = 5 | 7/9 | 8/9 | 9/9 |
| gnn, train đúng m |  | 7/9 | 8/9 |

*Lệnh: `src.mkp.gnn_orlib`. File: `results/MKP/gnn_orlib_*.json`. Gap từng lớp: Phụ lục B §2.12.*

**Bảng 7b.** `lpdual` và `gnn_lp` (train đúng m, 5 seed) với cùng một ngân sách cố định, sáu bộ test mới, 200 instance mỗi lớp. Hiệu là gap `lpdual` trừ gap `gnn_lp` (điểm %), dương
nghĩa là `gnn_lp` tốt hơn. In đậm: có ý nghĩa sau Bonferroni (ngưỡng 0.0083 cho sáu phép so).

<!-- source: docs/mkp_result.md ### 2.13 -->
| lớp | ngân sách (s) | gap lpdual | gap gnn_lp | hiệu | KTC 95% | p | gnn_lp hơn/kém |
|---|---|---|---|---|---|---|---|
| n = 100, m = 10 | 2 | 0.0534 | 0.0566 | −0.0032 | ±0.0142 | 0.1 | 62/86 |
| n = 250, m = 10 | 2 | 0.0295 | 0.0460 | **−0.0165** | ±0.0073 | 4e-6 | 70/126 |
| n = 500, m = 10 | 2 | 0.0157 | 0.0263 | **−0.0106** | ±0.0036 | 3e-9 | 66/133 |
| n = 100, m = 30 | 5 | 0.0745 | 0.0642 | +0.0103 | ±0.0212 | 0.7 | 61/66 |
| n = 250, m = 30 | 5 | 0.0437 | 0.0497 | −0.0060 | ±0.0131 | 0.02 | 74/110 |
| n = 500, m = 30 | 5 | 0.0248 | 0.0225 | +0.0024 | ±0.0045 | 0.3 | 103/86 |

*Lệnh: `src.mkp.fixed_budget`. File: `results/MKP/fixed_budget_m*.json`. Phụ lục B §2.13.*

**Bảng 7c.** Lặp lại phép so ở Bảng 7b cho m = 10 với mười seed train mới và 200 instance mới mỗi lớp. Seed là đơn vị kiểm định. In đậm: có ý nghĩa sau Bonferroni (ngưỡng 0.0167 cho ba phép so).

<!-- source: docs/mkp_result.md ### 2.14 -->
| lớp | hiệu, trung bình 10 seed | KTC 95% qua seed | p qua seed | số seed có hiệu âm | hiệu, seed kém nhất | hiệu, seed tốt nhất |
|---|---|---|---|---|---|---|
| n = 100, m = 10 | **−0.0269** | ±0.0106 | 3e-4 | 9 | −0.0398 | +0.0087 |
| n = 250, m = 10 | **−0.0288** | ±0.0064 | 3e-6 | 10 | −0.0378 | −0.0079 |
| n = 500, m = 10 | **−0.0174** | ±0.0020 | 9e-9 | 10 | −0.0204 | −0.0104 |

*Lệnh: `src.mkp.fixed_budget`. File: `results/MKP/fixed_budget_m10_run2.json`. Phụ lục B §2.14.*

**Bảng 7d.** Mô hình train ở n = 250 và n = 50, mười seed mỗi loại, cùng ngân sách 2 s, trên 200 instance mới mỗi lớp. `lpdual` được đo năm lần. Hiệu dương nghĩa là vế đầu tốt hơn. In đậm: có ý nghĩa sau Bonferroni (Welch t-test, ngưỡng 0.0167). Khoảng tin cậy chỉ tính dao động qua seed và lần đo, với các instance cố định.

<!-- source: docs/mkp_result.md ### 2.15 -->
| phép so | lớp | hiệu | KTC 95%, cận dưới | KTC 95%, cận trên | p Welch | instance hơn/kém |
|---|---|---|---|---|---|---|
| n = 250 so với lpdual (chính) | n = 100, m = 10 | −0.0045 | −0.0099 | +0.0009 | 0.09 | 54/84 |
| n = 250 so với lpdual (chính) | n = 250, m = 10 | **−0.0116** | −0.0165 | −0.0068 | 4e-4 | 78/114 |
| n = 250 so với lpdual (chính) | n = 500, m = 10 | **−0.0049** | −0.0082 | −0.0017 | 0.008 | 79/118 |
| n = 250 so với n = 50 | n = 100, m = 10 | **+0.0181** | +0.0084 | +0.0277 | 0.001 | 109/50 |
| n = 250 so với n = 50 | n = 250, m = 10 | **+0.0244** | +0.0164 | +0.0324 | 8e-6 | 156/42 |
| n = 250 so với n = 50 | n = 500, m = 10 | **+0.0147** | +0.0108 | +0.0185 | 3e-7 | 167/33 |
| n = 50 so với lpdual (lặp lại §2.14) | n = 100, m = 10 | **−0.0226** | −0.0313 | −0.0139 | 2e-4 | 45/104 |
| n = 50 so với lpdual (lặp lại §2.14) | n = 250, m = 10 | **−0.0360** | −0.0430 | −0.0290 | 1e-6 | 42/151 |
| n = 50 so với lpdual (lặp lại §2.14) | n = 500, m = 10 | **−0.0196** | −0.0221 | −0.0171 | 3e-8 | 41/159 |

*Lệnh: `src.mkp.fixed_budget --repeats 5`. File: `results/MKP/fixed_budget_m10_run4.json`. Phụ lục B §2.15.*

- **Mô hình train ở n = 250 kém ít hơn nhiều, nhưng không hơn `lpdual`.** Mức kém giảm khoảng 80%, 68% và 75% ở n = 100, 250 và 500. Trong lượt này phần còn lại vẫn có ý nghĩa ở n = 250 và 500 (0.012 và 0.005 điểm), nhưng lượt đo lại lớn hơn không xác nhận (Bảng 7e). Ở n = 100, khoảng tin cậy theo instance (±0.0111) chưa loại trừ một lợi thế nhỏ.
  Hai loại mô hình khác nhau cả cỡ train lẫn nguồn nhãn (nhãn n = 250 dựng từ thứ tự `lpdual`), nên chưa tách được phần nào do cỡ train.
- **Lượt đo trước đó cho kết quả khác.** Lượt đầu với cùng mười mô hình n = 250 không thấy khác biệt có ý nghĩa ở n = 250 (+0.0018, p = 0.44) và n = 500 (−0.0023, p = 0.11). Ở n = 100 hiệu nghiêng về GNN (+0.0211), nhưng máy bị chậm trong lớp đó.
  Vì vậy phép so được đo lại với thiết kế mới, commit trước khi sinh dữ liệu mới. Hai lượt không thống nhất, nên có thêm một lượt thứ ba với 500 instance mới mỗi lớp.

**Bảng 7e.** Mô hình train ở n = 250 so với `lpdual` qua ba lượt đo. Khoảng tin cậy và p tính cả dao động giữa mười seed lẫn giữa các instance. Lượt 5 là phép đo chính, thiết kế được commit trước khi sinh dữ liệu. Dòng gộp chứa số liệu đã thấy trước đó. In đậm: p dưới 0.025.

<!-- source: docs/mkp_result.md ### 2.15 -->
| lớp | lượt | số instance | gap lpdual | gap gnn_lp n = 250 | hiệu | KTC 95% hai chiều | p hai chiều | seed hơn/kém |
|---|---|---|---|---|---|---|---|---|
| n = 250, m = 10 | 3 | 200 | 0.0501 | 0.0482 | +0.0018 | ±0.0076 | 0.64 | 8/2 |
| n = 250, m = 10 | 4 | 200 | 0.0406 | 0.0523 | **−0.0116** | ±0.0075 | 0.003 | 0/10 |
| n = 250, m = 10 | 5 (chính) | 500 | 0.0452 | 0.0467 | −0.0014 | ±0.0056 | 0.61 | 6/4 |
| n = 250, m = 10 | 3, 4, 5 | 900 | 0.0453 | 0.0483 | −0.0030 | ±0.0050 | 0.23 | 5/5 |
| n = 500, m = 10 | 3 | 200 | 0.0349 | 0.0372 | −0.0023 | ±0.0059 | 0.44 | 3/7 |
| n = 500, m = 10 | 4 | 200 | 0.0271 | 0.0320 | −0.0049 | ±0.0045 | 0.03 | 0/10 |
| n = 500, m = 10 | 5 (chính) | 500 | 0.0266 | 0.0297 | −0.0031 | ±0.0034 | 0.07 | 2/8 |
| n = 500, m = 10 | 3, 4, 5 | 900 | 0.0286 | 0.0319 | −0.0033 | ±0.0032 | 0.04 | 2/8 |

*Lệnh: `src.mkp.fixed_budget --repeats 2`, rồi `--pool`. File: `results/MKP/fixed_budget_m10_run{3,4,5}.json`. Phụ lục B §2.15.*

- **Không thấy khác biệt có ý nghĩa giữa mô hình n = 250 và `lpdual`.** Đây không phải bằng chứng hai bên bằng nhau: ở n = 500 hiệu âm trong cả ba lượt. Lợi thế của GNN, nếu có, không quá khoảng 0.004 điểm ở n = 250 và 0.0003 điểm ở n = 500 (cận trên của khoảng 95% ở lượt 5).
- **Kết luận cho mô hình n = 50 không đổi** khi tính cả hai nguồn dao động: nó kém `lpdual` ở cả ba lớp m = 10, trong cả hai lượt đo có mười seed (p từ 0.008 xuống; Phụ lục B §2.15, tính sau).
- **Kiểm định tương đương, hậu nghiệm và thăm dò.** Ở lượt 5, chênh lệch trung bình giữa mô hình n = 250 và `lpdual` nằm trong ±0.01 điểm: KTC 90% là [−0.0061; +0.0032] ở n = 250 (p = 0.0019) và [−0.0060; −0.0003] ở n = 500 (p = 0.00017).
  Biên được chọn sau khi thấy kết quả. Ở n = 500 khoảng này nằm hẳn dưới 0, nên một mức kém nhỏ vẫn hợp với số liệu. Với m = 30, tương đương chỉ giữ được ở n = 500 (Phụ lục B §2.16).

- **Kết quả ở m = 10 lặp lại với seed mới.** Lượt đầu, phần kém đến chủ yếu từ hai trong năm seed. Lượt hai, có thiết kế được commit trước khi train, cho `gnn_lp` kém ở cả ba lớp, kể cả n = 100 là lớp mà lượt đầu không thấy khác biệt.
  Mức kém nhỏ: 0.017–0.029 điểm. Phần kém nằm ở cửa sổ core-ILP, không ở greedy (thăm dò, Phụ lục B §2.14).
- **Cùng ngân sách, `gnn_lp` không hơn có ý nghĩa ở lớp nào** và kém có ý nghĩa ở n = 250 và 500 với m = 10. Ở hai lớp này hiệu âm ở cả 5 seed, nhưng chỉ 3/5 seed có p < 0.05 và mức kém dao động từ 0.001 tới 0.033 điểm. Nếu bỏ hai seed kém nhất (tính sau khi thấy số liệu), hiệu còn −0.007 và −0.005, không qua ngưỡng. Bốn lớp còn lại không có
  khác biệt có ý nghĩa; đây không phải bằng chứng hai bên bằng nhau. Khoảng tin cậy còn cho phép `gnn_lp` hơn tới 0.032 điểm ở n = 100, m = 30.
- **Có lợi thế, nhưng nhỏ và không ổn định.** Trên dữ liệu tự sinh m = 5, `gnn_lp` hơn 0.11 và 0.04 điểm phần trăm với M = 10, hơn 0.02 với M = 20 ở n50. Khi train và
  test cùng m = 10 hoặc 30, mức hơn lớn nhất trong core-ILP là 0.13 điểm. Ở greedy thuần, mức hơn lớn nhất có p < 0.05 là 0.21 điểm với m = 10 (p = 0.03, chưa hiệu chỉnh, 3/5 seed);
  với m = 30 là 0.25 điểm nhưng p = 0.1 (Phụ lục B §2.12). Trên bộ test mới, greedy theo `gnn_lp` hơn 0.13 và 0.04 điểm ở n = 100 và 250 với m = 30
  (p khoảng 0.008–0.009, thăm dò, chưa hiệu chỉnh; cả 5 seed cùng chiều). Đây là dấu hiệu cần kiểm tra lại, và lợi thế này không còn thấy rõ sau core-ILP (Phụ lục B §2.13).
- **Cùng M không phải cùng thời gian.** Ở n50 với M = 10, GNN chậm hơn 5–16%, nên một phần của 0.11 điểm là do thời gian. Ngược lại, ở 10.250 và 10.500 với M = 30, tức hai ô GNN thua ở
  dòng "gnn_lp, train đúng m", `gnn_lp` chỉ dùng khoảng một nửa thời gian của `lpdual` (1.6 so với 3.1 s, 1.8 so với 3.6 s). Với M = 30, `lpdual`
  cũng chạm giới hạn 10 s ở 53% instance của 5.500 và 20% của 30.500.
- **Khi `lpdual` bị giới hạn bằng thời gian của `gnn_lp`, không lớp nào khác nhau có ý nghĩa sau Bonferroni.** Chúng tôi đo lại sáu lớp m = 10 và 30 với M = 30, `gnn_lp` train đúng m, và cho `lpdual` đúng thời gian `gnn_lp` đã dùng trên
  từng instance. Sáu phép so được chọn trước lượt đo này, nhưng sau khi đã thấy kết quả cùng M trên chính các instance đó. Ở 10.250 và 10.500, gap là 0.087% so với 0.090% của `lpdual`, và 0.054% so với 0.055%.
- **Ở m = 10, kết luận trên phụ thuộc bên nào bị giới hạn.** Đây là lý do có phép so ở Bảng 7b. Khi không bên nào bị cắt, `lpdual` hơn ở cả ba lớp m = 10 (p ≤ 0.003, tính sau khi thấy số liệu); ở 10.100 hai bên dùng thời gian
  trung bình gần bằng nhau (1.9 so với 1.8 s), còn ở 10.250 và 10.500 `lpdual` dùng gần gấp đôi thời gian. Cửa sổ của `gnn_lp` giải xong nhanh hơn nhưng chứa nghiệm kém hơn.
- **Trên OR-Library, m = 30 có dấu hiệu yếu nghiêng về `gnn_lp`; bộ test mới không xác nhận nó.** Khi `lpdual` bị cắt, p = 0.02 ở 30.100 và 0.01 ở 30.500, chưa hiệu chỉnh; gộp ba lớp là +0.021 điểm, p = 0.001, tính sau khi thấy số liệu.
  Dấu hiệu yếu đi (p = 0.04 và 0.09; gộp 0.01) khi `lpdual` được giữ nghiệm greedy và dùng nốt thời gian dư cho cửa sổ lớn hơn, và không còn khi `lpdual` không bị cắt (p = 0.1–0.8). Ở Bảng 7b, không lớp m = 30 nào khác nhau có ý nghĩa sau hiệu chỉnh.
- **OR-Library không xác nhận lợi thế đó.** Không phép so nào trong 90 phép so cho GNN hơn có ý nghĩa sau hiệu chỉnh. Với 30 instance mỗi lớp, chênh lệch dưới khoảng 0.1 điểm
  ở n = 100 khó phát hiện, nên đây không phải bằng chứng hai khoá bằng nhau.
- **Mô hình phụ thuộc số ràng buộc lúc train.** `gnn_lp` train với m = 5 kém rõ ở m = 10 và 30. Train đúng m xoá phần lớn khoảng cách, trừ m = 10 với M = 30: ở đó nó chỉ thu hẹp 31–63%
  và `gnn_lp` vẫn kém `lpdual` khi so ở cùng M.
- **Không có đặc trưng LP, GNN kém `lpdual`** ở hầu hết phép so, kể cả khi train đúng m.

### 4.4 MKP: core-ILP cổ điển so với HiGHS ở cùng thời gian

**Bảng 8.** Ratio trên dữ liệu tự sinh, trung bình 3 lượt đo. "core" là lpdual+core-ILP.

<!-- source: docs/mkp_result.md ### 2.7 -->
| Tập | M | ms | core | highspy | warm | core − highspy | p | core − warm | p |
|---|---|---|---|---|---|---|---|---|---|
| n50 | 10 | 12 | 0.99231 | 0.98260 | 0.99114 | +0.00971 | 2e-12 | +0.00117 | 0.06 |
| n50 | 15 | 26 | 0.99764 | 0.99631 | 0.99625 | +0.00134 | 5e-4 | +0.00139 | 8e-5 |
| n50 | 20 | 67 | 0.99902 | 0.99802 | 0.99804 | +0.00100 | 4e-6 | +0.00098 | 4e-7 |
| n50 | 25 | 139 | 0.99957 | 0.99865 | 0.99864 | +0.00093 | 4e-7 | +0.00094 | 4e-7 |
| n50 | 30 | 220 | 0.99985 | 0.99895 | 0.99899 | +0.00090 | 8e-8 | +0.00086 | 3e-7 |
| n100 | 10 | 12 | 0.99550 | 0.97238 | 0.99315 | +0.02312 | 1e-34 | +0.00236 | 5e-13 |
| n100 | 15 | 27 | 0.99817 | 0.98011 | 0.99391 | +0.01806 | 7e-33 | +0.00426 | 3e-28 |
| n100 | 20 | 96 | 0.99925 | 0.99761 | 0.99815 | +0.00164 | 2e-16 | +0.00110 | 6e-18 |
| n100 | 25 | 386 | 0.99964 | 0.99916 | 0.99916 | +0.00048 | 2e-10 | +0.00048 | 7e-12 |
| n100 | 30 | 931 | 0.99985 | 0.99935 | 0.99933 | +0.00050 | 2e-13 | +0.00052 | 3e-16 |

*Lệnh: `src.mkp.core_highspy`. File: `results/MKP/core_highspy_r{1,2,3}.json`. Phụ lục B §2.7.*

![ratio theo thời gian](mkp_anytime.png)

**Hình 1.** Khoảng cách trung bình tới tối ưu theo thời gian, cả hai trục log (lượt 2, GNN là seed 0).

**Bảng 9.** Gap (%) trên OR-Library 5.100. Ô có dạng "a / b" là hai lượt đo.

<!-- source: docs/mkp_result.md ### 2.9 -->
| M | giây | core | core đạt tối ưu | highspy | p | warm | p |
|---|---|---|---|---|---|---|---|
| 10 | 0.016 / 0.016 | 0.425 | 1/30 | 3.136 / 3.136 | 3e-6 / 3e-6 | 0.693 / 0.704 | 0.001 / 0.001 |
| 15 | 0.033 / 0.034 | 0.170 | 4/30 | 3.079 / 3.136 | 2e-9 / 2e-9 | 0.693 / 0.693 | 4e-6 / 4e-6 |
| 20 | 0.115 / 0.120 | 0.076 | 11/30 | 0.587 / 0.313 | 0.003 / 0.07 | 0.234 / 0.191 | 0.005 / 0.04 |
| 25 | 0.50 / 0.52 | 0.029 | 19/30 | 0.055 / 0.052 | 0.03 / 0.08 | 0.069 / 0.053 | 0.006 / 0.03 |
| 30 | 1.06 / 1.23 | 0.020 | 21/30 | 0.036 / 0.036 | 0.18 / 0.18 | 0.038 / 0.038 | 0.06 / 0.06 |

**Bảng 10.** Gap (%) trên hai lớp khó hơn.

<!-- source: docs/mkp_result.md ### 2.10 -->
| Lớp | M | giây | core | highspy | p | warm | p |
|---|---|---|---|---|---|---|---|
| 10.100 | 10 | 0.019 / 0.023 | 0.709 | 9.79 / 3.38 | 2e-9 / 2e-9 | 0.925 / 0.925 | 0.004 / 0.004 |
| 10.100 | 15 | 0.043 / 0.056 | 0.417 | 3.38 / 3.19 | 2e-9 / 2e-9 | 0.925 / 0.888 | 6e-6 / 6e-6 |
| 10.100 | 20 | 0.13 / 0.19 | 0.246 | 1.60 / 1.00 | 3e-5 / 9e-4 | 0.547 / 0.412 | 7e-5 / 0.01 |
| 10.100 | 25 | 0.57 / 0.71 | 0.117 | 0.372 / 0.355 | 5e-4 / 6e-4 | 0.257 / 0.239 | 2e-4 / 0.001 |
| 10.100 | 30 | 1.69 / 1.91 | 0.066 | 0.201 / 0.186 | 5e-4 / 6e-4 | 0.189 / 0.190 | 3e-4 / 3e-4 |
| 10.100 | 40 | 6.71 / 6.88 | 0.045 / 0.047 | 0.119 / 0.124 | 0.004 / 0.004 | 0.156 / 0.156 | 7e-4 / 0.001 |
| 5.250 | 10 | 0.021 / 0.019 | 0.258 | 4.86 / 17.9 | 2e-9 / 2e-9 | 0.347 / 0.344 | 0.01 / 0.01 |
| 5.250 | 15 | 0.048 / 0.046 | 0.138 | 1.43 / 1.45 | 2e-9 / 2e-9 | 0.333 / 0.333 | 8e-6 / 8e-6 |
| 5.250 | 20 | 0.23 / 0.36 | 0.072 | 0.603 / 0.354 | 6e-5 / 5e-4 | 0.216 / 0.179 | 2e-5 / 1e-4 |
| 5.250 | 25 | 1.71 / 1.82 | 0.028 | 0.078 / 0.067 | 7e-6 / 7e-6 | 0.082 / 0.077 | 1e-5 / 1e-5 |
| 5.250 | 30 | 6.69 / 6.09 | 0.013 / 0.011 | 0.040 / 0.039 | 2e-4 / 2e-4 | 0.043 / 0.043 | 6e-5 / 5e-5 |
| 5.250 | 40 | 9.95 / 9.81 | 0.035 / 0.032 | 0.029 / 0.028 | 0.22 / 0.24 | 0.027 / 0.026 | 0.37 / 0.25 |

*Lệnh cho bảng 9 và 10: `src.mkp.time_to_opt`. File: `results/MKP/time_to_opt_*_r*.json`. Phụ lục B §2.9 và §2.10. 10.100 có ba lượt; bảng dùng lượt 1 và 3 vì lượt 2
bị nhiễu thời gian, không rõ nguyên nhân. Ở lượt 2, core cũng thắng cả hai bản HiGHS với M = 15–30 (p ≤ 8e-4). Ô 17.9 ở 5.250 cao vì 5/30 instance chưa có nghiệm nào tại thời điểm đó.*

- **Dữ liệu tự sinh:** core-ILP hơn cả hai bản HiGHS ở 19/20 phép so, còn ý nghĩa sau Bonferroni. Ngoại lệ là n50 với M = 10 so với warm (p = 0.06).
  Khi được nhiều thời gian hơn, HiGHS đuổi kịp: ở n50, HiGHS có warm start vượt core với M = 30 (220 ms) khi được khoảng 0.4 s (Phụ lục B §2.7).
- **5.100:** lợi thế chỉ chắc chắn ở M = 10 và 15 (khoảng 15–35 ms). Từ M = 25, HiGHS thường đạt giá trị của core cùng lúc hoặc sớm hơn.
- **10.100 và 5.250:** với M = 15, 25 và 30, core hơn cả hai bản HiGHS sau hiệu chỉnh, tới khoảng 1.8 s và 6.4 s. Ở 5.250 với M = 40, phần lớn bài toán con chạm giới hạn
  10 s và lợi thế không còn.
- **Lợi thế này không cần GNN.** Core-ILP với khoá `gnn_lp` cũng hơn HiGHS, nhưng khoá cổ điển đã đủ (Phụ lục B §2.7).

### 4.5 Ablation: phần nào của core-ILP tạo ra kết quả

**Bảng 11.** Gap (%) của core-ILP với M = 30 khi thay điểm xếp hạng hoặc cửa sổ.

<!-- source: docs/mkp_result.md ### 2.11 -->
|  | M | n50 | n100 | 5.100 | 10.100 | 5.250 |
|---|---|---|---|---|---|---|
| **lpdual** | 30 | **0.015** | **0.015** | **0.020** | **0.066** | **0.011** |
| xlp_rand | 30 | 0.277 | 0.323 | 0.356 | 0.369 | 0.242 |
| scaled | 30 | 0.085 | 0.303 | 0.428 | 0.700 | 0.744 |
| senju_toyoda | 30 | 0.087 | 0.258 | 0.405 | 0.703 | 0.794 |
| random | 30 | 5.94 | 11.83 | 12.21 | 12.01 | 14.79 |
| win_lp | 30 | 0.062 | 0.079 | 0.071 | 0.066 | 0.046 |
| win_rand | 30 | 0.614 | 0.556 | 0.601 | 0.894 | 0.306 |
| lns_rand | 30 | 0.450 | 0.388 | 0.368 | 0.617 | 0.228 |

*Lệnh: `src.mkp.ablation`. File: `results/MKP/ablation.json`. M = 10 và 20: Phụ lục B §2.11.*

`xlp_rand` xếp theo nghiệm LP nhưng phá hoà ngẫu nhiên. `random` dùng điểm ngẫu nhiên. Ba dòng cuối xuất phát từ nghiệm greedy lpdual rồi tối ưu lại một cửa sổ: quanh điểm cắt
(`win_lp`), ngẫu nhiên một lần (`win_rand`), hoặc ngẫu nhiên lặp lại (`lns_rand`).

- **ILP nhỏ không đủ.** Với điểm ngẫu nhiên, gap là 6–17% trên mọi M đã thử.
- **Vị trí cửa sổ quan trọng.** Cửa sổ ngẫu nhiên lặp lại vẫn có gap gấp 5–9 lần cửa sổ quanh điểm cắt với M = 30.
- **Giá đối ngẫu quan trọng.** Chỉ dùng nghiệm LP mà bỏ giá đối ngẫu làm gap tăng 6–22 lần với M = 30.
- **Khoá LP không phải khoá duy nhất dùng được.** Trên dữ liệu tự sinh, core-ILP với `gnn` (không có đặc trưng LP) cũng hơn HiGHS có warm start ở M = 20 và 30, nhưng thua
  ở n100 với M = 10 (Phụ lục B §2.11).

## 5. Thảo luận

**Vì sao mô hình không hơn.** Ở cả hai bài toán, khoá cổ điển đã gần tối ưu ở mức xếp hạng, và phần sai còn lại nằm ở một số ít item quanh điểm cắt. Một bộ chấm điểm cho từng
item không chọn được tổ hợp đúng trong nhóm đó, còn một ILP nhỏ thì chọn được. Đây là cách giải thích phù hợp với Bảng 1, 6 và 11, không phải điều đã được chứng minh.

**Baseline quyết định kết luận.** Ba lần trong dự án, một kết quả có vẻ tốt đã biến mất hoặc yếu đi khi thay baseline: `greedy_dual` bằng `greedy_lpdual`, HiGHS qua scipy bằng highspy có warm
start (lợi thế còn nhưng hẹp hơn), và DP viết bằng vòng lặp Python bằng DP dùng NumPy. Kết quả của Rezoug và cộng sự cho thấy cùng vấn đề ở một bài đã công bố.

**Điều không kết luận được.** Báo cáo này không nói học máy vô ích cho knapsack nói chung. Các mô hình ở đây chấm điểm từng item hoặc quyết định lần lượt từng item, có kích thước nhỏ và train ở n ≤ 100, trừ một cấu hình MKP train ở n = 250.

## 6. Mối đe doạ tính hợp lệ

**Nội tại**

- 0/1 knapsack chỉ có một seed train cho mỗi cấu hình, và RL không được tinh chỉnh siêu tham số. Kết quả kém của DQN và S2V-DQN không nói lên giới hạn của phương pháp.
- Nhãn train và validation của MKP với m = 5 được giải tới gap 1e-4. Hai tập test m = 5 đã được giải lại với gap 0: 6/400 nhãn lệch, nhiều nhất 0.01%. Các bảng vẫn dùng nhãn cũ;
  với nhãn mới, ở Bảng 4 chỉ `lpdual+core30` (0.9999 thành 0.9998) và `greedy_dual` (0.9899 thành 0.9898) đổi, đều ở n100.
- Mọi lượt đo thời gian chạy trên một máy. Bảng 8–10 và các phép so cùng thời gian ở §4.3 đo với 4 tiến trình song song, Bảng 3 và 4 với một tiến trình. Các lượt lặp lại chỉ đo nhiễu thời gian, không phải các lần lặp độc lập.

**Ngoại suy**

- GNN cho MKP chỉ train ở n = 50, trừ một cấu hình n = 250, m = 10. Cấu hình đó chưa được chạy trên OR-Library, nơi n tới 500.
- Phép so cùng ngân sách giữa GNN và `lpdual` (Bảng 7b–7d) chỉ có một ngân sách cho mỗi m và một lịch cửa sổ, và không có lớp m = 5. Chỉ Bảng 7d đo `lpdual` nhiều lần và kiểm tra nhiễu của máy. Mức chênh phụ thuộc seed train. Với m = 30, phép kiểm định chỉ nói về 5 mô hình đã train;
  với m = 10, mười seed mới cho kết luận về quy trình train, trên cùng một tập train.
- Core-ILP mới được so với HiGHS ở ba trong chín lớp OR-Library. Chưa thử solver thương mại như CPLEX hay Gurobi.
- MKP chỉ thử một kiến trúc GNN, nên kết quả không nói về mọi heuristic học máy. Mọi dữ liệu MKP theo một kiểu sinh (Chu–Beasley). 0/1 knapsack mới thử hai họ dữ liệu, n tối đa 210.

**Thống kê**

- Với 90 phép so cùng cửa sổ, Holm cho GNN hơn ở 0 ô và kém ở 59 ô; Benjamini–Hochberg cho 2 và 66. Holm kiểm soát sai lầm toàn họ như Bonferroni, Benjamini–Hochberg chỉ kiểm soát tỉ lệ phát hiện sai. Kết luận
  "không GNN nào hơn có ý nghĩa" ở §4.3 là theo sai lầm toàn họ (Phụ lục B §2.16, tính sau).
- Khi chưa biết tối ưu, mốc tính gap là giá trị tốt nhất đã thấy. Đổi sang cận LP không đổi kết luận của kiểm định nào đã tính lại giữa GNN và `lpdual` (Phụ lục B §2.16).
- Mỗi lớp OR-Library có 30 instance, nên lực kiểm định thấp với chênh lệch nhỏ.
- Các p in trong mọi bảng đều chưa hiệu chỉnh; chỉ số đếm ở Bảng 7 và phần in đậm ở Bảng 7b, 7c và 7d đã hiệu chỉnh. Một số phép so được thêm sau khi thấy dữ liệu.

**So với tài liệu**

- Chúng tôi không chạy lại mã của nhóm Rezoug. Phép so với hai bài của họ dùng số đã công bố.

## 7. Tái lập

- **Môi trường.** `requirements-lock.txt` ghi đúng phiên bản đã dùng (Python 3.14). Lệnh cài nằm trong README.
- **Lệnh đầy đủ** cho từng bảng: Phụ lục A §7 và Phụ lục B, mục "Tái tạo".
- **Kiểm tra số liệu.** `python -m src.mkp.check_tables` tính lại các ô trong bảng §2–2.16 của Phụ lục B từ kết quả đã lưu, trừ số trích từ Rezoug và cộng sự và dòng exact, rồi kiểm tra mọi bảng của báo cáo này trùng với
  phụ lục. Bước thứ hai cũng chạy trong bộ test và không cần `results/`.
- **Phần không được kiểm tra tự động.** Bảng của Phụ lục A được đối chiếu bằng tay với đầu ra của `audit_kp01.py`, `greedy_equivalence.py` và `time_kp01.py`. Các số trong văn xuôi cũng
  không được kiểm tra tự động.
- **Dữ liệu và kết quả đo** (`data/`, `results/`) không nằm trong repo. Dữ liệu sinh lại được từ seed. Số thời gian sẽ khác trên máy khác.

## 8. Kết luận

Trên hai bài toán knapsack đã thử, GNN và RL không hơn khoá tham lam cổ điển mạnh nhất một cách nhất quán. Khoá LP kết hợp một ILP nhỏ quanh điểm cắt cho nghiệm tốt hơn HiGHS ở cùng
thời gian trong phần lớn phạm vi đã đo, và không cần học máy. Ngoại lệ chính là n50 với M = 10, 5.100 từ M = 20 và 5.250 với M = 40. Với bài đã công bố mà chúng tôi đối chiếu số liệu, greedy
thuần trên chính đặc trưng của mô hình có gap trung bình nhỏ hơn mô hình, dưới giả định về bước dựng nghiệm ở §4.2. Một công trình học
máy cho knapsack nên báo cáo ít nhất ba baseline: greedy theo khoá LP, core-ILP cùng cỡ cửa sổ, và solver chính xác ở cùng thời gian.

Hướng tiếp theo: tách ảnh hưởng của cỡ train khỏi nguồn nhãn, train ở n = 500 và m = 30, học cách chọn cửa sổ thay vì xếp hạng mọi item, và đo core-ILP trên sáu lớp OR-Library còn lại.

## Tài liệu tham khảo

1. S. Senju, Y. Toyoda. An Approach to Linear Programming with 0–1 Variables. *Management Science* 15(4):B196–B207, 1968.
2. H. Pirkul. A heuristic solution procedure for the multiconstraint zero-one knapsack problem. *Naval Research Logistics* 34(2):161–172, 1987. (Chỉ đọc thông tin thư mục.)
3. J. Puchinger, G. R. Raidl, U. Pferschy. The Core Concept for the Multidimensional Knapsack Problem. *EvoCOP 2006*, LNCS 3906:195–208. doi 10.1007/11730095_17
4. J. Puchinger, G. R. Raidl, U. Pferschy. The Multidimensional Knapsack Problem: Structure and Algorithms. *INFORMS Journal on Computing* 22(2):250–265, 2010. doi 10.1287/ijoc.1090.0344
5. T. Dokka, A. N. Letchford, M. H. Mansoor. Revisiting surrogate relaxation for the multidimensional knapsack problem. *Operations Research Letters* 50(6):674–678, 2022. doi 10.1016/j.orl.2022.10.003
6. I. Bello và cộng sự. Neural Combinatorial Optimization with Reinforcement Learning. arXiv 1611.09940
7. Y.-D. Kwon và cộng sự. POMO: Policy Optimization with Multiple Optima for Reinforcement Learning. arXiv 2010.16011
8. C. D. Hubbs và cộng sự. OR-Gym: A Reinforcement Learning Library for Operations Research Problems. arXiv 2008.06319
9. A. H. C. Correia, D. E. Worrall, R. Bondesan. Neural Simulated Annealing. *AISTATS 2023*, PMLR 206:4946–4962.
10. M. Narita, R. Kuroiwa, J. C. Beck. Reinforcement Learning-based Heuristics to Guide Domain-Independent Dynamic Programming. arXiv 2503.16371
11. H. Dai, E. B. Khalil và cộng sự. Learning Combinatorial Optimization Algorithms over Graphs. arXiv 1704.01665
12. A. Rezoug, M. Bader-El-Den, D. Boughaci. Application of Supervised Machine Learning Methods on the Multidimensional Knapsack Problem. *Neural Processing Letters* 54:871–890, 2022. doi 10.1007/s11063-021-10662-z
13. S. Bushaj, İ. E. Büyüktahtakın. A K-means Supported Reinforcement Learning Framework to Multi-dimensional Knapsack. *Journal of Global Optimization* 89:655–685, 2024. doi 10.1007/s10898-024-01364-6
14. Tapia-Oñate, Rey. A Hybrid Machine Learning–Metaheuristic Approach to Solving the Quadratic Multidimensional Knapsack Problem. *Mathematics* 14(4):666, 2026. doi 10.3390/math14040666
15. Forrester, Waddell. The quadratic multidimensional knapsack problem: exact, heuristic, and machine learning methods. *Computational Optimization and Applications* 95:413–445, 2026. doi 10.1007/s10589-026-00811-2 (Đọc khoảng 80%.)
16. V. Nair và cộng sự. Solving Mixed Integer Programs Using Neural Networks. arXiv 2012.13349
17. Q. Han và cộng sự. A GNN-Guided Predict-and-Search Framework for Mixed-Integer Linear Programming. arXiv 2302.05636
18. J.-Y. Ding và cộng sự. Accelerating Primal Solution Findings for Mixed Integer Programs Based on Solution Prediction. arXiv 1906.09575
19. Z. Shafi và cộng sự. Graph-SCP: Accelerating Set Cover Problems with Graph Neural Networks. arXiv 2310.07979
20. M. Gasse và cộng sự. Exact Combinatorial Optimization with Graph Convolutional Neural Networks. arXiv 1906.01629
21. M. C. Angelini, F. Ricci-Tersenghi. Modern graph neural networks do worse than classical greedy algorithms in solving combinatorial optimization problems like maximum independent set. *Nature Machine Intelligence* 5:29–31, 2023. doi 10.1038/s42256-022-00589-y
22. M. Böther và cộng sự. What's Wrong with Deep Learning in Tree Search for Combinatorial Optimization. *ICLR 2022*. arXiv 2201.10494
23. Y. Wu, H. Zhao, S. Arora. Unrealized Expectations: Comparing AI Methods vs Classical Algorithms for Maximum Independent Set. *TMLR*, 2026. arXiv 2502.03669
24. G. Yehuda, M. Gabel, A. Schuster. It's Not What Machines Can Learn, It's What We Cannot Teach. *ICML 2020*, PMLR 119:10831–10841.
25. L. Accorsi, A. Lodi, D. Vigo. Guidelines for the computational testing of machine learning approaches to vehicle routing problems. *Operations Research Letters* 50(2):229–234, 2022. doi 10.1016/j.orl.2022.01.018
26. P. C. Chu, J. E. Beasley. A Genetic Algorithm for the Multidimensional Knapsack Problem. *Journal of Heuristics* 4:63–86, 1998. doi 10.1023/A:1009642405419
27. A. Rezoug, M. Bader-El-Den, D. Boughaci. Two-step optimization algorithm operated by heuristic and machine learning methods. *Discrete Mathematics, Algorithms and Applications* 17(7), 2450108, 2025. doi 10.1142/S1793830924501088
