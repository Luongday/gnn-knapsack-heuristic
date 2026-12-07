# MKP: GNN hai phía trên multi-dimensional knapsack

*Ngày: 2026-12-07 · Nhánh: `feat/mkp` · Phần cứng: RTX 5060 Laptop 8 GB, WSL2 4 CPU*

Tiếp nối `docs/negative_result.md` §8, hướng 1. Trên 0/1 knapsack một ràng buộc,
mọi mô hình học được đều hội tụ về Greedy v/w. Câu hỏi ở đây: khi có nhiều ràng
buộc (không còn một tỉ lệ v/w duy nhất), GNN có vượt được các heuristic cổ điển
mạnh nhất không?

## Tóm tắt

1. **MKP có khoảng trống thật.** Greedy theo scaled efficiency kém tối ưu 3.6–4.8%,
   greedy theo dual LP kém 1–2%. Giải chính xác bằng HiGHS mất 0.56 s (n = 50) và
   5.1 s (n = 100) theo median. Trên 0/1 KP, B&B chỉ mất vài ms.
2. **Không có LP features, GNN thua greedy dual** ở mọi tập (0.9726 so với 0.9807 ở n50).
3. **Với LP features, GNN nhỉnh hơn khóa cổ điển tốt nhất một chút, nhưng không ổn định.**
   - Ở greedy: hơn 0.17% (n50) và 0.12% (n100). Chỉ có ý nghĩa thống kê ở n100 (Wilcoxon p = 0.04).
   - Ở core-ILP: hơn 0.05% (n50, p = 0.004) và 0.01% (n100, p = 0.15).
   - Hạng xác suất của mô hình tương quan ρ = 0.98 với dual efficiency. Mô hình chủ
     yếu tái tạo khóa dual, chỉ chỉnh vài item biên.
4. **Phần cải thiện lớn đến từ thủ tục tìm kiếm (core-ILP), không đến từ GNN.**
   Core-ILP cổ điển (khóa dual, cửa sổ 20 item) đạt 0.9988 / 0.9992 trong khoảng
   110–150 ms. Kết quả này vượt HiGHS dừng ở 200 ms (0.9984 / 0.9985). Đây là
   lặp lại bài học "ratio+DP ≈ GNN+DP" của báo cáo trước.

Kết luận: MKP cho GNN một khoảng trống nhỏ có thật, nhưng mức lợi đo được rất
nhỏ (≤ 0.17%) so với lợi ích của một thủ tục tìm kiếm tốt. Đây là kết quả dương
yếu, chưa đủ để khẳng định.

## 1. Thiết lập

### Dữ liệu

Sinh theo Chu & Beasley (1998): w_ij ~ U{1..1000}, c_j = t · Σ_i w_ij,
v_i = Σ_j w_ij / m + 500 · U(0,1). Tightness t xoay vòng {0.25, 0.5, 0.75}.
Tất cả instance được HiGHS (`scipy.optimize.milp`) giải tối ưu có chứng minh.

| Bộ | seed | số instance | n × m | median giải chính xác |
|---|---|---|---|---|
| `data/mkp/train` | 0 | 1000 | 50 × 5 | 0.58 s |
| `data/mkp/val` | 1 | 200 | 50 × 5 | 0.66 s |
| `data/mkp/test_n50` | 2 | 200 | 50 × 5 | 0.56 s |
| `data/mkp/test_n100` | 3 | 200 | 100 × 5 | 5.1 s (max 64 s) |

Thời gian giải chính xác đo khi chạy 4 tiến trình song song, nên hơi bị phóng đại.
m = 10, n = 100 bị loại vì HiGHS chạm giới hạn 60 s ở 4/10 instance thử.

### Solver

- **greedy_se**: greedy theo v_i / Σ_j (w_ij / c_j).
- **greedy_dual**: greedy theo v_i / Σ_j u_j w_ij, với u là nghiệm đối ngẫu LP
  (Pirkul 1987). Đây là "khóa greedy" mạnh của MKP, tương đương v/w ở 0/1 KP.
- **highs@B ms**: HiGHS dừng ở ngân sách B, lấy nghiệm tốt nhất đang có.
- **X+sub20**: ILP chính xác trên 20 item đứng đầu theo khóa X, sau đó lấp greedy.
  Đây là bản MKP của `dp_subset_decode`.
- **X+core20**: ILP chính xác trên cửa sổ 20 item quanh điểm mà greedy theo khóa X
  bắt đầu từ chối. Các item đứng trước cửa sổ được cố định bằng 1. Đây là bài toán
  core cổ điển của MKP.
- **gnn / gnn_lp**: GNN hai phía item–ràng buộc (`src/mkp/gnn.py`), 3 lớp, hidden 64,
  train bằng BCE trên nghiệm tối ưu, khoảng 30 s trên GPU.
  - Đặc trưng item: v_i / max v (và x_lp nếu có `--lp_feats`).
  - Đặc trưng ràng buộc: tightness (và phần cận LP của ràng buộc đó, nếu có LP features).
  - Cạnh: n · w_ij / c_j.
  - Rút kinh nghiệm từ báo cáo trước, mô hình **không** được cho khóa greedy trong đầu vào.

## 2. Kết quả

Ratio = giá trị / tối ưu, trung bình trên 200 instance. Thời gian tính trên mỗi
instance, CPU một luồng, đã gồm cả thời gian giải LP và chạy mô hình.

| Solver | n50 ratio | n50 ms | n100 ratio | n100 ms |
|---|---|---|---|---|
| greedy_se | 0.9519 | 0.1 | 0.9643 | 0.2 |
| greedy_dual | 0.9807 | 1.3 | 0.9899 | 1.4 |
| gnn | 0.9726 | 1.3 | 0.9822 | 1.4 |
| **gnn_lp** | **0.9824** | 2.3 | **0.9910** | 2.3 |
| highs@10ms | 0.9415 | 11.5 | 0.9708 | 11.3 |
| highs@20ms | 0.9834 | 21.7 | 0.9708 | 21.6 |
| lp+sub20 | 0.9899 | 22.8 | 0.9910 | 2.2 |
| gnn_lp+sub20 | 0.9911 | 30.6 | 0.9910 | 3.4 |
| highs@50ms | 0.9971 | 51.7 | 0.9970 | 51.5 |
| highs@200ms | 0.9984 | 197.6 | 0.9985 | 202.0 |
| dual+core20 | 0.9988 | 108.3 | 0.9992 | 147.8 |
| gnn+core20 | 0.9989 | 107.1 | 0.9986 | 141.5 |
| **gnn_lp+core20** | **0.9993** | 115.9 | **0.9993** | 157.3 |
| exact (HiGHS) | 1.0000 | 559 | 1.0000 | 5088 |

### So sánh theo cặp: gnn_lp so với khóa dual, cùng thủ tục

| Tập | Thủ tục | chênh trung bình | thắng | thua | chạm tối ưu (gnn_lp / dual) | Wilcoxon p |
|---|---|---|---|---|---|---|
| n50 | greedy | +0.00165 | 27.5% | 32.0% | 6% / 6% | 0.23 |
| n100 | greedy | +0.00120 | 37.0% | 32.0% | 2% / 1.5% | 0.04 |
| n50 | core20 | +0.00047 | 17.5% | 8.5% | 72% / 63% | 0.004 |
| n100 | core20 | +0.00012 | 32.0% | 23.5% | 39% / 36% | 0.15 |

### Mô hình gần khóa dual đến mức nào

| | ρ với dual efficiency | ρ với x_lp | nghiệm greedy trùng greedy_dual |
|---|---|---|---|
| gnn (n50 / n100) | 0.946 / 0.967 | 0.815 / 0.810 | 12.5% / 5% |
| gnn_lp (n50 / n100) | 0.978 / 0.980 | 0.838 / 0.820 | 40.5% / 31% |

## 3. Diễn giải

- **Mô hình học được gần như chính là khóa dual.** ρ = 0.98 là cùng hiện tượng
  với 0/1 KP (ρ 0.78–0.97 với v/w). Khác biệt là ở MKP, khóa dual cần giải LP.
  Mô hình không có LP features không tự học được khóa này từ hệ số ràng buộc,
  nên thua greedy_dual.
- **Mức lợi nhỏ và không ổn định.** Ở mỗi thủ tục, GNN chỉ có ý nghĩa thống kê ở
  một trong hai kích thước. Mức lợi tuyệt đối ≤ 0.17%, nhỏ hơn nhiều so với
  khoảng cách giữa các thủ tục (greedy → core: 0.9–1.8%).
- **Core-ILP là phát hiện thực dụng nhất.** Một thủ tục cổ điển, không cần học, đã
  vượt HiGHS với ngân sách 200 ms. Ở n100 nó đạt 0.9992 trong khoảng 150 ms, trong
  khi giải chính xác mất 5 s.
- HiGHS có đường anytime dạng bậc thang. Dưới 20 ms, HiGHS chưa có nghiệm tốt
  (ở n100 chỉ 0.971). Vì vậy trong vùng thời gian rất ngắn, heuristic dạng greedy
  vẫn có chỗ đứng.

## 4. Hướng tiếp theo

1. **Tăng độ khó để mở rộng khoảng trống:** m = 10–30, n = 250–500 (như OR-Library
   cb). Ở đó HiGHS không giải chính xác được trong thời gian hợp lý, và core-ILP
   cũng phải dừng sớm. Nhãn train lấy từ nghiệm tốt nhất của HiGHS với giới hạn
   thời gian, hoặc tự giám sát.
2. **Học để chọn core thay vì chọn khóa xếp hạng:** dự đoán item nào cần thả tự do,
   tức chọn cửa sổ, thay vì xếp hạng toàn bộ item.
3. **Neural diving / warm start cho HiGHS:** đo bằng diện tích dưới đường anytime,
   so với core-ILP theo khóa dual. Trên 0/1 KP, báo cáo trước đã chỉ ra rằng phải
   so với baseline tìm kiếm mạnh nhất, không chỉ với greedy.

## Tái tạo

```bash
P=.venv/bin/python
$P -m src.mkp.mkp                       # self-check
$P -m src.mkp.generate data/mkp/train     --count 1000 --n 50  --m 5 --seed 0
$P -m src.mkp.generate data/mkp/val       --count 200  --n 50  --m 5 --seed 1
$P -m src.mkp.generate data/mkp/test_n50  --count 200  --n 50  --m 5 --seed 2
$P -m src.mkp.generate data/mkp/test_n100 --count 200  --n 100 --m 5 --seed 3
$P -m src.mkp.gnn --train data/mkp/train --val data/mkp/val --out results/MKP/gnn_lp.pt --lp_feats
$P -m src.mkp.gnn --train data/mkp/train --val data/mkp/val --out results/MKP/gnn.pt
$P -m src.mkp.evaluate --test_dirs data/mkp/test_n50 data/mkp/test_n100 \
    --models gnn=results/MKP/gnn.pt gnn_lp=results/MKP/gnn_lp.pt \
    --budget_ms 5 10 20 50 200 --top_m 20 --out results/MKP/eval_m20.json
```
