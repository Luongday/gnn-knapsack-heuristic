# MKP: GNN hai phía trên multi-dimensional knapsack

*Ngày: 2026-12-07, hiệu chỉnh 2026-12-21, bổ sung 5 seed và đường ratio–thời gian 2026-12-22 · Phần cứng: RTX 5060 Laptop 8 GB, WSL2 4 CPU*

Tiếp nối `docs/negative_result.md` §8, hướng 1. Trên 0/1 knapsack một ràng buộc,
mọi mô hình học được đều hội tụ về Greedy v/w. Câu hỏi ở đây: khi có nhiều ràng
buộc (không còn một tỉ lệ v/w duy nhất), GNN có vượt được các heuristic cổ điển
mạnh nhất không?

> **Hiệu chỉnh 2026-12-21.** Bản đầu kết luận "dương yếu": GNN có LP features hơn
> khóa dual tới 0.17%. Một vòng phản biện chỉ ra baseline đó yếu hơn mức cần
> thiết (xem §2.1). So với khóa cổ điển đúng, **kết quả là null**. Mọi số dưới đây
> được đo lại với code đã sửa (`results/MKP/eval_v2_m20.json`, `eval_v2_m30.json`).

## Tóm tắt

1. **MKP có khoảng trống so với greedy.** Greedy theo scaled efficiency kém tối ưu
   3.6–4.8%, greedy theo khóa LP tốt nhất kém 0.9–1.7%. Giải chính xác bằng HiGHS
   mất 0.56 s (n = 50) và 5.1 s (n = 100) theo median. Trên 0/1 KP, B&B chỉ mất vài ms.
2. **Không có LP features, GNN thua mọi khóa LP** (0.9726 so với 0.9832 ở n50, p < 1e-8).
3. **Có LP features, GNN không hơn khóa cổ điển `lpdual`** (greedy theo x_lp, hoà
   thì xếp theo dual efficiency):
   - Ở greedy: thua 0.09% (n50) và 0.02% (n100), không có ý nghĩa (p = 0.25 / 0.27).
   - Ở core20: hơn 0.02% ở n50, lặp lại qua 5 seed train (+0.00023 ± 0.00007,
     4/5 seed có p < 0.05), bằng nhau ở n100 (5/5 seed p > 0.05) (§2.5).
   - Ở core30: không khác biệt ở cả hai kích thước (p = 0.33 / 0.38).
   - Với cửa sổ nhỏ (M = 10–15) GNN hơn rõ hơn, tới 0.1%, nhưng mới đo một seed (§2.6).
4. **Thủ tục tìm kiếm mới là phần có giá trị.** Core-ILP cổ điển (khóa lpdual, cửa
   sổ 20 item) đạt 0.9990 / 0.9993 trong 144 / 195 ms, hơn HiGHS dừng ở 200 ms
   (0.9983 / 0.9983) có ý nghĩa thống kê (p = 3e-4 / 1e-16).
5. **So ở cùng thời gian, core-ILP vẫn thắng HiGHS** ở mọi cửa sổ M = 10–30, trên cả
   hai kích thước (p ≤ 0.02, đa số p < 1e-6). Trên đường ratio–thời gian, core-ILP
   nằm dưới HiGHS từ 20 ms tới 0.4 s (n50) và 1.3 s (n100) (§2.6).

Kết luận: trên MKP m = 5, n ≤ 100, GNN hai phía học lại thông tin LP mà nó được
cho làm đầu vào. Ở greedy nó không vượt được khóa xếp hạng dựng thẳng từ chính thông
tin đó. Bên trong core-ILP nó có lợi thế nhỏ nhưng lặp lại được ở n50 (0.02% với
M = 20), lợi thế này giảm khi cửa sổ lớn lên và gần như mất ở n100. Về thực dụng, đây
vẫn là kết quả null: chênh lệch nhỏ hơn nhiều so với khác biệt giữa các thủ tục,
cùng bài học với 0/1 KP.

## 1. Thiết lập

### Dữ liệu

Sinh theo Chu & Beasley (1998): w_ij ~ U{1..1000}, c_j = t · Σ_i w_ij,
v_i = Σ_j w_ij / m + 500 · U(0,1). Tightness t xoay vòng {0.25, 0.5, 0.75}.
Tất cả instance được HiGHS (`scipy.optimize.milp`) giải với gap mặc định 1e-4,
nên "tối ưu" lưu trong dữ liệu có thể thiếu tối đa 0.01%: một số ratio trong
bảng vượt 1 (cao nhất 1.0001). Từ 2026-12-21, `solve_exact` dùng `mip_rel_gap = 0`,
nhưng dữ liệu chưa sinh lại.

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
  (Pirkul 1987).
- **greedy_lpdual**: greedy theo x_lp của LP relaxation, hoà thì xếp theo dual
  efficiency (`lp_dual_key`). Đây là khóa cổ điển mạnh nhất ở đây (§2.1).
- **highs@B ms**: HiGHS dừng ở ngân sách B, lấy nghiệm tốt nhất đang có.
- **X+subM**: ILP chính xác trên M item đứng đầu theo khóa X, sau đó lấp greedy.
  Đây là bản MKP của `dp_subset_decode`.
- **X+coreM**: ILP chính xác trên cửa sổ M item quanh điểm mà greedy theo khóa X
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
instance, CPU một luồng (`torch.set_num_threads(1)`), đã gồm cả thời gian giải LP
và chạy mô hình. Cả hai cửa sổ M = 20 và M = 30 đều được báo cáo; không chọn M
theo tập test.

| Solver | n50 ratio | n50 ms | n100 ratio | n100 ms |
|---|---|---|---|---|
| greedy_se | 0.9519 | 0.2 | 0.9643 | 0.3 |
| greedy_dual | 0.9807 | 1.8 | 0.9899 | 2.1 |
| **greedy_lpdual** | **0.9832** | 1.4 | **0.9913** | 1.6 |
| gnn | 0.9726 | 1.2 | 0.9822 | 1.3 |
| gnn_lp | 0.9824 | 2.7 | 0.9910 | 2.9 |
| highs@10ms | 0.9381 | 11.6 | 0.9708 | 11.9 |
| highs@20ms | 0.9710 | 22.7 | 0.9708 | 22.2 |
| highs@50ms | 0.9969 | 52.1 | 0.9933 | 52.7 |
| highs@200ms | 0.9983 | 200.3 | 0.9983 | 202.6 |
| lp+sub20 | 0.9899 | 29.8 | 0.9910 | 3.0 |
| gnn_lp+sub20 | 0.9911 | 39.2 | 0.9910 | 4.1 |
| dual+core20 | 0.9988 | 141.5 | 0.9992 | 185.1 |
| **lpdual+core20** | **0.9990** | 144.2 | **0.9993** | 194.9 |
| gnn_lp+core20 | 0.9993 | 149.6 | 0.9993 | 198.1 |
| lp+sub30 | 0.9946 | 128.7 | 0.9927 | 18.1 |
| gnn_lp+sub30 | 0.9962 | 185.3 | 0.9923 | 19.6 |
| lpdual+core30 | 0.9998 | 392.7 | 0.9999 | 1570.6 |
| gnn_lp+core30 | 0.9999 | 384.8 | 0.9998 | 1486.5 |
| exact (HiGHS) | 1.0000 | 559 | 1.0000 | 5088 |

Ở n100, 20 item đầu theo x_lp luôn vừa túi, nên các dòng `+sub20` ở n100 chỉ là
greedy (ILP không làm gì). Thời gian core-ILP tăng so với bản đầu (108 → 141 ms ở
n50) vì bài toán con giờ được giải với gap 0.

### 2.1 Vì sao khóa dual không đủ

Dual efficiency là v_i / Σ_j u_j w_ij. Theo complementary slackness, mọi item có
x_lp lẻ đều có khóa này bằng đúng 1 (đo trên 997 item lẻ của test_n50: sai lệch tối đa 4e-12).
Vậy thứ tự của chính các item quyết định điểm cắt greedy chỉ do nhiễu float quyết
định. GNN có LP features được cho x_lp làm đầu vào, nên học được cách phá hoà mà
greedy_dual thiếu. Khóa `lpdual` dùng thẳng x_lp và giải quyết việc này không cần
học: hơn greedy_dual 0.25% (n50, p = 0.006) và 0.14% (n100, p = 0.003).

### 2.2 So sánh theo cặp: gnn_lp so với khóa cổ điển, cùng thủ tục

| Tập | Thủ tục | Baseline | chênh trung bình | thắng | thua | Wilcoxon p |
|---|---|---|---|---|---|---|
| n50 | greedy | lpdual | −0.00086 | 16.5% | 25.0% | 0.25 |
| n100 | greedy | lpdual | −0.00022 | 15.5% | 21.5% | 0.27 |
| n50 | core20 | lpdual | +0.00030 | 15.5% | 8.0% | 0.015 |
| n100 | core20 | lpdual | +0.00003 | 25.5% | 29.0% | 0.94 |
| n50 | core30 | lpdual | +0.00004 | 3.5% | 1.5% | 0.33 |
| n100 | core30 | lpdual | −0.00002 | 14.0% | 8.5% | 0.38 |
| n50 | greedy | dual | +0.00165 | 27.5% | 32.0% | 0.23 |
| n100 | greedy | dual | +0.00120 | 37.0% | 32.0% | 0.04 |
| n50 | core20 | dual | +0.00047 | 17.5% | 8.5% | 0.004 |
| n100 | core20 | dual | +0.00012 | 32.0% | 23.5% | 0.15 |

Bốn dòng cuối là các số của bản đầu (đo lại, khớp). Chúng so với baseline yếu.
Trong 6 phép so với lpdual, chỉ n50/core20 có p < 0.05; với hiệu chỉnh Bonferroni
(× 6) thì p = 0.09.

### 2.3 Core-ILP so với HiGHS dừng sớm

| Tập | So sánh | chênh trung bình | thắng | thua | Wilcoxon p |
|---|---|---|---|---|---|
| n50 | lpdual+core20 vs highs@200ms | +0.00076 | 32.5% | 15.5% | 3e-4 |
| n100 | lpdual+core20 vs highs@200ms | +0.00094 | 63.5% | 9.5% | 1e-16 |

HiGHS ở đây chạy cấu hình mặc định qua scipy, không warm start. Một HiGHS được
seed bằng nghiệm greedy có thể thu hẹp khoảng cách này; chưa đo.

### 2.4 Mô hình gần khóa dual đến mức nào

| | ρ với dual efficiency | ρ với x_lp | nghiệm greedy trùng greedy_dual |
|---|---|---|---|
| gnn (n50 / n100) | 0.946 / 0.967 | 0.815 / 0.810 | 12.5% / 5% |
| gnn_lp (n50 / n100) | 0.978 / 0.980 | 0.838 / 0.820 | 40.5% / 31% |

### 2.5 Phương sai giữa các seed train

Train thêm 4 seed (`--seed 1..4`, cùng dữ liệu và siêu tham số; seed 0 là mô hình ở
trên). Val greedy ratio của 5 seed: 0.9829–0.9834. Cả 5 được đánh giá trong cùng một
lượt (`results/MKP/eval_seeds_m20.json`, `eval_seeds_m30.json`). Chênh lệch là
gnn_lp trừ lpdual, cùng thủ tục; "±" là độ lệch chuẩn giữa các seed.

| Tập | Thủ tục | chênh trung bình ± sd | khoảng [min, max] | seed có p < 0.05 |
|---|---|---|---|---|
| n50 | greedy | −0.00062 ± 0.00021 | [−0.00086, −0.00046] | 0/5 |
| n100 | greedy | −0.00032 ± 0.00017 | [−0.00056, −0.00018] | 2/5 (GNN thua) |
| n50 | core20 | **+0.00023 ± 0.00007** | [+0.00011, +0.00030] | 4/5 |
| n100 | core20 | −0.00004 ± 0.00007 | [−0.00014, +0.00003] | 0/5 |
| n50 | core30 | +0.00005 ± 0.00002 | [+0.00003, +0.00007] | 2/5 |
| n100 | core30 | −0.00002 ± 0.00001 | [−0.00003, −0.00001] | 0/5 |

- Ở greedy, cả 5 seed đều thua lpdual; ở n100 có 2 seed thua có ý nghĩa.
- Ở n50/core20, cả 5 seed đều hơn và 4/5 có p < 0.05 (p = 0.005–0.015, seed 1 có
  p = 0.57). Kết quả của seed 0 ở §2.2 không phải may mắn của một seed.
- Lợi thế đó chỉ có ở n50, đúng kích thước train, và nhỏ dần khi cửa sổ lớn lên.
- Thời gian core20 của các seed nằm trong ±5% so với lpdual+core20, nên đây là so
  sánh ở cùng thời gian.
- Các seed dùng chung tập test, nên p của 5 seed không độc lập; không gộp chúng thành
  một p.

### 2.6 Đường ratio–thời gian

`src/mkp/anytime.py` chạy, trên từng instance:
- HiGHS với ngân sách 5–2000 ms,
- lpdual+coreM và gnn_lp+coreM (seed 0) với mọi M ∈ {10, 15, 20, 25, 30},
- `highs=lpdual+coreM`: HiGHS được cho đúng thời gian mà lpdual+coreM dùng trên
  chính instance đó. Đây là so sánh theo cặp ở cùng thời gian.

Mọi M đã chạy đều được báo cáo. Dữ liệu: `results/MKP/anytime_n50.json`,
`anytime_n100.json`.

![ratio theo thời gian](mkp_anytime.png)

Trục y là 1 − ratio (khoảng cách trung bình tới tối ưu), cả hai trục log.

| Tập | Thủ tục | ms | lpdual+core | HiGHS cùng thời gian | chênh | p | gnn_lp+core − lpdual+core | p |
|---|---|---|---|---|---|---|---|---|
| n50 | core10 | 21 | 0.99231 | 0.97852 | +0.01379 | 2e-16 | +0.00100 | 0.024 |
| n50 | core15 | 50 | 0.99764 | 0.99700 | +0.00065 | 0.020 | +0.00056 | 0.002 |
| n50 | core20 | 124 | 0.99902 | 0.99801 | +0.00102 | 1e-6 | +0.00030 | 0.015 |
| n50 | core25 | 242 | 0.99957 | 0.99844 | +0.00114 | 2e-9 | +0.00008 | 0.33 |
| n50 | core30 | 373 | 0.99985 | 0.99879 | +0.00106 | 3e-9 | +0.00004 | 0.33 |
| n100 | core10 | 20 | 0.99550 | 0.97147 | +0.02403 | 1e-34 | +0.00062 | 5e-4 |
| n100 | core15 | 49 | 0.99817 | 0.99302 | +0.00515 | 5e-21 | +0.00023 | 0.030 |
| n100 | core20 | 159 | 0.99925 | 0.99826 | +0.00099 | 7e-17 | +0.00003 | 0.94 |
| n100 | core25 | 547 | 0.99964 | 0.99902 | +0.00062 | 4e-14 | +0.00003 | 0.27 |
| n100 | core30 | 1257 | 0.99985 | 0.99929 | +0.00056 | 1e-17 | −0.00002 | 0.38 |

Cột ms là thời gian trung bình của lpdual+core. p95 lớn hơn nhiều (n100 core30: 2.9 s),
vì bài toán con khó dần theo M.

- **Core-ILP thắng HiGHS ở cùng thời gian ở cả 10 điểm.** Khoảng cách lớn nhất ở
  20–50 ms, khi HiGHS chưa tìm được nghiệm tốt. Ở n50, HiGHS bắt kịp khi được khoảng
  0.6 s (ngân sách 1000 ms, đã chứng minh tối ưu trên nhiều instance: 0.99983 so với
  0.99985 của lpdual+core30 ở 373 ms). Ở n100, HiGHS với 1.8 s (0.99944) vẫn kém
  lpdual+core25 ở 0.55 s (0.99964).
- **GNN có ích hơn khi cửa sổ nhỏ.** Khi cửa sổ hẹp, thứ tự quanh điểm cắt quan trọng
  hơn, và gnn_lp+core hơn lpdual+core tới 0.1% (n50 core10). Lợi thế giảm dần khi M
  tăng. Sau hiệu chỉnh Bonferroni cho 10 phép so GNN, còn n100/core10 (p = 0.005) và
  n50/core15 (p = 0.02). Các điểm M = 10, 15, 25 mới đo với một seed.
- Lợi thế của GNN (≤ 0.1%) nhỏ hơn nhiều so với lợi thế của core-ILP so với HiGHS ở
  cùng thời gian (0.06–2.4%).

## 3. Diễn giải

- **Mô hình học được gần như chính là khóa LP.** ρ = 0.98 với dual efficiency, cùng
  hiện tượng với 0/1 KP (ρ 0.78–0.97 với v/w). Mô hình không có LP features không
  tự học được khóa này từ hệ số ràng buộc. Mô hình có LP features chỉ học lại cách
  dùng x_lp mà một khóa lexsort một dòng đã làm được.
- **Lợi thế đo được rất nhỏ.** Ở greedy GNN không hơn. Trong core-ILP, lợi thế
  ≤ 0.1%, lặp lại qua seed ở n50/core20 nhưng không ở n100, và nhỏ hơn nhiều so với
  khoảng cách giữa các thủ tục (greedy → core: 0.8–1.6%). Lưu ý: so theo cặp không
  bị ảnh hưởng bởi gap 1e-4 của nhãn, vì hai phương pháp chia cho cùng một giá trị
  tối ưu.
- **Core-ILP là phát hiện thực dụng nhất.** Một thủ tục cổ điển, không cần học, vượt
  HiGHS mặc định với ngân sách 200 ms. Ở n100 nó đạt 0.9993 trong khoảng 195 ms,
  trong khi giải chính xác mất 5 s.
- HiGHS có đường anytime dạng bậc thang. Dưới 20 ms, HiGHS chưa có nghiệm tốt
  (ở n100 chỉ 0.971). Vì vậy trong vùng thời gian rất ngắn, heuristic dạng greedy
  vẫn có chỗ đứng.

### Giới hạn còn lại

- 5 seed train cho M = 20 và 30; các điểm M = 10, 15, 25 trên đường ratio–thời gian
  mới đo một seed.
- Chỉ m = 5, n ∈ {50, 100}, train trên n50; chưa thử OR-Library cb (n tới 500, m tới 30).
- HiGHS chạy cấu hình mặc định, không warm start; đường ratio–thời gian của nó có
  thể tốt hơn nếu được seed bằng nghiệm greedy.
- Nhãn tối ưu của dữ liệu đang có chỉ đúng tới gap 1e-4.

## 4. Hướng tiếp theo


1. **Tăng độ khó để mở rộng khoảng trống:** m = 10–30, n = 250–500 (như OR-Library
   cb). Ở đó HiGHS không giải chính xác được trong thời gian hợp lý, và core-ILP
   cũng phải dừng sớm. Nhãn train lấy từ nghiệm tốt nhất của HiGHS với giới hạn
   thời gian, hoặc tự giám sát.
2. **Học để chọn core thay vì chọn khóa xếp hạng:** dự đoán item nào cần thả tự do,
   tức chọn cửa sổ, thay vì xếp hạng toàn bộ item.
3. **Neural diving / warm start cho HiGHS:** đo bằng diện tích dưới đường anytime,
   so với core-ILP theo khóa lpdual. Trên 0/1 KP, báo cáo trước đã chỉ ra rằng phải
   so với baseline tìm kiếm mạnh nhất, không chỉ với greedy.

## Tái tạo

```bash
P=.venv/bin/python
$P -m src.mkp.mkp                       # self-check
$P -m pytest tests/test_mkp.py -q       # 86 test, CPU, < 15 s
$P -m src.mkp.generate data/mkp/train     --count 1000 --n 50  --m 5 --seed 0
$P -m src.mkp.generate data/mkp/val       --count 200  --n 50  --m 5 --seed 1
$P -m src.mkp.generate data/mkp/test_n50  --count 200  --n 50  --m 5 --seed 2
$P -m src.mkp.generate data/mkp/test_n100 --count 200  --n 100 --m 5 --seed 3
$P -m src.mkp.gnn --train data/mkp/train --val data/mkp/val --out results/MKP/gnn_lp.pt --lp_feats
$P -m src.mkp.gnn --train data/mkp/train --val data/mkp/val --out results/MKP/gnn.pt
for M in 20 30; do
  $P -m src.mkp.evaluate --test_dirs data/mkp/test_n50 data/mkp/test_n100 \
      --models gnn=results/MKP/gnn.pt gnn_lp=results/MKP/gnn_lp.pt \
      --budget_ms 5 10 20 50 200 --top_m $M --out results/MKP/eval_v2_m$M.json
done
```

Phương sai giữa seed và đường ratio–thời gian (§2.5–2.6):

```bash
for s in 1 2 3 4; do
  $P -m src.mkp.gnn --train data/mkp/train --val data/mkp/val --lp_feats --seed $s \
      --out results/MKP/gnn_lp_s$s.pt
done
M="gnn_lp_s0=results/MKP/gnn_lp.pt"; for s in 1 2 3 4; do M="$M gnn_lp_s$s=results/MKP/gnn_lp_s$s.pt"; done
for W in 20 30; do
  $P -m src.mkp.evaluate --test_dirs data/mkp/test_n50 data/mkp/test_n100 --models $M \
      --budget_ms 200 --top_m $W --out results/MKP/eval_seeds_m$W.json
done
$P -m src.mkp.seeds results/MKP/eval_seeds_m20.json results/MKP/eval_seeds_m30.json
for n in 50 100; do   # khoảng 25 / 40 phút, chạy song song được
  $P -m src.mkp.anytime --test_dirs data/mkp/test_n$n --models gnn_lp=results/MKP/gnn_lp.pt \
      --out results/MKP/anytime_n$n.json
done
$P -m src.mkp.anytime --plot docs/mkp_anytime.png \
    --inputs results/MKP/anytime_n50.json results/MKP/anytime_n100.json
```

`eval_v2_m*.json` lưu ratio từng instance (`per_instance`) và các phép so theo cặp
(`paired`). Bảng §2.3 tính từ `per_instance`. Dữ liệu sinh ở trên dùng gap 0, nên
có thể khác chút ít so với dữ liệu gốc (gap 1e-4).
