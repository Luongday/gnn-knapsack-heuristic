# MKP: GNN hai phía trên multi-dimensional knapsack

*Ngày: 2026-12-07, hiệu chỉnh 2026-12-21, bổ sung 5 seed, đường ratio–thời gian và HiGHS qua highspy 2026-12-22 · Phần cứng: RTX 5060 Laptop 8 GB, WSL2 16 CPU logic (đo 2026-12-22)*

Tiếp nối `docs/negative_result.md` §8, hướng 1. Trên 0/1 knapsack một ràng buộc,
mọi mô hình học được đều hội tụ về Greedy v/w. Câu hỏi ở đây: khi có nhiều ràng
buộc (không còn một tỉ lệ v/w duy nhất), GNN có vượt được các heuristic cổ điển
mạnh nhất không?

> **Hiệu chỉnh 2026-12-21.** Bản đầu kết luận "dương yếu": GNN có LP features hơn
> khóa dual tới 0.17%. Một vòng phản biện chỉ ra baseline đó yếu hơn mức cần
> thiết (xem §2.1). So với khóa cổ điển đúng, **kết quả là null**. Các số ở §2–2.4
> được đo lại với code đã sửa (`results/MKP/eval_v2_m20.json`, `eval_v2_m30.json`).
>
> **Bổ sung 2026-12-22.** Các số HiGHS ở §2–2.6 gọi HiGHS 1.12.0 qua
> `scipy.optimize.milp`, yếu hơn highspy 1.16.1. §2.7 đo lại với highspy, một luồng, ở cả
> hai phía: core-ILP vẫn thắng ở cùng thời gian, trừ n50 với M = 10 (ngang highspy có
> warm start).

## Tóm tắt

1. **MKP có khoảng trống so với greedy.** Greedy theo scaled efficiency kém tối ưu
   3.6–4.8%, greedy theo khóa LP tốt nhất kém 0.9–1.7%. Giải chính xác bằng HiGHS
   qua scipy mất 0.56 s (n = 50) và 5.1 s (n = 100) theo median. Trên 0/1 KP, B&B chỉ mất vài ms.
2. **Không có LP features, GNN thua mọi khóa LP** (0.9726 so với 0.9832 ở n50, p < 1e-8).
3. **Có LP features, GNN không hơn khóa cổ điển `lpdual`** (greedy theo x_lp, hoà
   thì xếp theo dual efficiency):
   - Ở greedy: thua 0.09% (n50) và 0.02% (n100), không có ý nghĩa (p = 0.25 / 0.27).
   - Ở core20: hơn 0.02% ở n50, lặp lại qua 5 seed train (+0.00023 ± 0.00007,
     4/5 seed có p < 0.05), bằng nhau ở n100 (5/5 seed p > 0.05) (§2.5).
   - Ở core30: không khác biệt ở cả hai kích thước (p = 0.33 / 0.38).
   - Với cửa sổ M = 10, GNN hơn rõ hơn và lặp lại qua 5 seed: +0.11% ở n50 (5/5 seed
     p < 0.05), +0.04% ở n100 (4/5). Một phần lợi thế này có thể do GNN chạy lâu hơn
     1–2 ms. Với M = 15 lợi thế nhỏ và chỉ 1/5 seed có ý nghĩa (§2.5).
4. **Thủ tục tìm kiếm quan trọng hơn mô hình.** Core-ILP cổ điển (khóa lpdual, cửa
   sổ 20 item) đạt 0.9990 / 0.9993 trong 144 / 195 ms. Khoảng cách greedy → core
   (0.8–1.6%) lớn hơn nhiều so với mọi chênh lệch giữa gnn_lp và khóa cổ điển.
5. **So ở cùng thời gian, core-ILP thắng HiGHS.** Với highspy một luồng ở cả hai phía và
   M = 10–30, core-ILP thắng ở 19/20 phép so (p ≤ 0.0011), kể cả khi HiGHS được warm start
   bằng nghiệm greedy (hơn 0.05–0.42% ở n100, 0.09–0.13% ở n50 với M ≥ 15). Ngoại lệ:
   n50/M = 10 ngang highspy warm (p = 0.21). Khi được nhiều thời gian hơn core30, HiGHS
   bắt kịp ở n50 (trung bình khoảng 0.4 s); ở n100 nó vẫn kém sau 1.7 s (§2.7).

Kết luận: trên MKP m = 5, n ≤ 100, GNN hai phía học lại thông tin LP mà nó được
cho làm đầu vào. Ở greedy nó không vượt được khóa xếp hạng dựng thẳng từ chính thông
tin đó. Bên trong core-ILP nó có lợi thế nhỏ nhưng lặp lại được ở n50 (0.02% với
M = 20), lợi thế này giảm khi cửa sổ lớn lên và ở n100 chỉ còn thấy với M = 10. Về thực dụng, đây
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

Về số luồng: torch chạy một luồng (`torch.set_num_threads(1)`). HiGHS qua scipy (§2–2.6)
chạy với số luồng mặc định vì `milp` không có tuỳ chọn này; đo trên 40 instance n50, nó dùng
trung bình 1.3 lõi. Chỉ §2.7 ép HiGHS chạy một luồng.

Ratio = giá trị / tối ưu, trung bình trên 200 instance. Thời gian tính trên mỗi
instance, trên CPU, đã gồm cả thời gian giải LP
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

HiGHS ở đây chạy cấu hình mặc định qua scipy, không warm start. So với highspy và warm
start: xem §2.7.

### 2.4 Mô hình gần khóa dual đến mức nào

| | ρ với dual efficiency | ρ với x_lp | nghiệm greedy trùng greedy_dual |
|---|---|---|---|
| gnn (n50 / n100) | 0.946 / 0.967 | 0.815 / 0.810 | 12.5% / 5% |
| gnn_lp (n50 / n100) | 0.978 / 0.980 | 0.838 / 0.820 | 40.5% / 31% |

### 2.5 Phương sai giữa các seed train

Train thêm 4 seed (`--seed 1..4`, cùng dữ liệu và siêu tham số; seed 0 là mô hình ở
trên). Val greedy ratio của 5 seed: 0.9829–0.9834. Cả 5 được đánh giá trong cùng một
lượt (`results/MKP/eval_seeds_m10.json`, `_m15`, `_m20`, `_m30`). Chênh lệch là
gnn_lp trừ lpdual, cùng thủ tục; "±" là độ lệch chuẩn giữa các seed.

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

- Ở greedy, cả 5 seed đều thua lpdual; ở n100 có 2 seed thua có ý nghĩa.
- Ở n50/core20, cả 5 seed đều hơn và 4/5 có p < 0.05 (p = 0.005–0.015, seed 1 có
  p = 0.57). Kết quả của seed 0 ở §2.2 không phải may mắn của một seed.
- Ở core20 và core30, lợi thế chỉ có ở n50, đúng kích thước train.
- Ở M = 10, cả 5 seed đều hơn ở cả hai kích thước, kể cả n100 mà mô hình không được
  train. Seed 0 là seed tốt nhất ở n100 (+0.00062), nên số một seed ở §2.6 hơi lạc quan.
- Ở M = 15, kết quả của seed 0 (p = 0.002 ở n50, p = 0.03 ở n100) không lặp lại: chỉ
  seed đó có p < 0.05.
- Thời gian core20 của các seed nằm trong khoảng ±5% so với lpdual+core20, nên đây là so
  sánh ở cùng thời gian. Ở core10, GNN chậm hơn 1–2 ms (n50: 19.5–20.8 ms so với
  18.4 ms, tức 6–13%; n100: 1–6%). Nội suy tuyến tính giữa core10 và core15 của lpdual,
  1.7 ms thêm ở n50 đáng giá khoảng +0.0003, nên một phần của +0.0011 là do thời gian.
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

- **Core-ILP thắng HiGHS (qua scipy) ở cùng thời gian ở cả 10 điểm.** Khoảng cách lớn nhất ở
  20–50 ms, khi HiGHS chưa tìm được nghiệm tốt. Ở n50, HiGHS bắt kịp khi được khoảng
  0.6 s (ngân sách 1000 ms, đã chứng minh tối ưu trên nhiều instance: 0.99983 so với
  0.99985 của lpdual+core30 ở 373 ms). Ở n100, HiGHS với 1.8 s (0.99944) vẫn kém
  lpdual+core25 ở 0.55 s (0.99964). Với highspy, xem §2.7.
- **GNN có ích hơn khi cửa sổ nhỏ.** Khi cửa sổ hẹp, thứ tự quanh điểm cắt quan trọng
  hơn, và gnn_lp+core hơn lpdual+core tới 0.1% (n50 core10). Lợi thế giảm dần khi M
  tăng. Sau hiệu chỉnh Bonferroni cho 10 phép so GNN, còn n100/core10 (p = 0.005) và
  n50/core15 (p = 0.02). Với 5 seed (§2.5), M = 10 lặp lại, còn M = 15 thì không.
  M = 25 mới đo với một seed.
- Lợi thế của GNN (≤ 0.1% với seed 0) nhỏ hơn nhiều so với lợi thế của core-ILP so với HiGHS ở
  cùng thời gian (0.06–2.4%).

### 2.7 HiGHS qua highspy, một luồng, có warm start

scipy 1.18.1 đóng gói HiGHS 1.12.0. `highspy` ở đây là 1.16.1, nhận được nghiệm khởi đầu và
chọn được số luồng. `src/mkp/core_highspy.py` dùng highspy ở **cả hai phía**, gap 0, một
luồng. Trên từng instance:

- `core`: lpdual+coreM, bài toán con giải bằng highspy.
- `highspy`: highspy giải toàn bài toán, cho đúng thời gian mà `core` vừa dùng.
- `warm`: như trên, khởi đầu từ nghiệm greedy_lpdual. Thời gian greedy trừ vào ngân sách.
- `warm@B`: warm start với ngân sách cố định B ms.

Dữ liệu: `results/MKP/core_highspy.json` (có thời gian thật của mọi lần chạy).

| Tập | M | ms | core | highspy | warm | core − highspy | p | core − warm | p |
|---|---|---|---|---|---|---|---|---|---|
| n50 | 10 | 14 | 0.99231 | 0.98406 | 0.99151 | +0.00825 | 5e-9 | +0.00080 | 0.21 |
| n50 | 15 | 28 | 0.99764 | 0.99644 | 0.99632 | +0.00120 | 0.0011 | +0.00132 | 2e-4 |
| n50 | 20 | 73 | 0.99902 | 0.99795 | 0.99794 | +0.00108 | 1e-6 | +0.00108 | 7e-8 |
| n50 | 25 | 155 | 0.99957 | 0.99860 | 0.99864 | +0.00098 | 4e-7 | +0.00093 | 1e-6 |
| n50 | 30 | 243 | 0.99985 | 0.99896 | 0.99900 | +0.00089 | 6e-8 | +0.00085 | 4e-7 |
| n100 | 10 | 14 | 0.99550 | 0.97238 | 0.99315 | +0.02312 | 1e-34 | +0.00236 | 5e-13 |
| n100 | 15 | 28 | 0.99817 | 0.98067 | 0.99396 | +0.01751 | 7e-33 | +0.00421 | 4e-28 |
| n100 | 20 | 98 | 0.99925 | 0.99756 | 0.99813 | +0.00170 | 6e-17 | +0.00112 | 3e-18 |
| n100 | 25 | 398 | 0.99964 | 0.99915 | 0.99916 | +0.00049 | 3e-10 | +0.00048 | 1e-11 |
| n100 | 30 | 984 | 0.99985 | 0.99936 | 0.99936 | +0.00049 | 5e-13 | +0.00049 | 1e-15 |

- **Core-ILP thắng ở 19/20 phép so**, và cả 19 còn ý nghĩa sau hiệu chỉnh Bonferroni (× 20).
  Ở n50/M = 10, nó không khác biệt có ý nghĩa so với warm start.
- **Warm start chỉ giúp khi thời gian rất ngắn:** n50/M = 10 (+0.0075) và n100/M = 10, 15
  (+0.021, +0.013), đều p < 1e-11. Các điểm còn lại không khác highspy thường (p ≥ 0.08).
- HiGHS thường vượt giới hạn thời gian khoảng 1 ms, vì dựng mô hình nằm ngoài
  `time_limit`. Sai lệch này có lợi cho HiGHS.
- Ratio của core bằng đúng bản giải bằng scipy trên mọi instance; thư viện chỉ đổi thời gian.

HiGHS có warm start theo ngân sách cố định:

| B (ms) | n50 ratio | n50 ms | n100 ratio | n100 ms |
|---|---|---|---|---|
| 20 | 0.99538 | 21 | 0.99315 | 21 |
| 50 | 0.99769 | 51 | 0.99748 | 51 |
| 100 | 0.99827 | 100 | 0.99853 | 101 |
| 200 | 0.99895 | 190 | 0.99894 | 201 |
| 500 | 0.99959 | 346 | 0.99925 | 492 |
| 1000 | 0.99993 | 415 | 0.99942 | 943 |
| 2000 | 0.99998 | 453 | 0.99963 | 1695 |

- **n50:** HiGHS bắt kịp khi được nhiều thời gian hơn. warm@1000 (415 ms) ngang core30
  (243 ms) với p = 0.13; warm@2000 (453 ms) hơn 0.014% (p = 0.003), và giải xong trước giới
  hạn ở 98.5% instance (median 354 ms).
- **n100:** warm@2000 (1.7 s) vẫn kém core30 (0.98 s) 0.022% (p = 3e-5).

Lưu ý khi đọc số:
- Đo với 4 tiến trình song song trên 8 lõi vật lý. So với chạy một tiến trình (24 instance
  n50), thời gian tăng 1–16%, gần đều giữa các phương pháp. Mọi phép so theo cặp nằm trong
  cùng một tiến trình.
- Không so ms ở đây với §2–2.6, vì khác thư viện, số luồng và cách chạy.
- Mặc định highspy chạy nhiều luồng (đo được khoảng 3.2 lõi). Một lượt đo trước trong ngày
  (`anytime_warm_n*.json`) mắc lỗi này và giải core bằng scipy, nên không dùng ở đây.

## 3. Diễn giải

- **Mô hình học được gần như chính là khóa LP.** ρ = 0.98 với dual efficiency, cùng
  hiện tượng với 0/1 KP (ρ 0.78–0.97 với v/w). Mô hình không có LP features không
  tự học được khóa này từ hệ số ràng buộc. Mô hình có LP features chỉ học lại cách
  dùng x_lp mà một khóa lexsort một dòng đã làm được.
- **Lợi thế đo được rất nhỏ.** Ở greedy GNN không hơn. Trong core-ILP, lợi thế trung bình
  qua seed ≤ 0.11%. Nó lặp lại ở core10 (cả hai kích thước) và ở n50/core20, và nhỏ hơn nhiều so với
  khoảng cách giữa các thủ tục (greedy → core: 0.8–1.6%). Lưu ý: so theo cặp không
  bị ảnh hưởng bởi gap 1e-4 của nhãn, vì hai phương pháp chia cho cùng một giá trị
  tối ưu.
- **Core-ILP là phát hiện thực dụng nhất.** Một thủ tục cổ điển, không cần học, vượt HiGHS
  ở cùng thời gian, kể cả highspy có warm start (§2.7). Ở n100 nó đạt 0.9998 trong khoảng
  1 s. Ở n50 lợi thế chỉ có trước khi HiGHS giải xong cả bài toán (khoảng 0.4 s).
- **Cách gọi solver đổi được kết luận.** Hai lượt đo trong cùng ngày, lệch phiên bản HiGHS
  hoặc số luồng giữa hai phía, đã cho kết luận khác ở n50. Phải cố định cả hai.
- HiGHS qua scipy có đường anytime dạng bậc thang: dưới 20 ms nó chưa có nghiệm tốt (ở n100
  chỉ 0.971). Warm start bằng greedy lấp khoảng trống này (0.9932 ở n100 với 20 ms).

### Giới hạn còn lại

- 5 seed train cho M = 10, 15, 20 và 30; M = 25 mới đo một seed.
- Chỉ m = 5, n ∈ {50, 100}, train trên n50; chưa thử OR-Library cb (n tới 500, m tới 30).
- Bảng §2 và §2.3–2.6 cùng hình `mkp_anytime.png` dùng HiGHS qua scipy, số luồng mặc định,
  nên đánh giá thấp HiGHS. gnn_lp+core chưa đo lại với highspy.
- Mỗi phép đo thời gian ở §2.6–2.7 chạy một lượt; chưa đo dao động giữa các lượt.
- Nhãn tối ưu của dữ liệu đang có chỉ đúng tới gap 1e-4.

## 4. Hướng tiếp theo

1. **Tăng độ khó để mở rộng khoảng trống:** m = 10–30, n = 250–500 (như OR-Library
   cb). Ở đó HiGHS không giải chính xác được trong thời gian hợp lý, và core-ILP
   cũng phải dừng sớm. Nhãn train lấy từ nghiệm tốt nhất của HiGHS với giới hạn
   thời gian, hoặc tự giám sát.
2. **Học để chọn core thay vì chọn khóa xếp hạng:** dự đoán item nào cần thả tự do,
   tức chọn cửa sổ, thay vì xếp hạng toàn bộ item.
3. **Neural diving / warm start cho HiGHS:** đo bằng diện tích dưới đường anytime.
   Baseline phải là highspy có warm start từ greedy_lpdual (§2.7), không phải HiGHS qua
   scipy. Trên 0/1 KP, báo cáo trước đã chỉ ra rằng phải so với baseline tìm kiếm mạnh
   nhất, không chỉ với greedy.

## Tái tạo

```bash
P=.venv/bin/python
$P -m src.mkp.mkp                       # self-check
$P -m pytest tests/test_mkp.py -q       # 92 test, CPU, < 15 s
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
for W in 10 15 20 30; do
  $P -m src.mkp.evaluate --test_dirs data/mkp/test_n50 data/mkp/test_n100 --models $M \
      --budget_ms 200 --top_m $W --out results/MKP/eval_seeds_m$W.json
done
$P -m src.mkp.seeds results/MKP/eval_seeds_m{10,15,20,30}.json
for n in 50 100; do   # khoảng 25 / 40 phút
  $P -m src.mkp.anytime --test_dirs data/mkp/test_n$n --models gnn_lp=results/MKP/gnn_lp.pt \
      --out results/MKP/anytime_n$n.json
done
$P -m src.mkp.anytime --plot docs/mkp_anytime.png \
    --inputs results/MKP/anytime_n50.json results/MKP/anytime_n100.json
```

HiGHS qua highspy (§2.7, cần `highspy==1.16.1` để khớp số), khoảng 10 phút:

```bash
$P -m src.mkp.core_highspy --test_dirs data/mkp/test_n50 data/mkp/test_n100
```

`eval_v2_m*.json` lưu ratio từng instance (`per_instance`) và các phép so theo cặp
(`paired`). Bảng §2.3 tính từ `per_instance`. Dữ liệu sinh ở trên dùng gap 0, nên
có thể khác chút ít so với dữ liệu gốc (gap 1e-4).
