# MKP: GNN hai phía trên multi-dimensional knapsack

*Phụ lục B của [báo cáo chính](bao_cao.md).*

*Ngày: 2026-12-07, hiệu chỉnh 2026-12-21, bổ sung 5 seed, đường ratio–thời gian và HiGHS qua highspy 2026-12-22, GNN trên OR-Library 2026-12-30, kiểm toán số liệu và phép so cùng ngân sách 2026-12-31 · Phần cứng: RTX 5060 Laptop 8 GB, WSL2 16 CPU logic (đo 2026-12-22)*

Tiếp nối `docs/negative_result.md` §8, hướng 1. Trên 0/1 knapsack một ràng buộc,
không mô hình học được nào hơn Greedy v/w một cách nhất quán. Câu hỏi ở đây: khi có nhiều ràng
buộc (không còn một tỉ lệ v/w duy nhất), GNN có vượt được các heuristic cổ điển
mạnh nhất không?

> **Hiệu chỉnh 2026-12-21.** Bản đầu kết luận "dương yếu": GNN có LP features hơn
> khóa dual tới 0.17%. Một vòng phản biện chỉ ra baseline đó yếu hơn mức cần
> thiết (xem §2.1). So với khóa cổ điển đúng, **kết quả là null**. Các số ở §2–2.4
> được đo lại với code đã sửa (`results/MKP/eval_v2_m20.json`, `eval_v2_m30.json`).
>
> **Bổ sung 2026-12-22.** Các số HiGHS ở §2–2.6 gọi HiGHS 1.12.0 qua
> `scipy.optimize.milp`, yếu hơn highspy 1.16.1. §2.7 đo lại với highspy, một luồng, ở cả
> hai phía và lặp lại 3 lượt: core-ILP vẫn thắng ở cùng thời gian, trừ n50 với M = 10
> (không khác biệt có ý nghĩa so với highspy có warm start).
>
> **Kiểm toán 2026-12-31.** 1085 ô trong các bảng §2–2.12 (chưa kể bảng thêm hôm nay ở §2.11) được tính lại từ kết quả đã lưu
> (`src/mkp/check_tables.py`): 16 ô lệch một đơn vị ở chữ số cuối do làm tròn, đã sửa. Nhãn của bốn tập test được giải lại với gap 0 (§1). Một
> nhận định được sửa: không chỉ khoá LP-dual mới cho core-ILP lợi thế trước HiGHS (§2.11). Kết luận null không đổi.

## Tóm tắt

1. **MKP có khoảng trống so với greedy.** Greedy theo scaled efficiency kém tối ưu
   3.6–4.8%, greedy theo khóa LP tốt nhất kém 0.9–1.7%. Giải chính xác bằng HiGHS
   qua scipy mất 0.56 s (n = 50) và 5.1 s (n = 100) theo median. Trên 0/1 KP tương quan yếu, B&B chỉ mất vài ms.
2. **Không có LP features, GNN thua mọi khóa LP** (ở n50: 0.9726 so với
   0.9832 của `lpdual`, p = 4e-9, và 0.9807 của `greedy_dual`, p = 8e-6; ở n100 p < 1e-16 với cả hai).
3. **Có LP features, GNN không hơn khóa cổ điển `lpdual`** (greedy theo x_lp, hoà
   thì xếp theo dual efficiency):
   - Ở greedy: thua 0.09% (n50) và 0.02% (n100), không có ý nghĩa (p = 0.25 / 0.27).
   - Ở core20: hơn 0.02% ở n50, lặp lại qua 5 seed train (+0.00023 ± 0.00007,
     4/5 seed có p < 0.05), bằng nhau ở n100 (5/5 seed p > 0.05) (§2.5).
   - Ở core30: không khác biệt ở cả hai kích thước (p = 0.33 / 0.38).
   - Với cửa sổ M = 10, GNN hơn rõ hơn và lặp lại qua 5 seed: +0.11% ở n50 (5/5 seed
     p < 0.05), +0.04% ở n100 (4/5). Một phần lợi thế này có thể do GNN chạy lâu hơn
     0.5–2 ms. Với M = 15 và M = 25 lợi thế nhỏ, không quá 1/5 seed có ý nghĩa (§2.5).
4. **Thủ tục tìm kiếm quan trọng hơn mô hình.** Core-ILP cổ điển (khóa lpdual, cửa
   sổ 20 item) đạt 0.9990 / 0.9993 trong 144 / 195 ms. Khoảng cách greedy → core
   (0.8–1.6%) lớn hơn nhiều so với mọi chênh lệch giữa gnn_lp và khóa cổ điển.
5. **So ở cùng thời gian, core-ILP thắng HiGHS.** Với highspy một luồng ở cả hai phía và
   M = 10–30, core-ILP thắng ở 19/20 phép so, trong cả 3 lượt đo (p < 0.001), kể cả khi
   HiGHS được warm start bằng nghiệm greedy (hơn 0.05–0.43% ở n100, 0.09–0.14% ở n50 với
   M ≥ 15). Ngoại lệ: n50/M = 10 so với highspy warm (p = 0.06). Khi được nhiều thời gian
   hơn core30, HiGHS vượt lên ở n50 (trung bình khoảng 0.4 s); ở n100 nó vẫn kém sau
   1.7 s (§2.7).
6. **Trên OR-Library, mô hình học của Rezoug et al. (2022) không hơn greedy thuần trên chính
   đặc trưng của nó.** Greedy Senju–Toyoda có gap trung bình 3.39% trên 270 instance, mô hình
   học tốt nhất của họ 3.93%, `lpdual` 0.73% (§2.8).
7. **Trên OR-Library 5.100, lợi thế của core-ILP chỉ chắc chắn ở khoảng 15–35 ms.** HiGHS một luồng
   tìm ra nghiệm tối ưu sau 0.3 s (median) và chứng minh tối ưu sau 3.4–3.6 s. Với core30
   (khoảng 1 s), core-ILP không còn hơn HiGHS có ý nghĩa thống kê (§2.9).
8. **Trên hai lớp khó hơn, lợi thế đó kéo dài tới vài giây.** Với core30, core-ILP hơn HiGHS cùng
   thời gian ở 10.100 (gap 0.066% so với 0.19%, khoảng 1.8 s) và 5.250 (0.012% so với 0.04%,
   khoảng 6.4 s). HiGHS chỉ chứng minh xong 10/30 và 3/30 instance trong 30 s (§2.10).
9. **Lợi thế đó cần cả một khoá tốt lẫn ILP nhỏ.** Core-ILP với điểm ngẫu nhiên kém tối ưu 6–17%.
   Cửa sổ ngẫu nhiên lặp lại trong cùng thời gian còn gap gấp 5–9 lần cửa sổ LP (M = 30), và kém
   HiGHS warm start. Bỏ giá đối ngẫu, chỉ giữ x_lp, làm gap tăng 6–22 lần (M = 30). Khoá LP-dual là khoá tốt nhất đã thử,
   nhưng không phải khoá duy nhất đủ tốt: trên dữ liệu tự sinh, khoá của GNN không có LP features cũng thắng HiGHS ở
   M = 20 và 30, và thua ở n100 với M = 10 (§2.11).
10. **Trên OR-Library, không GNN nào hơn `lpdual` có ý nghĩa sau Bonferroni** (9 lớp, 5 seed, 90 phép so).
    GNN có LP features kém rõ khi m lúc chạy khác lúc train. Khi train đúng m, nó không khác lpdual có ý nghĩa
    ở m = 30; ở m = 10 nó kém hơn khi M = 20–30. GNN không có LP features kém rõ ở hầu hết các lớp. Trên dữ liệu
    cùng phân phối (n = 50, m = 10 và 30), GNN có LP features hơn 0.10–0.13 điểm % ở 2/4 ô core-ILP (§2.12).
    Các kết quả này so ở cùng cỡ cửa sổ. Với M = 30, khi `lpdual` chỉ được dùng thời gian của `gnn_lp` train đúng m, không lớp nào
    trong sáu lớp m = 10 và 30 khác nhau có ý nghĩa sau Bonferroni. Khi `lpdual` được chạy hết cửa sổ, nó vẫn hơn ở cả ba lớp m = 10 (§2.12).
11. **Với cùng một ngân sách cố định trên sáu bộ test mới (200 instance mỗi lớp), `gnn_lp` không hơn `lpdual` có ý nghĩa ở lớp nào** và kém có ý nghĩa ở
    hai lớp: n = 250 và 500 với m = 10 (0.017 và 0.011 điểm %). Ở m = 30 không lớp nào khác nhau có ý nghĩa sau Bonferroni. Thiết kế được cố định trước khi chạy (§2.13).
    Lặp lại với mười seed train mới và dữ liệu mới, `gnn_lp` kém có ý nghĩa ở cả ba lớp m = 10 (0.017–0.029 điểm %), kể cả khi lấy seed làm đơn vị (§2.14).
    Trong một lượt đo sau, mô hình train ở n = 250 với nhãn dựng từ thứ tự `lpdual` có mức kém nhỏ hơn 68–80% so với mô hình n = 50. Lượt lớn nhất của mô hình này (500 instance mới mỗi lớp, n = 250 và 500)
    không thấy nó khác `lpdual` có ý nghĩa: −0.0014 ±0.0056 và −0.0031 ±0.0034 điểm %. Nó không hơn có ý nghĩa ở phép so dùng được nào (§2.15).
    Tính sau: ở lượt đó chênh lệch trung bình nằm trong ±0.01 điểm % (kiểm định tương đương, biên chọn sau khi thấy kết quả, §2.16).

Kết luận: trên MKP, GNN hai phía có LP features học lại thông tin LP mà nó được
cho làm đầu vào. Ở greedy nó không hơn chắc chắn khóa xếp hạng dựng thẳng từ chính thông
tin đó. Bên trong core-ILP nó có lợi thế nhỏ, lặp lại qua các seed, ở một số cỡ cửa sổ trên dữ liệu
cùng phân phối (không quá 0.13 điểm %), nhưng lợi thế này không được xác nhận trên OR-Library. Phép so cùng ngân sách ở §2.13 bắt đầu từ cửa sổ 30, nên
không kiểm tra trực tiếp lợi thế ở cửa sổ nhỏ; ở đó `gnn_lp` cũng không hơn có ý nghĩa. GNN không có LP features không
học được khoá LP: nó nằm giữa `scaled` và lpdual. Về thực dụng, đây vẫn là kết quả null:
chênh lệch nhỏ hơn nhiều so với khác biệt giữa các thủ tục, cùng bài học với 0/1 KP.

## 1. Thiết lập

### Dữ liệu

Sinh theo Chu & Beasley (1998): w_ij ~ U{1..1000}, c_j = t · Σ_i w_ij,
v_i = Σ_j w_ij / m + 500 · U(0,1). Tightness t xoay vòng {0.25, 0.5, 0.75}.
Tất cả instance được HiGHS (`scipy.optimize.milp`) giải với gap mặc định 1e-4,
nên "tối ưu" lưu trong dữ liệu có thể thiếu tối đa 0.01%: một số ratio trong
bảng vượt 1 (cao nhất 1.0001). Từ 2026-12-21, `solve_exact` dùng `mip_rel_gap = 0`,
nhưng dữ liệu chưa sinh lại.

Ngày 2026-12-31, bốn tập test (n50, n100, n50_m10, n50_m30; 800 instance) được giải lại với gap 0 bằng
`src/mkp/check_labels.py`. Cả 800 đều được chứng minh tối ưu. Nhãn cũ thấp hơn tối ưu ở 1/200 instance n50
và 5/200 instance n100 (nhiều nhất 0.01%), và đúng hoàn toàn ở hai tập m = 10 và 30. Nếu dùng nhãn mới,
ratio trung bình giảm không quá 2e-6: trong `eval_v2_m20.json` và `eval_v2_m30.json` chỉ hai số đổi ở chữ số
thứ tư, đều ở n100 (`greedy_dual` 0.9899 thành 0.9898, `lpdual+core30` 0.9999 thành 0.9998), và không phép so
nào với lpdual đổi phía của ngưỡng p = 0.05. Các bảng vẫn dùng nhãn cũ. Nhãn train và val với m = 5 chưa
được giải lại.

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
  - `gnn` không được cho khóa greedy nào trong đầu vào. `gnn_lp` thì được cho gần đủ: x_lp là khóa chính của
    lpdual, còn phần cận LP của ràng buộc cho biết giá đối ngẫu (sai khác một hệ số chung).

## 2. Kết quả

Về số luồng: torch chạy một luồng (`torch.set_num_threads(1)`). HiGHS qua scipy (§2–2.6)
chạy với số luồng mặc định vì `milp` không có tuỳ chọn này; đo trên 40 instance n50, nó dùng
trung bình 1.3 lõi. Chỉ §2.7 (và hai dòng core25 ở §2.5) dùng highspy một luồng.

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
lượt (`results/MKP/eval_seeds_m10.json`, `_m15`, `_m20`, `_m30`). Hai dòng core25 lấy từ
lượt 1 của §2.7 (highspy). Chênh lệch là gnn_lp trừ lpdual, cùng thủ tục; "±" là độ lệch chuẩn giữa các seed.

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

- Ở greedy, cả 5 seed đều thua lpdual; ở n100 có 2 seed thua có ý nghĩa.
- Ở n50/core20, cả 5 seed đều hơn và 4/5 có p < 0.05 (p = 0.005–0.015, seed 1 có
  p = 0.57). Kết quả của seed 0 ở §2.2 không phải may mắn của một seed.
- Ở core20 và core30, lợi thế chỉ có ở n50, đúng kích thước train.
- Ở M = 10, cả 5 seed đều hơn ở cả hai kích thước, kể cả n100 mà mô hình không được
  train. Seed 0 là seed tốt nhất ở n100 (+0.00062), nên số một seed ở §2.6 hơi lạc quan.
- Ở M = 15, kết quả của seed 0 (p = 0.002 ở n50, p = 0.03 ở n100) không lặp lại: chỉ
  seed đó có p < 0.05. Ở M = 25, cả 5 seed đều dương ở n50 nhưng chỉ 1/5 có ý nghĩa; ở n100
  không có lợi thế.
- Thời gian core20 của các seed nằm trong khoảng ±5% so với lpdual+core20, nên đây là so
  sánh ở cùng thời gian. Ở core10, GNN chậm hơn 1–2 ms (n50: 19.5–20.8 ms so với
  18.4 ms, tức 6–13%; n100: 1–6%). Nội suy tuyến tính giữa core10 và core15 của lpdual,
  1.7 ms thêm ở n50 đáng giá khoảng +0.0003, nên một phần của +0.0011 là do thời gian.
  Đo bằng highspy (§2.7, cả 3 lượt), GNN chậm hơn 0.6–1.9 ms ở n50 (5–16%) và 0.5–1.5 ms ở
  n100 (4–12%); ratio không đổi.
- Các seed dùng chung tập test, nên p của 5 seed không độc lập; không gộp chúng thành
  một p.

**Trung bình 5 seed so với hai baseline (thêm 2026-12-31, sau khi thấy các số trên, không hiệu chỉnh).** Lấy trung bình ratio qua 5 seed
cho từng instance rồi mới chạy Wilcoxon, như ở §2.12. Đơn vị là instance.

| Tập | Thủ tục | Baseline | chênh trung bình | thắng | thua | Wilcoxon p |
|---|---|---|---|---|---|---|
| n50 | greedy | dual | +0.00189 | 31.5% | 37.0% | 0.20 |
| n100 | greedy | dual | +0.00110 | 37.0% | 35.5% | 0.07 |
| n50 | greedy | lpdual | −0.00062 | 20.0% | 31.5% | 0.17 |
| n100 | greedy | lpdual | −0.00032 | 18.0% | 31.5% | 0.01 |
| n50 | core10 | lpdual | +0.00110 | 46.0% | 26.5% | 7e-4 |
| n100 | core10 | lpdual | +0.00039 | 44.5% | 36.0% | 0.03 |
| n50 | core15 | lpdual | +0.00030 | 34.0% | 26.0% | 0.06 |
| n100 | core15 | lpdual | +0.00009 | 40.5% | 41.5% | 0.7 |
| n50 | core20 | lpdual | +0.00023 | 19.0% | 17.0% | 0.1 |
| n100 | core20 | lpdual | −0.00004 | 32.5% | 43.0% | 0.2 |
| n50 | core30 | lpdual | +0.00005 | 5.0% | 4.0% | 0.3 |
| n100 | core30 | lpdual | −0.00002 | 16.0% | 21.0% | 0.9 |

- Ở greedy, chênh so với `dual` dương ở cả 5 seed và cả hai tập, nhưng trung bình 5 seed không đạt p < 0.05 ở tập nào. So với `lpdual`, chênh đổi
  dấu: âm ở cả 5 seed và cả hai tập, p = 0.01 ở n100. Vậy baseline đổi chiều của chênh lệch, không phải biến một kết quả có ý nghĩa thành không có ý nghĩa.
- Trong core-ILP, chỉ M = 10 có p < 0.05 ở phép kiểm định này. Ở n50/core20, 4/5 seed có p < 0.05 nhưng trung bình 5 seed thì không (p = 0.1).

### 2.6 Đường ratio–thời gian, HiGHS qua scipy

`src/mkp/anytime.py` chạy, trên từng instance:
- HiGHS với ngân sách 5–2000 ms,
- lpdual+coreM và gnn_lp+coreM (seed 0) với mọi M ∈ {10, 15, 20, 25, 30},
- `highs=lpdual+coreM`: HiGHS được cho đúng thời gian mà lpdual+coreM dùng trên
  chính instance đó. Đây là so sánh theo cặp ở cùng thời gian.

Mọi M đã chạy đều được báo cáo. Dữ liệu: `results/MKP/anytime_n50.json`,
`anytime_n100.json`. Hình ở §2.7 vẽ từ số đo bằng highspy.

| Tập | Thủ tục | ms | lpdual+core | HiGHS cùng thời gian | chênh | p | gnn_lp+core − lpdual+core | p |
|---|---|---|---|---|---|---|---|---|
| n50 | core10 | 21 | 0.99231 | 0.97852 | +0.01379 | 2e-16 | +0.00100 | 0.024 |
| n50 | core15 | 50 | 0.99764 | 0.99700 | +0.00065 | 0.020 | +0.00056 | 0.002 |
| n50 | core20 | 124 | 0.99902 | 0.99801 | +0.00102 | 1e-6 | +0.00030 | 0.015 |
| n50 | core25 | 242 | 0.99957 | 0.99844 | +0.00114 | 2e-9 | +0.00008 | 0.33 |
| n50 | core30 | 373 | 0.99985 | 0.99879 | +0.00106 | 3e-9 | +0.00004 | 0.33 |
| n100 | core10 | 20 | 0.99550 | 0.97147 | +0.02403 | 1e-34 | +0.00062 | 5e-4 |
| n100 | core15 | 48 | 0.99817 | 0.99302 | +0.00515 | 5e-21 | +0.00023 | 0.030 |
| n100 | core20 | 159 | 0.99925 | 0.99826 | +0.00099 | 7e-17 | +0.00003 | 0.94 |
| n100 | core25 | 546 | 0.99964 | 0.99902 | +0.00062 | 4e-14 | +0.00003 | 0.27 |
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
- Lợi thế của GNN (≤ 0.1% với seed 0) nhỏ hơn nhiều so với lợi thế của core-ILP so với HiGHS ở
  cùng thời gian (0.06–2.4%).

### 2.7 HiGHS qua highspy, một luồng, có warm start

scipy 1.18.1 đóng gói HiGHS 1.12.0. `highspy` ở đây là 1.16.1, nhận được nghiệm khởi đầu và
chọn được số luồng. `src/mkp/core_highspy.py` dùng highspy ở **cả hai phía**, gap 0, một
luồng. Trên từng instance:

- `core`: lpdual+coreM, bài toán con giải bằng highspy.
- `highspy`: highspy giải toàn bài toán, cho đúng thời gian mà `core` vừa dùng.
- `warm`: như trên, khởi đầu từ nghiệm greedy_lpdual. Thời gian greedy trừ vào ngân sách.
- `gnn_lp+core`: như `core` nhưng cửa sổ lấy từ điểm của GNN.
- `highspy@B`, `warm@B`: không và có warm start, ngân sách cố định B ms.

Toàn bộ được đo 3 lượt (`results/MKP/core_highspy_r1.json`, `_r2`, `_r3`, có thời gian thật
của mọi lần chạy). Lượt 1 chạy cả 5 seed GNN; lượt 2 và 3 chỉ chạy seed 0. Trong bảng, ratio
và ms là trung bình 3 lượt; p tính từ trung bình 3 lượt của từng instance.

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

- **Core-ILP thắng ở 19/20 phép so, trong cả 3 lượt.** p lớn nhất của 19 phép so này trong
  một lượt là 9e-4, nên tất cả còn ý nghĩa sau hiệu chỉnh Bonferroni (× 20). Ở n50/M = 10,
  core hơn warm start 0.12% nhưng không có ý nghĩa (p = 0.06–0.07 ở từng lượt).
- **Warm start chỉ giúp rõ khi thời gian rất ngắn:** n50/M = 10 (+0.0085) và n100/M = 10, 15
  (+0.021, +0.014), đều p < 1e-14. Ở n100/M = 20 nó hơn 0.0005 (p = 0.06). Các điểm còn lại
  không khác highspy thường (p ≥ 0.4).
- Ratio của core bằng đúng bản giải bằng scipy trên mọi instance; thư viện chỉ đổi thời gian.

![ratio theo thời gian](mkp_anytime.png)

Hình vẽ từ lượt 2, GNN là seed 0. Trục y là 1 − ratio (khoảng cách trung bình tới tối ưu,
chặn dưới ở 1e-5), cả hai trục log.

HiGHS theo ngân sách cố định (trung bình 3 lượt; ms là của warm):

| B (ms) | n50 highspy | n50 warm | n50 ms | n100 highspy | n100 warm | n100 ms |
|---|---|---|---|---|---|---|
| 5 | 0.96911 | 0.98910 | 6 | 0.97227 | 0.99315 | 6 |
| 10 | 0.97119 | 0.98910 | 11 | 0.97257 | 0.99315 | 11 |
| 20 | 0.99578 | 0.99604 | 21 | 0.97257 | 0.99315 | 21 |
| 50 | 0.99773 | 0.99777 | 51 | 0.99764 | 0.99768 | 51 |
| 100 | 0.99844 | 0.99842 | 99 | 0.99845 | 0.99855 | 101 |
| 200 | 0.99908 | 0.99898 | 188 | 0.99897 | 0.99896 | 201 |
| 500 | 0.99975 | 0.99962 | 330 | 0.99924 | 0.99926 | 492 |
| 1000 | 0.99998 | 0.99997 | 386 | 0.99944 | 0.99943 | 939 |
| 2000 | 1.00000 | 1.00000 | 411 | 0.99969 | 0.99965 | 1673 |

- **n50:** HiGHS vượt core30 (0.99985, 220 ms) khi được nhiều thời gian hơn. warm@1000
  (386 ms) hơn 0.012% (p = 0.01), warm@2000 (411 ms) hơn 0.015% (p = 0.001) và giải xong
  trước giới hạn ở ít nhất 99.5% instance (median khoảng 320 ms).
- **n100:** ở ngân sách 2000 ms (1.7 s), cả hai bản HiGHS vẫn kém core30 (0.93 s): highspy
  không warm start kém 0.016% (p = 0.004), warm kém 0.020% (p = 4e-5). Cả hai ngang core25
  (0.39 s, p ≥ 0.36).

**GNN bên trong core, đo bằng highspy.** So với lpdual+core, chênh lệch là của §2.5: lặp lại
ở M = 10 (cả hai kích thước) và ở n50/M = 20, giảm dần khi M lớn lên. Để so với HiGHS có warm
start, một lượt riêng cho HiGHS đúng thời gian mà gnn_lp+core vừa dùng trên từng instance
(`results/MKP/core_highspy_gnn.json`, 5 seed; "±" là độ lệch chuẩn giữa các seed):

| M | n50: gnn_lp+core − warm | seed có p < 0.05 | n100: gnn_lp+core − warm | seed có p < 0.05 |
|---|---|---|---|---|
| 10 | +0.00153 ± 0.00053 | 3/5 | +0.00274 ± 0.00013 | 5/5 |
| 15 | +0.00150 ± 0.00010 | 5/5 | +0.00422 ± 0.00012 | 5/5 |
| 20 | +0.00125 ± 0.00011 | 5/5 | +0.00109 ± 0.00005 | 5/5 |
| 25 | +0.00099 ± 0.00009 | 5/5 | +0.00052 ± 0.00004 | 5/5 |
| 30 | +0.00077 ± 0.00006 | 5/5 | +0.00046 ± 0.00002 | 5/5 |

Ở 9 điểm ngoài n50/M = 10, p ≤ 9e-6 với mọi seed; lpdual+core cũng thắng ở cả 9 điểm đó, nên
lợi thế so với HiGHS đến từ core-ILP, không cần GNN. Ở n50/M = 10, cả 5 seed đều hơn nhưng chỉ
3/5 có ý nghĩa: kết quả tại điểm này chưa chắc chắn, giống lpdual+core.

Lưu ý khi đọc số:
- **Dao động giữa 3 lượt nhỏ.** 3 lượt dùng cùng 200 instance và chạy liền nhau, nên chúng chỉ
  đo nhiễu thời gian, không phải 3 lần lặp độc lập. Ratio của core giống hệt. Thời gian trung
  bình của core lệch không quá 2.6% (n50) và 5.5% (n100). Ratio của HiGHS ở cùng thời gian lệch không quá
  0.00014, trừ n50/M = 10 không warm start (0.0006).
- HiGHS thường vượt giới hạn thời gian 0.5–1 ms, vì dựng mô hình nằm ngoài `time_limit`.
  Sai lệch này có lợi cho HiGHS. Lần vượt lớn nhất trong 3 lượt là 39 ms (ngân sách 2000 ms).
- Đo với 4 tiến trình song song trên 8 lõi vật lý. So với chạy một tiến trình (24 instance
  n50), thời gian tăng 1–16%, gần đều giữa các phương pháp. Mọi phép so theo cặp nằm trong
  cùng một tiến trình.
- Không so ms ở đây với §2–2.6, vì khác thư viện, số luồng và cách chạy.
- Bản công bố trước trong ngày (`core_highspy.json`, một lượt) tính cả thời gian import
  highspy vào lần gọi đầu của mỗi tiến trình. Nay mỗi tiến trình chạy nháp một lần trước khi
  đo. Ngoài ra, cả lượt đó chậm hơn khoảng 6–10% (trung vị trên từng instance, đã bỏ 8
  instance đầu), nên import không giải thích hết khác biệt. Kết luận 19/20 không đổi. Phép so
  warm@1000 với core30 ở n50 nhạy với tốc độ máy: p = 0.13 ở lượt cũ, 0.005–0.014 ở 3 lượt mới.
- Mặc định highspy chạy nhiều luồng (đo được khoảng 3.2 lõi). Một lượt đo trước trong ngày
  (`anytime_warm_n*.json`) mắc lỗi này và giải core bằng scipy, nên không dùng ở đây.

### 2.8 OR-Library: greedy thuần so với mô hình học của Rezoug et al. (2022)

Rezoug et al. ("Application of supervised machine learning methods on the multidimensional
knapsack problem", Neural Processing Letters 54:871–890) huấn luyện năm mô hình hồi quy trên một
đặc trưng duy nhất, điểm Senju–Toyoda, rồi greedy theo dự đoán. Bài không báo gap của greedy trên
chính điểm đó. Ở đây ta đo nó trên cả 270 instance Chu–Beasley. Số của Rezoug lấy từ Table 2 của
bản thảo tác giả; chưa đối chiếu bản in.

Gap trung bình (%), mỗi lớp 30 instance, lớp ghi theo m.n:

| Phương pháp | 5.100 | 5.250 | 5.500 | 10.100 | 10.250 | 10.500 | 30.100 | 30.250 | 30.500 | Tất cả |
|---|---|---|---|---|---|---|---|---|---|---|
| Rezoug GPR (tốt nhất) | 4.34 | 3.14 | 2.54 | 5.01 | 3.98 | 2.82 | 5.37 | 4.45 | 3.71 | 3.93 |
| Rezoug BAR | 4.26 | 3.20 | 2.58 | 5.03 | 3.96 | 3.05 | 5.33 | 4.38 | 3.76 | 3.95 |
| greedy scaled | 3.56 | 2.46 | 1.99 | 4.46 | 3.38 | 2.24 | 5.36 | 3.90 | 2.96 | 3.37 |
| greedy Senju–Toyoda | 3.81 | 2.59 | 1.88 | 4.61 | 3.45 | 2.32 | 5.00 | 3.79 | 3.06 | 3.39 |
| greedy dual | 0.91 | 0.45 | 0.21 | 1.57 | 0.76 | 0.38 | 2.96 | 1.41 | 0.78 | 1.05 |
| **greedy lpdual** | 0.97 | 0.39 | 0.22 | 1.29 | 0.53 | 0.26 | 1.70 | 0.80 | 0.40 | **0.73** |

- Greedy Senju–Toyoda tốt hơn cả năm mô hình học ở cả 9 lớp.
- `lpdual` tốt hơn Senju–Toyoda 2.66 điểm phần trăm, thắng 264 và thua 4 trên 270 instance
  (Wilcoxon p = 1e-45).

**Mô hình lệch khỏi greedy ở đâu.** Table 5 của bài cho gap của GPR trên 27 instance n = 500.
Tính lại gap của greedy Senju–Toyoda với cùng cột tối ưu của họ:

- Độ chặt 0.25 và 0.50 (18 instance): 15 instance trùng tới 0.1%, 1 instance lệch 0.1, hai instance
  còn lại lệch 0.3 và 0.6. Hai instance này nghiêng về GPR. Mô hình gần như chỉ lặp lại greedy.
- Độ chặt 0.75 (9 instance): GPR kém hơn ở cả 9, từ 0.9 đến 2.8 điểm.

Một cách giải thích là hình dạng dự đoán. Trong Fig. 4 của bài, dự đoán của BAR có hình chữ V theo
điểm chuẩn hoá, với đáy gần 0.8, nên item có điểm rất thấp được xếp lên trước item có điểm gần 0.8.
Thay khoá bằng |điểm − z| cho kết quả sau:

| z | 0.78 | 0.80 | 0.82 | 0.84 | BAR (Table 2) |
|---|---|---|---|---|---|
| Gap tất cả (%) | 3.64 | 3.84 | 4.05 | 4.51 | 3.95 |

Với z = 0.80–0.82, gap ở độ chặt 0.25 và 0.50 gần như không đổi so với greedy thuần, còn ở 0.75
tăng từ 1.59% lên 2.94–3.61%. Điều này khớp với mẫu lệch của GPR ở trên.

Lưu ý khi đọc số:
- Bài 2022 không cho công thức gap; bài 2025 dùng cùng công thức với ta. Gap của ta tính theo giá trị tốt nhất trong `mkcbres.txt`. Các giá
  trị này thấp hơn cột tối ưu trong Table 5 của bài không quá 0.17%, nên không đổi thứ tự.
- Bước dựng nghiệm trong bài có thể hiểu theo hai cách. Ta dùng cách bỏ qua item không vừa rồi đi
  tiếp. Nếu dừng ở item đầu tiên không vừa, greedy Senju–Toyoda có gap 5.61%. Table 5 khớp cách thứ nhất.
- Bài 2022 không có điểm từng instance ngoài Table 5, nên không có kiểm định theo cặp với Table 2. Bài 2025 có (bên dưới).
- Phép thử |điểm − z| là khám phá sau khi thấy kết quả, với z đọc từ hình. Ta không chạy lại mô hình của họ.

**Bài tiếp theo của cùng nhóm (2025).** Rezoug, Bader-El-Den và Boughaci ("Two-step optimization
algorithm operated by heuristic and machine learning methods", DMAA 17(7), 2450108) dùng lại đặc trưng
Senju–Toyoda với bốn mô hình (SVR, GPR, BAR, NNR), lấy nghiệm tốt nhất trong bốn rồi đưa vào bước khởi
tạo và bước sửa nghiệm của một giải thuật di truyền (GAML). Chúng tôi đọc bản in ngày 2027-01-02. Bài so
GAML với giải thuật di truyền dùng toán tử ngẫu nhiên, với GaPR của bài trước và với số đã công bố. Bài
không so với greedy trên chính điểm Senju–Toyoda, không so với khoá LP và không báo thời gian chạy.

Table 2–4 của bài cho gap từng instance của nghiệm tốt nhất trong bốn mô hình, trên năm instance đầu
của mỗi nhóm (135 instance). Nhờ đó so được theo cặp. Gap trung bình (%) theo độ chặt, 45 instance mỗi cột:

| Phương pháp | 0.25 | 0.50 | 0.75 | Tất cả |
|---|---|---|---|---|
| Rezoug 2025, tốt nhất trong bốn mô hình | 4.70 | 2.93 | 2.65 | 3.43 |
| Rezoug 2025, GAML (trung bình 20 lần chạy) | 0.68 | 0.50 | 0.26 | 0.48 |
| greedy Senju–Toyoda | 5.69 | 3.21 | 1.56 | 3.49 |
| greedy Senju–Toyoda, dừng ở item không vừa | 9.65 | 4.99 | 2.42 | 5.69 |
| **greedy lpdual** | 1.24 | 0.62 | 0.36 | **0.74** |

Số instance mà khoá greedy tốt hơn quá 0.1 điểm / lệch không quá 0.1 / kém hơn quá 0.1 so với
nghiệm tốt nhất trong bốn mô hình:

| Khoá | 0.25 | 0.50 | 0.75 | Tất cả |
|---|---|---|---|---|
| greedy Senju–Toyoda | 8 / 25 / 12 | 0 / 27 / 18 | 43 / 0 / 2 | 51 / 52 / 32 |
| greedy Senju–Toyoda, dừng ở item không vừa | 1 / 0 / 44 | 0 / 1 / 44 | 28 / 2 / 15 | 29 / 3 / 103 |
| greedy lpdual | 41 / 0 / 4 | 43 / 0 / 2 | 45 / 0 / 0 | 129 / 0 / 6 |

- Cách đọc "bỏ qua item không vừa" được củng cố: ở độ chặt 0.25 và 0.50, greedy Senju–Toyoda khớp kết quả
  của họ trong phạm vi 0.1 điểm ở 52 trên 90 instance. Nếu dừng ở item không vừa thì chỉ khớp 1 trên 90.
- Nghiệm tốt nhất trong bốn mô hình có gap trung bình gần bằng greedy thuần (3.43% so với 3.49%). Greedy kém
  0.06 điểm theo trung bình nhưng tốt hơn ở nhiều instance hơn; Wilcoxon p = 0.016 nghiêng về greedy.
  Hai thước đo trái chiều, nên không kết luận bên nào tốt hơn.
- Phần lợi về trung bình đến từ bốn instance có gap đúng bằng 0, đều do NNR (n = 100, độ chặt 0.25).
  NNR của bài dùng trọng số theo khoảng cách nên trả lại đúng nhãn của item đã train. Có thể bốn instance
  này nằm trong tập train, nhưng bài không ghi tập train gồm instance nào. Bỏ bốn instance đó (tính sau khi
  thấy số), greedy tốt hơn 0.17 điểm (p = 0.0017).
- Greedy `lpdual` tốt hơn nghiệm tốt nhất trong bốn mô hình 2.69 điểm, ở 129 trên 135 instance (p = 5e-22).
- GAML có gap nhỏ hơn một lần greedy `lpdual`, nhưng nó là tìm kiếm lặp 200–1000 vòng và bài không báo thời
  gian. Không có số để so ở cùng thời gian, và bài không cho biết phần nào của gap đến từ mô hình học.

### 2.9 OR-Library 5.100: HiGHS cần bao lâu để tới tối ưu

`src/mkp/time_to_opt.py` chạy highspy tới khi chứng minh xong tối ưu trên cả 30 instance 5.100 (một
luồng, gap 0) và ghi lại thời điểm của mọi nghiệm tốt hơn. Hai lượt đo; mỗi ô là lượt 1 / lượt 2,
đơn vị giây. "warm" khởi đầu từ greedy_lpdual và tính cả thời gian greedy.

| | trung bình | median | lớn nhất |
|---|---|---|---|
| highspy, tìm ra tối ưu | 1.91 / 2.24 | 0.28 / 0.30 | 14.6 / 17.2 |
| highspy, chứng minh xong | 4.33 / 4.88 | 3.42 / 3.61 | 20.4 / 23.9 |
| warm, tìm ra tối ưu | 2.11 / 2.31 | 0.31 / 0.28 | 16.1 / 17.7 |
| warm, chứng minh xong | 4.74 / 4.97 | 3.34 / 3.52 | 23.5 / 23.2 |

Cả 30 instance đều được chứng minh, và giá trị tối ưu trùng `mkcbres.txt` ở cả 30. Độ chặt 0.75 dễ
nhất (chứng minh 2.5–2.8 s, so với 5.2–6.1 s ở 0.25 và 0.50, highspy không warm start).

So lpdual+coreM với nghiệm HiGHS đang giữ đúng lúc core chạy xong. Gap tính tới tối ưu (%):

| M | giây | core | core đạt tối ưu | highspy | p | warm | p |
|---|---|---|---|---|---|---|---|
| 10 | 0.016 / 0.016 | 0.425 | 1/30 | 3.136 / 3.136 | 3e-6 / 3e-6 | 0.693 / 0.704 | 0.001 / 0.001 |
| 15 | 0.033 / 0.034 | 0.170 | 4/30 | 3.079 / 3.136 | 2e-9 / 2e-9 | 0.693 / 0.693 | 4e-6 / 4e-6 |
| 20 | 0.115 / 0.120 | 0.076 | 11/30 | 0.587 / 0.313 | 0.003 / 0.07 | 0.234 / 0.191 | 0.005 / 0.04 |
| 25 | 0.50 / 0.52 | 0.029 | 19/30 | 0.055 / 0.052 | 0.03 / 0.08 | 0.069 / 0.053 | 0.006 / 0.03 |
| 30 | 1.06 / 1.23 | 0.020 | 21/30 | 0.036 / 0.036 | 0.18 / 0.18 | 0.038 / 0.038 | 0.06 / 0.06 |

- **M = 10, 15:** core thắng rõ trong cả hai lượt, còn ý nghĩa sau hiệu chỉnh Bonferroni (× 10).
  Ở mốc này HiGHS mới có vài nghiệm sơ bộ: bản không warm start chỉ xuống dưới gap 1% sau khoảng
  0.065 s (median), còn bản warm mới cải thiện nghiệm greedy (0.97%) ở 18–19/30 instance.
- **M = 20, 25:** core có gap trung bình nhỏ hơn. Với M = 20, hai phép so qua hiệu chỉnh ở lượt 1 (p × 10 = 0.03
  và 0.047) nhưng không qua ở lượt 2. Với M = 25, không phép so nào qua ở lượt nào.
- **M = 30:** gap của core vẫn nhỏ hơn nhưng không có ý nghĩa. Khi đó core mới tối ưu ở 21/30.
- Tính trên từng instance, HiGHS đạt giá trị của core sau 2.3–4.1 lần thời gian của core với
  M = 10, 15, khoảng 1–1.2 lần với M = 20, và 0.3–0.6 lần với M = 25, 30 (median). Vậy từ M = 25,
  HiGHS thường tới trước hoặc cùng lúc (17–20/30 instance); core có gap trung bình nhỏ hơn nhờ
  10–13 instance còn lại.
- Warm start không rút ngắn thời gian tới tối ưu hay thời gian chứng minh.

Lưu ý khi đọc số:
- Chỉ có 30 instance, so với 200 mỗi tập ở §2.7. Hướng của chênh lệch giống §2.7 ở mọi M, nên không
  có ý nghĩa thống kê ở M = 30 không phải là bằng chứng hai bên ngang nhau.
- Hai lượt chạy liền nhau trên cùng máy, 4 tiến trình song song; lượt 2 chậm hơn 6–9% (median).
  Dãy nghiệm giống hệt nhau, nên hai lượt chỉ đo nhiễu thời gian.
- Ở M = 20, HiGHS tìm ra nghiệm tốt đầu tiên gần đúng lúc core chạy xong, nên kết quả nhạy với
  thời gian (gap 0.587% hoặc 0.313%).
- Ghi lại nghiệm qua callback không làm chậm HiGHS đo được (thử trên 8 instance).

### 2.10 OR-Library 10.100 và 5.250: lợi thế của core-ILP kéo dài tới đâu

Cùng cách đo như §2.9, thêm M = 40. HiGHS bị giới hạn 30 s ở lượt 1 và 12 s ở lượt sau; bài toán
con của core bị giới hạn 10 s. Phần lớn instance chưa được chứng minh tối ưu, nên gap tính tới **giá
trị tốt nhất** thấy được ở mọi lượt hoặc trong `mkcbres.txt`. Giá trị này cao hơn `mkcbres.txt` ở
1/30 instance 10.100 và 9/30 instance 5.250.

Trong 30 s, HiGHS (không / có warm start) chứng minh xong 10 / 9 instance 10.100 và 1 / 3 instance
5.250. Gap trung bình còn lại lúc 30 s là 0.049% / 0.063% và 0.028% / 0.023%.

Core so với nghiệm HiGHS đang giữ đúng lúc core chạy xong. Mỗi ô là hai lượt đo; gap theo %:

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

- **M = 15, 25, 30 thắng cả hai bản HiGHS, ở cả hai lớp và mọi lượt**, còn ý nghĩa sau hiệu chỉnh
  Bonferroni (24 phép so, ngưỡng 0.0021). M = 20 cũng vậy, trừ một lượt 10.100 so với warm (p = 0.01).
- **M = 10** thắng rõ highspy thường. So với warm, core vẫn hơn nhưng không qua hiệu chỉnh.
- **M = 40:** ở 5.250, 28–29/30 bài toán con chạm giới hạn 10 s; core mất lợi thế và gap còn lớn hơn
  M = 30. Ở 10.100, 11–12/30 chạm giới hạn; core vẫn hơn, nhưng so với highspy thường không qua
  hiệu chỉnh.
- HiGHS cần thêm nhiều thời gian để đuổi kịp core30. Ở 5.250, sau 30 s nó vẫn chưa đạt giá trị của
  core30 ở 19–20/30 instance. Ở 10.100, median là 2.9 s (warm: 10.9 s), so với 1.7 s của core.
- So với 5.100 (§2.9), bài toán đầy đủ khó lên nhiều, còn bài toán con vẫn chỉ có M item. Đây là
  lý do hợp lý khiến lợi thế kéo dài hơn, nhưng ta chưa kiểm tra riêng.

Lưu ý khi đọc số:
- 10.100 có ba lượt. Lượt 2 bị nhiễu: thời gian của core30 dài hơn lượt 1 từ 0.5 đến 5.5 lần tuỳ
  instance, không rõ nguyên nhân. Bảng dùng lượt 1 và lượt 3 (lượt 3 đo lại cùng cấu hình với lượt
  2). Ở lượt 2, core cũng thắng cả hai bản HiGHS với M = 15–30 (p ≤ 8e-4).
- 30 instance mỗi lớp, một máy. Các lượt dùng cùng instance nên chỉ đo nhiễu thời gian.
- M = 50 chỉ chạy thử trên 2 instance mỗi lớp rồi bỏ, vì 3/4 lần chạm giới hạn 10 s.
- Gap tính tới giá trị tốt nhất đã thấy, nên có thể thấp hơn gap thật tới tối ưu. Chênh lệch giữa
  core và HiGHS không phụ thuộc đáng kể vào mốc này.

### 2.11 Ablation: điểm ngẫu nhiên và cửa sổ ngẫu nhiên

Câu hỏi: core-ILP thắng nhờ khoá LP, hay chỉ cần giải chính xác một bài toán con M item bất kỳ?
`src/mkp/ablation.py` trả lời bằng hai phép thay, mỗi phép chỉ đổi một thứ:

- **Thay điểm**, giữ nguyên thủ tục core-ILP: `xlp_rand` xếp theo x_lp và phá hoà ngẫu nhiên (bỏ giá
  đối ngẫu); `scaled` và `senju_toyoda` là khoá cổ điển không cần LP; `random` là điểm đều ngẫu nhiên.
- **Thay cửa sổ**, luôn xuất phát từ nghiệm greedy_lpdual, thả M item, giải chính xác, rồi lấp tham
  lam: `win_lp` thả cửa sổ của lpdual; `win_rand` thả M item ngẫu nhiên; `lns_rand` lặp lại
  `win_rand` và giữ cải thiện, trong đúng thời gian mà core lpdual đã dùng. Cần `lns_rand` vì cửa sổ
  ngẫu nhiên thường giải nhanh hơn nhiều, nên cùng M không có nghĩa là cùng thời gian.

Phương pháp ngẫu nhiên chạy 3 lần mỗi instance và lấy trung bình theo instance trước khi kiểm định.
Gap trung bình (%):

| | M | n50 | n100 | 5.100 | 10.100 | 5.250 |
|---|---|---|---|---|---|---|
| greedy lpdual, không ILP | | 1.678 | 0.873 | 0.968 | 1.292 | 0.391 |
| **lpdual** | 10 | **0.769** | **0.450** | **0.425** | **0.709** | **0.258** |
| xlp_rand | 10 | 1.150 | 0.706 | 0.746 | 0.777 | 0.358 |
| scaled | 10 | 2.762 | 2.723 | 2.544 | 3.927 | 2.145 |
| senju_toyoda | 10 | 2.884 | 2.465 | 2.501 | 3.778 | 2.343 |
| random | 10 | 15.51 | 16.53 | 17.23 | 17.30 | 16.83 |
| win_lp | 10 | 0.805 | 0.466 | 0.450 | 0.694 | 0.238 |
| win_rand | 10 | 1.456 | 0.804 | 0.921 | 1.224 | 0.378 |
| lns_rand | 10 | 1.250 | 0.739 | 0.834 | 1.106 | 0.357 |
| **lpdual** | 20 | **0.098** | **0.075** | **0.076** | **0.246** | **0.072** |
| xlp_rand | 20 | 0.540 | 0.460 | 0.483 | 0.525 | 0.296 |
| scaled | 20 | 0.627 | 1.159 | 1.135 | 2.206 | 1.519 |
| senju_toyoda | 20 | 0.609 | 1.035 | 0.933 | 2.001 | 1.483 |
| random | 20 | 10.76 | 14.43 | 14.94 | 14.71 | 16.05 |
| win_lp | 20 | 0.149 | 0.141 | 0.139 | 0.270 | 0.090 |
| win_rand | 20 | 1.019 | 0.701 | 0.787 | 1.091 | 0.339 |
| lns_rand | 20 | 0.786 | 0.597 | 0.621 | 0.892 | 0.296 |
| **lpdual** | 30 | **0.015** | **0.015** | **0.020** | **0.066** | **0.011** |
| xlp_rand | 30 | 0.277 | 0.323 | 0.356 | 0.369 | 0.242 |
| scaled | 30 | 0.085 | 0.303 | 0.428 | 0.700 | 0.744 |
| senju_toyoda | 30 | 0.087 | 0.258 | 0.405 | 0.703 | 0.794 |
| random | 30 | 5.94 | 11.83 | 12.21 | 12.01 | 14.79 |
| win_lp | 30 | 0.062 | 0.079 | 0.071 | 0.066 | 0.046 |
| win_rand | 30 | 0.614 | 0.556 | 0.601 | 0.894 | 0.306 |
| lns_rand | 30 | 0.450 | 0.388 | 0.368 | 0.617 | 0.228 |

- **Lợi thế không đến từ ILP nhỏ một mình.** Với điểm ngẫu nhiên, core-ILP kém tối ưu 6–17%, tệ hơn
  nhiều so với greedy lpdual không có ILP. ILP chỉ sửa được M item; phần còn lại vẫn bị cố định sai.
- **Vị trí cửa sổ quan trọng.** Cùng nghiệm xuất phát và cùng M, `win_lp` hơn `win_rand` ở mọi ô.
  Cho cửa sổ ngẫu nhiên lặp lại đủ thời gian vẫn không bù được: với M = 30, `lns_rand` giải trung
  bình 5–398 cửa sổ mà gap còn gấp 5–9 lần `win_lp`.
- **Riêng nghiệm LP chưa đủ, cần giá đối ngẫu.** `xlp_rand` và lpdual cho greedy gần bằng nhau
  (chênh 0.003–0.067 điểm %), nhưng trong core-ILP với M = 30, `xlp_rand` có gap gấp 6–22 lần. Phá hoà
  bằng giá đối ngẫu đưa các item gần ngưỡng (dual efficiency gần 1) vào cửa sổ. Một phần chênh lệch
  này là do `xlp_rand` dừng sớm hơn, nhưng thời gian không giải thích hết: ở n50, n100 và 10.100,
  lpdual với M = 20 không chậm hơn `xlp_rand` với M = 30 mà gap vẫn nhỏ hơn 1.5–4.3 lần.
- **Khoá cổ điển không dùng LP bắt kịp khi cửa sổ phủ phần lớn bài toán.** Ở n50, M = 30 là 60% số
  item, và `scaled` xuống 0.085%. Ở 5.250, nơi M = 30 chỉ là 12%, nó vẫn kém 0.74%.
- **Thống kê:** lpdual hơn bốn khoá kia, và `win_lp` hơn hai bản cửa sổ ngẫu nhiên, ở 89/90 phép so sau
  hiệu chỉnh Bonferroni (ngưỡng 5.6e-4). Ngoại lệ: `xlp_rand` ở 10.100, M = 10 (p = 0.07).
- **So với HiGHS warm start ở cùng thời gian** (ba lớp OR-Library, M = 20 và 30, dùng dãy nghiệm đã lưu ở
  §2.9–2.10): `lns_rand` kém HiGHS ở cả sáu ô, năm ô có p ≤ 9e-5, ô còn lại p = 0.03. Không khoá cổ điển thay
  thế nào hơn HiGHS có ý nghĩa sau hiệu chỉnh. Khoá của GNN thì có, trên dữ liệu tự sinh (xem dưới).

**GNN không có LP features trong core-ILP (một seed).** Điều này không có trong bảng §2, dù số liệu
đã có trong `eval_v2_m20.json` và `eval_v2_m30.json`:

| gap (%) | n50, M = 20 | n50, M = 30 | n100, M = 20 | n100, M = 30 |
|---|---|---|---|---|
| lpdual | 0.098 | 0.015 | 0.075 | 0.015 |
| gnn (không LP features) | 0.113 | 0.007 | 0.142 | 0.028 |
| scaled | 0.627 | 0.085 | 1.159 | 0.303 |

- So với lpdual, GNN này thua rõ ở n100/M = 20 (p = 2e-6) và không khác có ý nghĩa ở ba ô còn lại
  (p = 0.06–0.7). Nó hơn `scaled` ở cả bốn ô (p ≤ 2e-7).
- Phép so này được nghĩ ra sau khi thấy kết quả ablation, chỉ dùng một seed train.

> **Hiệu chỉnh 2026-12-30.** Bản đầu của đoạn này kết luận rằng GNN không có LP features "học được gần đúng khoá
> đối ngẫu", dựa trên tương quan hạng 0.95–0.97 và một seed. Kết luận đó quá mạnh. Với 5 seed, gap ở
> n100/M = 20 là 0.176%, seed ở bảng trên là seed tốt nhất trong năm. `scaled` cũng có tương quan 0.91–0.95
> mà kém xa. Trên OR-Library mô hình này kém lpdual rõ rệt (§2.12).

**GNN không có LP features so với HiGHS ở cùng thời gian (5 seed, đo 2026-12-31).** Cùng cách đo với §2.7: highspy
một luồng, HiGHS được warm start bằng greedy lpdual và chạy đúng thời gian mà gnn+core vừa dùng trên từng instance
(`results/MKP/core_highspy_gnn_nolp.json`). Gap theo %, lấy trung bình qua 5 seed trước khi kiểm định; cột cuối là số seed
có p < 0.05 cùng chiều với chênh trung bình:

| Tập | M | ms | gnn+core: gap | warm: gap | chênh ratio | p | seed |
|---|---|---|---|---|---|---|---|
| n50 | 10 | 15 | 1.079 | 0.942 | −0.00137 | 0.07 | 0/5 |
| n50 | 20 | 85 | 0.122 | 0.207 | +0.00085 | 3e-6 | 5/5 |
| n50 | 30 | 291 | 0.011 | 0.086 | +0.00075 | 4e-10 | 5/5 |
| n100 | 10 | 10 | 1.086 | 0.687 | −0.00399 | 2e-12 | 5/5 |
| n100 | 20 | 95 | 0.176 | 0.227 | +0.00050 | 5e-4 | 4/5 |
| n100 | 30 | 987 | 0.033 | 0.064 | +0.00031 | 2e-10 | 5/5 |

- Core-ILP với khoá của GNN này **thắng HiGHS ở M = 20 và 30, cả hai kích thước** (bốn ô, còn ý nghĩa sau Bonferroni cho 6
  phép so). Với M = 10 nó thua ở n100 và không khác có ý nghĩa ở n50.
- Vậy lợi thế trước HiGHS không đòi hỏi đúng khoá LP-dual khi cửa sổ phủ 20–60% số item. Nhưng khoá đó vẫn tốt hơn hoặc
  ngang: trong cùng buổi đo, lpdual+core hơn gnn+core ở M = 10 (cả hai kích thước) và ở n100 với M = 20, 30 (p ≤ 2e-4), không khác
  có ý nghĩa ở n50 với M = 20, 30.
- Phép so được làm sau khi vòng phản biện chỉ ra điểm này, và chỉ trên dữ liệu cùng phân phối với tập train. Chưa có phép so
  tương ứng với HiGHS trên OR-Library.

Lưu ý khi đọc số:
- Một lượt đo trên một máy. Các cột OR-Library chỉ có 30 instance.
- `win_lp` kém lpdual ở M = 30 dù cùng cửa sổ, vì nó giữ các item mà greedy đã nhặt sau cửa sổ, còn
  core-ILP bỏ chúng ra rồi lấp lại. Do đó cửa sổ ngẫu nhiên phải so với `win_lp`, không phải lpdual.
- `lns_rand` chỉ là LNS đơn giản nhất: chọn đều, M cố định. Chưa thử LNS có hướng dẫn (như RINS).
- Thời gian của HiGHS lấy từ buổi đo khác trên cùng máy. Các khoá không dùng LP có lúc dừng
  trước khi HiGHS có nghiệm đầu tiên (vài instance ở 5.100 và 5.250); script bỏ phép so ở các ô đó.
- Gap tính tới giá trị tốt nhất đã thấy. Ở n50 và n100, đó là nhãn đã lưu, trừ 1 và 5 instance có
  nghiệm cao hơn nhãn một chút (nhãn chỉ đúng tới gap 1e-4).

### 2.12 Hai loại GNN trên OR-Library, 5 seed, train với m = 5 và train đúng m

Câu hỏi: kết quả của GNN ở §2.5 và §2.11 có giữ được ngoài dữ liệu tự sinh, trên lớp lớn hơn và
nhiều ràng buộc hơn không? `src/mkp/gnn_orlib.py` đưa điểm của GNN có và không có LP features
(`gnn_lp`, `gnn`) qua greedy và qua cùng một core-ILP (highspy một luồng, tối đa 10 s mỗi ILP).

- **Mô hình.** 5 seed cho mỗi loại. Bộ thứ nhất là mô hình của §2 (m = 5, n = 50) và 4 seed mới cho `gnn`.
  Bộ thứ hai train lại với m = 10 và m = 30, vẫn n = 50, cùng siêu tham số, 1000 instance mỗi m, chọn checkpoint
  trên tập val riêng. Mọi nhãn mới đều được chứng minh tối ưu.
- **Kiểm định.** Trung bình qua 5 seed cho từng instance rồi mới chạy Wilcoxon, nên đơn vị là instance (30 mỗi
  lớp). Loại phép so chính, hai GNN với lpdual trong core-ILP, được chọn trước lần chạy đầu. 54 phép so của bộ
  thứ nhất thuộc kế hoạch đó. 36 phép so của bộ thứ hai được thêm sau khi thấy bộ thứ nhất kém ở m = 10 và 30. Ngưỡng
  Bonferroni tính cho cả 90 phép so: 5.6e-4.
- **Mốc.** Gap tính tới giá trị tốt nhất đã thấy trong mọi lượt đo của mục này và §2.9–2.10, nên có thể
  lệch vài phần nghìn điểm % so với §2.11.

Gap trung bình (%), M = – là greedy không có ILP:

| | M | 5.100 | 5.250 | 5.500 | 10.100 | 10.250 | 10.500 | 30.100 | 30.250 | 30.500 |
|---|---|---|---|---|---|---|---|---|---|---|
| **lpdual** | – | 0.968 | 0.392 | 0.225 | 1.292 | 0.543 | 0.260 | 1.705 | 0.810 | 0.399 |
| gnn_lp, train m = 5 | – | 1.014 | 0.397 | 0.222 | 1.514 | 0.720 | 0.378 | 2.552 | 1.486 | 0.928 |
| gnn_lp, train đúng m | – |  |  |  | 1.305 | 0.518 | 0.268 | 1.785 | 0.802 | 0.348 |
| gnn, train m = 5 | – | 1.783 | 1.266 | 0.899 | 3.272 | 2.347 | 1.579 | 4.344 | 3.530 | 2.707 |
| gnn, train đúng m | – |  |  |  | 2.447 | 1.691 | 1.362 | 2.933 | 2.508 | 2.183 |
| scaled | – | 3.557 | 2.460 | 1.990 | 4.464 | 3.392 | 2.245 | 5.364 | 3.907 | 2.962 |
| **lpdual** | 10 | 0.425 | 0.259 | 0.156 | 0.709 | 0.378 | 0.209 | 0.952 | 0.487 | 0.262 |
| gnn_lp, train m = 5 | 10 | 0.454 | 0.234 | 0.147 | 1.049 | 0.601 | 0.342 | 1.978 | 1.333 | 0.856 |
| gnn_lp, train đúng m | 10 |  |  |  | 0.698 | 0.341 | 0.201 | 0.939 | 0.488 | 0.232 |
| gnn, train m = 5 | 10 | 1.097 | 0.935 | 0.789 | 2.285 | 2.071 | 1.480 | 3.370 | 3.211 | 2.564 |
| gnn, train đúng m | 10 |  |  |  | 1.694 | 1.441 | 1.229 | 2.356 | 2.312 | 2.031 |
| scaled | 10 | 2.544 | 2.146 | 1.779 | 3.927 | 3.074 | 2.187 | 4.041 | 3.711 | 2.895 |
| **lpdual** | 20 | 0.076 | 0.073 | 0.039 | 0.246 | 0.157 | 0.092 | 0.407 | 0.255 | 0.122 |
| gnn_lp, train m = 5 | 20 | 0.071 | 0.070 | 0.047 | 0.378 | 0.316 | 0.175 | 0.856 | 0.766 | 0.574 |
| gnn_lp, train đúng m | 20 |  |  |  | 0.275 | 0.182 | 0.108 | 0.395 | 0.235 | 0.115 |
| gnn, train m = 5 | 20 | 0.141 | 0.353 | 0.447 | 0.795 | 1.360 | 1.090 | 1.622 | 2.393 | 2.164 |
| gnn, train đúng m | 20 |  |  |  | 0.419 | 0.819 | 0.841 | 0.915 | 1.662 | 1.653 |
| scaled | 20 | 1.135 | 1.519 | 1.375 | 2.206 | 2.347 | 1.823 | 2.114 | 2.909 | 2.485 |
| **lpdual** | 30 | 0.020 | 0.011 | 0.009 | 0.066 | 0.042 | 0.029 | 0.179 | 0.114 | 0.069 |
| gnn_lp, train m = 5 | 30 | 0.017 | 0.021 | 0.015 | 0.133 | 0.150 | 0.096 | 0.340 | 0.431 | 0.380 |
| gnn_lp, train đúng m | 30 |  |  |  | 0.112 | 0.087 | 0.054 | 0.146 | 0.137 | 0.061 |
| gnn, train m = 5 | 30 | 0.049 | 0.086 | 0.176 | 0.190 | 0.669 | 0.769 | 0.670 | 1.581 | 1.746 |
| gnn, train đúng m | 30 |  |  |  | 0.139 | 0.332 | 0.527 | 0.276 | 0.993 | 1.282 |
| scaled | 30 | 0.428 | 0.744 | 0.983 | 0.700 | 1.552 | 1.358 | 1.000 | 2.151 | 2.147 |

Số phép so mà GNN kém lpdual có ý nghĩa sau Bonferroni (ba lớp × M = 10, 20, 30):

| | m = 5 | m = 10 | m = 30 |
|---|---|---|---|
| gnn_lp, train m = 5 | 0/9 | 7/9 | 8/9 |
| gnn_lp, train đúng m | | 2/9 | 0/9 |
| gnn, train m = 5 | 7/9 | 8/9 | 9/9 |
| gnn, train đúng m | | 7/9 | 8/9 |

**Không GNN nào hơn lpdual có ý nghĩa sau Bonferroni ở bất kỳ phép so nào trong 90 phép so này.** Với `gnn_lp` train đúng
m, gap trung bình thấp hơn lpdual ở 10/18 ô, ba ô có p < 0.05 khi chưa hiệu chỉnh: 10.250/M = 10 (p = 0.01), 30.250/M = 20
và 30.500/M = 20 (p = 0.04).

- **Phần thua của GNN có LP features chủ yếu do lệch số ràng buộc.** Mô hình train với m = 5 kém đi rõ khi chạy ở
  m = 10 và 30. Train đúng m xoá phần lớn khoảng cách đó, dù n vẫn lệch 2–10 lần. Ngoại lệ là m = 10 với M = 30, nơi
  nó chỉ thu hẹp 31–63% khoảng cách.
- **Khi train đúng m, kết quả khác nhau giữa m = 10 và m = 30.** Bảng dưới gộp ba lớp cùng m (90 instance). Phép gộp này
  được nghĩ ra sau khi thấy số liệu. Hiệu dương nghĩa là `gnn_lp` tốt hơn.

  | hiệu gap lpdual − gnn_lp (điểm %) | M = 10 | M = 20 | M = 30 |
  |---|---|---|---|
  | m = 10 | +0.018 (p = 0.006) | −0.023 (p = 0.002) | −0.039 (p = 8e-10) |
  | m = 30 | +0.014 (p = 0.5) | +0.013 (p = 0.08) | +0.006 (p = 0.2) |

  Ở m = 30 không thấy khác biệt. Ở m = 10, `gnn_lp` có dấu hiệu hơn chút ít với cửa sổ nhỏ và kém với cửa sổ lớn. Hai ô kém
  có ý nghĩa sau Bonferroni là 10.250 và 10.500 với M = 30 (0.087% so với 0.042%, 0.054% so với 0.029%).
- **GNN không có LP features kém xa lpdual, kể cả khi train đúng m.** Nó hơn `scaled` ở mọi ô core-ILP, nhưng
  khoảng cách tới lpdual còn lớn: với M = 20 và train đúng m, gap ở 30.500 là 1.65% so với
  0.12%. Với M = 20–30, khoảng cách này tăng rõ từ n = 100 lên n = 250. Các ô không có ý nghĩa đều là lớp n = 100, nơi cửa sổ phủ 20–30% số item.
- **Tương quan hạng cao không chứng minh mô hình đã học được khoá LP.** Trên OR-Library, `scaled` có Spearman
  0.88–0.99 với dual efficiency mà gap vẫn lớn hơn nhiều lần. Độ trùng cửa sổ với lpdual phân biệt tốt hơn.
  Với M = 20 ở 30.500, `gnn` trùng 17%, `gnn_lp` trùng 81% (đều train đúng m).

**Trên dữ liệu cùng phân phối, GNN có LP features có lợi thế nhỏ ở một số cỡ cửa sổ.** Bộ test mới, 200
instance mỗi m, n = 50, mô hình train đúng m. Phép đo này được thêm sau khi thấy số trên tập val, không
phải phép so chọn trước.

| gap (%) | m = 10, greedy | m = 10, M = 10 | m = 10, M = 20 | m = 30, greedy | m = 30, M = 10 | m = 30, M = 20 |
|---|---|---|---|---|---|---|
| lpdual | 2.234 | 0.954 | 0.198 | 2.943 | 1.156 | 0.345 |
| gnn_lp | 2.020 | 0.821 | 0.202 | 2.697 | 1.126 | 0.245 |
| p, gnn_lp so với lpdual | 0.03 | 2e-4 | 0.6 | 0.1 | 0.2 | 2e-4 |
| seed hơn / kém với p < 0.05 | 3/0 | 5/0 | 1/1 | 1/0 | 0/0 | 5/0 |
| gnn | 3.107 | 1.434 | 0.253 | 3.859 | 2.050 | 0.406 |
| scaled | 5.512 | 3.598 | 0.850 | 5.837 | 4.025 | 0.986 |

- Hai ô có p = 2e-4 vẫn có ý nghĩa sau Bonferroni cho 8 phép so core-ILP của bảng này. Mức hơn là 0.13 và 0.10 điểm %.
  Thời gian không hoàn toàn bằng nhau: 17 so với 16 ms, và 212 so với 200 ms, `gnn_lp` chậm hơn.
- Lợi thế này **không** luôn giảm khi M tăng: ở m = 30 nó thấy ở M = 20 mà không thấy ở M = 10.
- Trên OR-Library lợi thế này không được xác nhận; dấu hiệu gần nhất là m = 10, M = 10 ở bảng gộp trên, chỉ
  0.018 điểm %. Nhưng 30 instance chỉ phát hiện được chênh lệch lớn:
  ở n = 100, M = 10, khoảng tin cậy 95% của chênh lệch rộng khoảng ±0.13–0.15 điểm %, ngang với mức hơn
  ở trên. Vì vậy số liệu không loại trừ một lợi thế nhỏ ở n = 100. Ở n = 500, khoảng này chỉ còn ±0.015–0.05 với
  M = 10 và khoảng ±0.01–0.02 với M = 20–30.

**Khi lpdual bị giới hạn bằng thời gian của `gnn_lp`, không lớp nào khác nhau có ý nghĩa sau Bonferroni (đo 2026-12-31).** M = 30, `gnn_lp`
train đúng m, sáu lớp m = 10 và 30, 4 tiến trình song song. Với mỗi instance và mỗi seed, `gnn_lp` chạy trước, rồi `lpdual` chạy với giới hạn bằng
thời gian `gnn_lp` vừa dùng. Thời gian của cả hai phía gồm LP, và gồm mạng ở phía `gnn_lp`. Sáu phép so, một phép mỗi lớp trên trung bình 5 seed,
được chọn trước lượt đo này, nhưng sau khi đã thấy kết quả cùng M trên chính các instance đó; ngưỡng Bonferroni là 0.05/6 = 0.0083.

`lpdual` giữ M = 30 nên có thể giải xong sớm và bỏ phí thời gian: việc này xảy ra ở 18–55% lượt chạy tuỳ lớp. Vì vậy bản `lpdual+` được thêm
**sau khi thấy kết quả**: nó dùng thời gian còn lại cho cửa sổ 40, 50, … và giữ nghiệm tốt nhất, kể cả nghiệm greedy. Hiệu là gap của
lpdual trừ gap của `gnn_lp` (điểm %), dương nghĩa là `gnn_lp` tốt hơn.

| lớp | s, gnn_lp | s, lpdual | gap gnn_lp | gap lpdual | hiệu | p | gap lpdual+ | hiệu, lpdual+ | p, lpdual+ |
|---|---|---|---|---|---|---|---|---|---|
| 10.100 | 1.82 | 1.34 | 0.112 | 0.105 | −0.008 | 1.0 | 0.096 | −0.017 | 0.4 |
| 10.250 | 2.02 | 1.72 | 0.087 | 0.090 | +0.003 | 0.7 | 0.090 | +0.002 | 0.7 |
| 10.500 | 2.49 | 2.16 | 0.054 | 0.055 | +0.001 | 0.5 | 0.055 | +0.001 | 0.6 |
| 30.100 | 4.25 | 3.43 | 0.156 | 0.215 | +0.059 | 0.02 | 0.198 | +0.043 | 0.04 |
| 30.250 | 4.81 | 3.76 | 0.139 | 0.129 | −0.010 | 0.4 | 0.125 | −0.014 | 0.7 |
| 30.500 | 5.43 | 4.71 | 0.064 | 0.078 | +0.014 | 0.01 | 0.074 | +0.010 | 0.09 |
| gộp m = 10 | 2.11 | 1.74 | 0.084 | 0.083 | −0.001 | 0.5 | 0.080 | −0.005 | 0.9 |
| gộp m = 30 | 4.83 | 3.96 | 0.120 | 0.141 | +0.021 | 0.001 | 0.132 | +0.013 | 0.01 |

Phép đo trên chỉ có một chiều: `gnn_lp` luôn được dừng tự nhiên, còn lpdual bị cắt giữa chừng ở 45–82% lượt chạy. Chiều ngược lại (giới hạn `gnn_lp`
bằng thời gian của lpdual) chưa được đo. Bảng dưới so hai bên khi không bên nào bị cắt (chỉ có giới hạn 10 s), lấy từ cùng lượt đo. Giới hạn thêm `gnn_lp` thì gần như chỉ
làm nó kém đi, nên đây gần như là trường hợp tốt nhất của `gnn_lp` với M = 30. Các phép so này được nghĩ ra sau khi thấy số liệu.

| lớp | s, gnn_lp | s, lpdual không bị cắt | gap gnn_lp | gap lpdual không bị cắt | hiệu | p |
|---|---|---|---|---|---|---|
| 10.100 | 1.82 | 1.90 | 0.112 | 0.066 | −0.046 | 0.003 |
| 10.250 | 2.02 | 3.72 | 0.087 | 0.042 | −0.046 | 9e-6 |
| 10.500 | 2.49 | 4.76 | 0.054 | 0.031 | −0.023 | 0.001 |
| 30.100 | 4.25 | 4.26 | 0.156 | 0.189 | +0.033 | 0.5 |
| 30.250 | 4.81 | 4.93 | 0.139 | 0.116 | −0.023 | 0.8 |
| 30.500 | 5.43 | 5.87 | 0.064 | 0.070 | +0.006 | 0.1 |

- **Ở m = 10, kết luận phụ thuộc bên nào bị giới hạn.** Cửa sổ của `gnn_lp` giải xong nhanh hơn nhưng chứa nghiệm kém hơn. lpdual cần thêm thời gian
  để có lợi thế: bị cắt ở thời gian của `gnn_lp`, hiệu chỉ còn 0.001–0.003 điểm % ở 10.250 và 10.500; chạy hết cửa sổ, nó hơn ở cả ba lớp. Ở 10.100 thời gian trung bình hai bên
  gần bằng nhau. Ở 10.250 và 10.500, lpdual dùng gần gấp đôi thời gian, và `gnn_lp` chưa được thử với cửa sổ lớn hơn trong thời gian đó.
- **Ở m = 30 có dấu hiệu yếu nghiêng về `gnn_lp`, chưa đủ để kết luận.** Hai lớp có p < 0.05 khi chưa hiệu chỉnh, và không lớp nào qua ngưỡng.
  Hai dòng gộp được tính sau khi thấy số liệu, nên p của chúng chỉ để tham khảo. Với m = 30, hiệu gộp là 0.021 điểm % và giảm còn 0.013 với
  `lpdual+`; ở 30.100 phần lớn mức giảm đến từ việc giữ nghiệm greedy (0.059 còn 0.045), không phải từ cửa sổ lớn hơn. Khi lpdual không bị cắt, dấu hiệu này không còn
  (p = 0.1–0.8). Phép đo với bộ test mới và một ngân sách chung nằm ở §2.13; nó không xác nhận dấu hiệu này.
- **Đây không phải bằng chứng hai bên bằng nhau.** Khoảng tin cậy 95% của hiệu ở bảng cùng thời gian là ±0.043 ở 10.100, ±0.060 ở 30.100 và ±0.041 ở 30.250.
- Có 7/900 lượt lpdual bị cắt khi nghiệm còn kém greedy của chính khoá đó. `lpdual+` không có lỗi này.
- `lpdual+` được đo sau lượt chính, dùng lại thời gian đã lưu. Mốc của bảng này gồm cả các nghiệm mới, nên có thể lệch vài phần nghìn điểm %
  so với các bảng trên. Mỗi cấu hình chỉ đo một lượt.

Lưu ý khi đọc số:
- Mỗi cấu hình đo một lượt trên một máy. Lớp 30.100 với M = 30 (bộ thứ nhất) được chạy lại vì máy ngủ giữa chừng; gap
  không đổi đáng kể (`gnn_lp` 0.336 so với 0.335).
- Với M = 30, lpdual chạm giới hạn 10 s ở 53% instance của 5.500, 20% của 30.500 và 3% của 30.250
  (lượt đo bộ thứ nhất). Ở lượt đo bộ thứ hai, tỉ lệ này là 17% ở 30.500, và 13% với `gnn_lp`. Gap ở các ô đó có thể
  hơi cao hơn mức thật.
- So cùng M không phải cùng thời gian. Cửa sổ của GNN thường giải nhanh hơn cửa sổ của lpdual, nên một phần
  chênh lệch ở M = 30 đổi lấy thời gian. Ở 10.250 và 10.500 với M = 30, `gnn_lp` chỉ dùng khoảng một nửa thời gian
  của lpdual (1.6 so với 3.1 s, 1.8 so với 3.6 s). Khi lpdual bị cắt ở thời gian của `gnn_lp`, phần kém đó gần như không còn; chiều ngược lại chưa được đo.
- Chỉ thử một kiến trúc, train ở n = 50 với 1000 instance. Mô hình train ở n = 250 được đo ở §2.15, với m = 10 và ngân sách cố định.

**Cửa sổ của hai khoá trùng nhau bao nhiêu.** Phần trăm item chung giữa cửa sổ của `gnn_lp` (train đúng m) và của `lpdual`, trung bình qua 5 seed và 30 instance:

| M | 10.100 | 10.250 | 10.500 | 30.100 | 30.250 | 30.500 |
|---|---|---|---|---|---|---|
| 10 | 76 | 73 | 77 | 71 | 74 | 73 |
| 20 | 77 | 68 | 61 | 78 | 78 | 81 |
| 30 | 80 | 70 | 62 | 79 | 73 | 75 |

Hai khoá cho greedy gần bằng nhau, nhưng 19–39% số item trong cửa sổ khác nhau. Vậy không thể nói hai khoá cho gần cùng một thứ tự quanh cửa sổ.

### 2.13 Cùng một ngân sách cố định, sáu bộ test mới

Phép so ở §2.12 phụ thuộc bên nào bị giới hạn thời gian, và mỗi lớp chỉ có 30 instance. Mục này sửa cả hai điểm: `lpdual` và
`gnn_lp` nhận cùng một ngân sách cố định, trên dữ liệu chưa dùng ở đâu trước đó (`src/mkp/fixed_budget.py`).

- **Chọn trước khi chạy.** Thiết kế được commit trước lượt đo (28867e7), sau khi đã thấy kết quả OR-Library: sáu lớp, ngân sách, mô hình, một phép kiểm định mỗi lớp,
  ngưỡng Bonferroni 0.05/6 = 0.0083.
- **Dữ liệu.** 200 instance mới mỗi lớp, cùng kiểu sinh Chu–Beasley. Tối ưu hầu như chưa được chứng minh (2/1200), nên mốc là giá trị tốt nhất đã thấy
  từ mọi phương pháp và từ bước sinh dữ liệu (highspy 0.8 s). Gap thật vì vậy có thể cao hơn; hiệu giữa hai khoá gần như không bị ảnh hưởng.
- **Thủ tục.** Hai khoá chạy cùng một vòng lặp: greedy, rồi core-ILP với cửa sổ 30, 40, 50, … tới khi dùng hết 95% ngân sách, giữ nghiệm tốt nhất. Thời gian gồm
  LP, đặc trưng và mạng. Ngân sách là 2 s với m = 10 và 5 s với m = 30, xấp xỉ thời gian trung bình của `gnn_lp` với M = 30 trên OR-Library.
  Vì lấy theo `gnn_lp`, ngân sách này nếu lệch thì có lợi cho nó: với m = 10, `lpdual` dùng hết ngân sách ngay ở cửa sổ đầu trong 54% (n = 250) và 60% (n = 500) instance,
  còn `gnn_lp` trung bình là 32% và 25%.
- **Mô hình.** `gnn_lp` train ở n = 50 đúng m, 5 seed, không chọn seed. Lấy trung bình qua seed cho từng instance rồi mới kiểm định.

Hiệu là gap của lpdual trừ gap của `gnn_lp` (điểm %), dương nghĩa là `gnn_lp` tốt hơn. In đậm là có ý nghĩa sau Bonferroni.

| lớp | ngân sách (s) | gap lpdual | gap gnn_lp | hiệu | KTC 95% | p | gnn_lp hơn/kém |
|---|---|---|---|---|---|---|---|
| n = 100, m = 10 | 2 | 0.0534 | 0.0566 | −0.0032 | ±0.0142 | 0.1 | 62/86 |
| n = 250, m = 10 | 2 | 0.0295 | 0.0460 | **−0.0165** | ±0.0073 | 4e-6 | 70/126 |
| n = 500, m = 10 | 2 | 0.0157 | 0.0263 | **−0.0106** | ±0.0036 | 3e-9 | 66/133 |
| n = 100, m = 30 | 5 | 0.0745 | 0.0642 | +0.0103 | ±0.0212 | 0.7 | 61/66 |
| n = 250, m = 30 | 5 | 0.0437 | 0.0497 | −0.0060 | ±0.0131 | 0.02 | 74/110 |
| n = 500, m = 30 | 5 | 0.0248 | 0.0225 | +0.0024 | ±0.0045 | 0.3 | 103/86 |

- **`gnn_lp` không hơn có ý nghĩa ở lớp nào, và kém `lpdual` có ý nghĩa ở hai lớp:** n = 250 và n = 500 với m = 10. Mức kém nhỏ về tuyệt đối (0.017 và 0.011 điểm %).
- **Dấu hiệu nghiêng về `gnn_lp` ở m = 30 (§2.12) không được xác nhận.** Cả ba lớp đều không qua ngưỡng, và dấu của hiệu không nhất quán.
- **Đây không phải bằng chứng hai bên bằng nhau ở bốn lớp còn lại.** Cận trên của khoảng tin cậy còn cho phép `gnn_lp` hơn tới 0.032 điểm % ở n = 100, m = 30, 0.011 ở n = 100, m = 10, và 0.007 ở n = 250 và 500, m = 30.

Bảng dưới là phân tích thăm dò, làm sau khi thấy kết quả trên, không hiệu chỉnh. Cột M = 30 là nghiệm tốt nhất sau cửa sổ đầu tiên; cửa sổ này có thể bị ngân sách cắt.
Hai cột cuối là hiệu trung bình khi hết ngân sách, của seed có hiệu thấp nhất và cao nhất.

| lớp | hiệu, greedy | p, greedy | s, lpdual, M = 30 | s, gnn_lp, M = 30 | hiệu, M = 30 | p, M = 30 | hiệu cuối, seed kém nhất | hiệu cuối, seed tốt nhất |
|---|---|---|---|---|---|---|---|---|
| n = 100, m = 10 | +0.0393 | 0.1 | 1.21 | 1.08 | −0.0084 | 0.03 | −0.0238 | +0.0133 |
| n = 250, m = 10 | +0.0055 | 0.8 | 1.62 | 1.30 | −0.0224 | 1e-8 | −0.0327 | −0.0007 |
| n = 500, m = 10 | −0.0096 | 0.07 | 1.66 | 1.16 | −0.0174 | 6e-15 | −0.0217 | −0.0011 |
| n = 100, m = 30 | +0.1267 | 0.009 | 2.60 | 2.62 | +0.0132 | 0.3 | +0.0021 | +0.0258 |
| n = 250, m = 30 | +0.0358 | 0.008 | 3.77 | 3.91 | −0.0029 | 0.1 | −0.0129 | +0.0117 |
| n = 500, m = 30 | +0.0121 | 0.4 | 4.43 | 4.27 | +0.0018 | 0.4 | +0.0003 | +0.0051 |

- **Ở m = 10, phần kém đến chủ yếu từ hai seed.** Cửa sổ đầu của seed 0 và 1 xong sau 0.7–0.85 s, so với 1.2–1.7 s của `lpdual`, nhưng cho nghiệm kém hơn. Phần thời gian dư, dùng cho
  cửa sổ lớn hơn, thu hẹp khoảng cách nhưng không bù hết. Ở n = 100 và 250, ba seed còn lại có thời gian gần bằng `lpdual`.
- **Ở m = 30 có dấu hiệu greedy theo `gnn_lp` tốt hơn, nhưng core-ILP thì không.** Greedy có gap thấp hơn 0.13 và 0.04 điểm % ở n = 100 và 250, và cả 5 seed đều hơn với p < 0.05. p = 0.0082 ở n = 250 vừa dưới
  0.0083 nếu chỉ tính sáu phép so greedy, nhưng không qua ngưỡng nếu tính cả 12 phép so thăm dò của bảng. Đây là dấu hiệu cần kiểm tra lại, không phải kết luận. Sau core-ILP lợi thế đó không còn thấy rõ.
- **Kết quả phụ thuộc seed train.** Ở hai lớp có ý nghĩa, hiệu âm ở cả 5 seed, nhưng chỉ 3/5 seed có p < 0.05 và một seed gần như bằng `lpdual` (−0.001). Nếu bỏ hai seed kém nhất, hiệu còn −0.007 và −0.005
  (p = 0.03 và 0.04), không qua ngưỡng Bonferroni. Nếu lấy seed làm đơn vị, p khoảng 0.05 (t-test, 5 seed). Phép kiểm định chính lấy instance làm đơn vị, nên kết luận áp dụng cho trung bình của 5 mô hình này,
  không cho mọi lần train.
- **Giới hạn.** Một lượt đo, một máy, 4 tiến trình song song, một ngân sách mỗi m. Cửa sổ tăng theo một lịch duy nhất; `lpdual` và `gnn_lp` có thể hợp với lịch khác nhau.

### 2.14 Lặp lại với mười seed train mới, m = 10

Ở §2.13, `gnn_lp` kém `lpdual` ở n = 250 và 500 với m = 10, nhưng chủ yếu do hai trong năm seed. Mục này hỏi kết quả đó có đúng cho
quy trình train hay chỉ cho năm mô hình đã train.

- **Chọn trước khi chạy.** Thiết kế được commit trước khi train và đo (0f59933), sau khi đã thấy kết quả §2.13.
- **Mô hình.** Mười seed train mới (5 tới 14), cùng dữ liệu train và thiết lập, không chọn và không bỏ seed nào. Train lại seed 0 và 2 bằng code hiện tại cho
  trọng số trùng từng bit với mô hình cũ, nên hai đợt seed cùng một quy trình.
- **Dữ liệu.** 200 instance mới mỗi lớp, n = 100, 250, 500. Ngân sách 2 s và vòng lặp như §2.13.
- **Kiểm định chính lấy seed làm đơn vị:** hiệu trung bình của từng seed, t-test hai phía trên mười seed, ngưỡng Bonferroni 0.05/3 = 0.0167. Năm mô hình cũ không được gộp vào.

Kiểm định theo instance như §2.13, để đối chiếu. Hiệu dương nghĩa là `gnn_lp` tốt hơn:

| lớp | ngân sách (s) | gap lpdual | gap gnn_lp | hiệu | KTC 95% | p | gnn_lp hơn/kém |
|---|---|---|---|---|---|---|---|
| n = 100, m = 10 | 2 | 0.0513 | 0.0782 | −0.0269 | ±0.0172 | 5.5e-6 | 47/106 |
| n = 250, m = 10 | 2 | 0.0337 | 0.0626 | −0.0288 | ±0.0082 | 4e-11 | 55/142 |
| n = 500, m = 10 | 2 | 0.0205 | 0.0379 | −0.0174 | ±0.0049 | 5e-13 | 52/146 |

Kiểm định chính, theo seed. In đậm là có ý nghĩa sau Bonferroni:

| lớp | hiệu, trung bình 10 seed | KTC 95% qua seed | p qua seed | số seed có hiệu âm | hiệu, seed kém nhất | hiệu, seed tốt nhất |
|---|---|---|---|---|---|---|
| n = 100, m = 10 | **−0.0269** | ±0.0106 | 3e-4 | 9 | −0.0398 | +0.0087 |
| n = 250, m = 10 | **−0.0288** | ±0.0064 | 3e-6 | 10 | −0.0378 | −0.0079 |
| n = 500, m = 10 | **−0.0174** | ±0.0020 | 9e-9 | 10 | −0.0204 | −0.0104 |

- **Với m = 10 và cùng ngân sách, `gnn_lp` kém `lpdual` ở cả ba lớp,** theo cả hai cách kiểm định. Kết quả ở n = 250 và 500 được lặp lại và không còn phụ thuộc vào vài seed cụ thể.
  Mức kém vẫn nhỏ về tuyệt đối: 0.017–0.029 điểm %.
- **Ở n = 100, hai lượt không giống nhau:** −0.003 (không có ý nghĩa) với năm seed cũ và −0.027 với mười seed mới. Mức kém dao động nhiều theo seed, nên năm seed là quá ít để kết luận ở lớp này.

Bảng dưới là phân tích thăm dò, làm sau khi thấy kết quả. "s, M = 30" là thời điểm xong cửa sổ đầu tiên; Spearman là tương quan qua mười seed giữa thời điểm đó và hiệu cuối.

| lớp | hiệu, greedy | s, lpdual, M = 30 | s, gnn_lp, seed nhanh nhất | s, gnn_lp, seed chậm nhất | hiệu, M = 30 | Spearman |
|---|---|---|---|---|---|---|
| n = 100, m = 10 | +0.0277 | 1.29 | 0.91 | 1.42 | −0.0441 | 0.68 |
| n = 250, m = 10 | −0.0058 | 1.71 | 0.88 | 1.70 | −0.0411 | 0.85 |
| n = 500, m = 10 | 0.0000 | 1.84 | 0.99 | 1.70 | −0.0237 | 0.68 |

- **Phần kém nằm ở cửa sổ, không ở greedy.** Greedy của hai khoá gần bằng nhau; ở n = 100, `gnn_lp` còn hơn 0.028 điểm % (p qua seed 0.003, chưa hiệu chỉnh). Nhưng cửa sổ của phần lớn seed giải xong
  nhanh hơn và cho nghiệm kém hơn. Seed nào có cửa sổ khó gần như của `lpdual` thì hiệu cuối cũng gần 0 hơn; seed 8 là ví dụ rõ nhất. Đây là tương quan trên mười seed, không phải bằng chứng nhân quả.
- **Tiêu chí chọn checkpoint không thấy khác biệt này.** Greedy ratio trên val của mười seed đều nằm trong 0.9797–0.9804.
- **Giới hạn.** Các seed chỉ khác nhau ở khởi tạo và thứ tự batch; tập train, cỡ train n = 50 và kiến trúc không đổi. Một ngân sách, một lịch cửa sổ, một lượt đo. Cỡ train khác: §2.15. m = 30 chưa được lặp lại.

### 2.15 Train ở n = 250, m = 10

Mọi mô hình ở §2.12–2.14 đều train ở n = 50. Mục này hỏi phần kém ở m = 10 có phải do cỡ train đó hay không. Có ba lượt đo, gọi là lượt 3, 4 và 5
(§2.13 là lượt 1, §2.14 là lượt 2). Lượt 3 bị nhiễu thời gian. Phép so giữa hai cỡ train dựa trên lượt 4. Phép so giữa mô hình n = 250 và `lpdual` dựa trên lượt 5, ở cuối mục: không thấy khác biệt có ý nghĩa.

- **Mô hình.** Mười seed train (0 tới 9), 1000 instance n = 250, m = 10, các thiết lập khác như cũ, không chọn và không bỏ seed nào.
- **Nhãn.** Ở n = 250, HiGHS không chứng minh được tối ưu trong thời gian hợp lý. Nhãn lấy từ core-ILP theo thứ tự `lpdual`: cửa sổ 30, rồi cửa sổ 40 quanh nghiệm đó.
  Nhãn gần tối ưu, không được chứng minh.

**Lượt 3.** Thiết kế được commit trước khi train và đo (16784ee). Mười mô hình mới chạy trên ba bộ test của §2.14, `lpdual` được đo lại một lần mỗi instance.
Bốn cột giữa so với `lpdual` trong cùng lượt; ba cột cuối so với mười seed n = 50 của §2.14 (Welch t-test, mốc chung cho hai lượt).

| lớp | gap lpdual | gap gnn_lp n = 250 | hiệu | KTC 95% qua seed | p qua seed | hiệu so với n = 50 | p Welch | gap lpdual, lượt 2 / lượt 3 |
|---|---|---|---|---|---|---|---|---|
| n = 100, m = 10 | 0.1231 | 0.1019 | +0.0211 | ±0.0062 | 2.8e-5 | −0.0400 | 2.8e-6 | 0.0573 / 0.1453 |
| n = 250, m = 10 | 0.0501 | 0.0482 | +0.0018 | ±0.0050 | 0.44 | +0.0294 | 2.7e-7 | 0.0523 / 0.0536 |
| n = 500, m = 10 | 0.0349 | 0.0372 | −0.0023 | ±0.0029 | 0.11 | +0.0113 | 2.3e-6 | 0.0338 / 0.0377 |

**Lượt 3 ở n = 100 không dùng được.** Bước greedy của `lpdual` là một lượng việc cố định, nên thời gian của nó cho biết máy có bị chậm hay không. Bảng dưới là trung vị (ms) theo từng phần năm của lượt đo:

| lớp | lượt | phần 1 | phần 2 | phần 3 | phần 4 | phần 5 |
|---|---|---|---|---|---|---|
| n = 100, m = 10 | 2 | 2.1 | 2.0 | 2.1 | 2.1 | 2.2 |
| n = 100, m = 10 | 3 | 3.1 | 2.5 | 14.4 | 18.4 | 16.0 |
| n = 100, m = 10 | 4 | 1.4 | 1.4 | 1.4 | 1.4 | 1.4 |
| n = 250, m = 10 | 2 | 3.1 | 3.2 | 3.1 | 3.3 | 3.6 |
| n = 250, m = 10 | 3 | 2.8 | 2.9 | 2.9 | 3.0 | 3.1 |
| n = 250, m = 10 | 4 | 2.5 | 2.4 | 2.4 | 2.4 | 2.4 |
| n = 500, m = 10 | 2 | 4.9 | 4.9 | 34.9 | 5.8 | 5.1 |
| n = 500, m = 10 | 3 | 6.4 | 7.0 | 9.7 | 6.6 | 6.9 |
| n = 500, m = 10 | 4 | 4.2 | 4.2 | 4.2 | 4.3 | 4.3 |
| n = 250, m = 10 | 5 | 3.6 | 3.4 | 2.6 | 2.5 | 2.5 |
| n = 500, m = 10 | 5 | 4.3 | 4.3 | 4.3 | 4.2 | 4.2 |

- Ở n = 100, bước greedy trong ba phần năm sau của lượt 3 chậm hơn lượt 2 khoảng 7–9 lần. Gap của `lpdual` tăng từ 0.0573 lên 0.1453 trên cùng 200 instance. Hiệu +0.0211 vì vậy không phải bằng chứng cho `gnn_lp`.
- Quan sát khi tìm nguyên nhân, không lưu số liệu: các đợt chậm kéo dài 1–3 s, nhiều khả năng đến từ máy chủ Windows: chúng làm chậm mọi tiến trình cùng lúc và xảy ra cả khi không có việc gì khác chạy trong WSL.
- **Lượt 2 cũng bị nhiễu ở phần thứ ba của n = 500.** Bỏ các instance bị nhiễu (bước greedy chậm nhất của instance trên 3 lần trung vị; tính sau khi thấy số liệu; 16, 38 và 65 instance ở n = 100, 250 và 500) không đổi kết luận của §2.14:
  hiệu là −0.031, −0.029 và −0.022 ở n = 100, 250 và 500, p qua seed đều dưới 3e-4.
  Cách lọc này không phát hiện được một lượt bị nhiễu gần hết, như lượt 3 ở n = 100, vì khi đó chính trung vị cũng tăng.
- Lượt 3 còn một điểm yếu trong thiết kế: `lpdual` chỉ được đo một lần và luôn chạy đầu tiên, còn t-test theo seed coi lần đo đó là chính xác.

**Lượt 4.** Thiết kế được commit sau khi thấy lượt 3 và trước khi sinh dữ liệu của lượt 4 (5e5f956). Các điểm khác lượt 3:

- 200 instance mới mỗi lớp. Hai mươi mô hình (mười seed n = 250 và mười seed n = 50 của §2.14) chạy trong cùng một lượt.
- `lpdual` được đo năm lần mỗi instance. 25 lần chạy của một instance theo thứ tự ngẫu nhiên.
- Mỗi lần chạy chỉ bắt đầu khi máy yên, và được chạy lại (tối đa năm lần thử) nếu ngay sau đó máy không yên. Quy tắc này giống nhau cho mọi khoá.
- Kiểm định: Welch t-test trên gap trung bình của từng seed hoặc từng lần đo `lpdual`, ngưỡng 0.05/3 = 0.0167 cho mỗi phép so.

Trong các lần chạy được giữ lại, thời gian bước greedy gần như không đổi ở cả ba lớp (bảng trên). Số lần chạy lại không được lưu, nhưng tổng thời gian đo (khoảng 127 phút, so với tối thiểu 125) cho thấy rất ít. Trong ngoặc là khoảng qua năm lần đo hoặc mười seed:

| lớp | gap lpdual | gap gnn_lp n = 50 | gap gnn_lp n = 250 |
|---|---|---|---|
| n = 100, m = 10 | 0.0488 (0.0485 / 0.0491) | 0.0714 (0.0406 / 0.0849) | 0.0533 (0.0469 / 0.0670) |
| n = 250, m = 10 | 0.0406 (0.0401 / 0.0410) | 0.0767 (0.0539 / 0.0917) | 0.0523 (0.0455 / 0.0676) |
| n = 500, m = 10 | 0.0271 (0.0270 / 0.0273) | 0.0467 (0.0382 / 0.0517) | 0.0320 (0.0271 / 0.0414) |

Hiệu dương nghĩa là vế đầu tốt hơn. In đậm là có ý nghĩa sau Bonferroni. Khoảng tin cậy chỉ tính dao động qua seed và qua lần đo, với 200 instance cố định. Hai cột cuối là kiểm định theo instance, để đối chiếu.

| phép so | lớp | hiệu | KTC 95%, cận dưới | KTC 95%, cận trên | p Welch | instance hơn/kém | p Wilcoxon |
|---|---|---|---|---|---|---|---|
| n = 250 so với lpdual (chính) | n = 100, m = 10 | −0.0045 | −0.0099 | +0.0009 | 0.09 | 54/84 | 0.11 |
| n = 250 so với lpdual (chính) | n = 250, m = 10 | **−0.0116** | −0.0165 | −0.0068 | 4e-4 | 78/114 | 3e-4 |
| n = 250 so với lpdual (chính) | n = 500, m = 10 | **−0.0049** | −0.0082 | −0.0017 | 0.008 | 79/118 | 0.005 |
| n = 250 so với n = 50 | n = 100, m = 10 | **+0.0181** | +0.0084 | +0.0277 | 0.001 | 109/50 | 2e-5 |
| n = 250 so với n = 50 | n = 250, m = 10 | **+0.0244** | +0.0164 | +0.0324 | 8e-6 | 156/42 | 1e-17 |
| n = 250 so với n = 50 | n = 500, m = 10 | **+0.0147** | +0.0108 | +0.0185 | 3e-7 | 167/33 | 1e-22 |
| n = 50 so với lpdual (lặp lại §2.14) | n = 100, m = 10 | **−0.0226** | −0.0313 | −0.0139 | 2e-4 | 45/104 | 1e-5 |
| n = 50 so với lpdual (lặp lại §2.14) | n = 250, m = 10 | **−0.0360** | −0.0430 | −0.0290 | 1e-6 | 42/151 | 7e-18 |
| n = 50 so với lpdual (lặp lại §2.14) | n = 500, m = 10 | **−0.0196** | −0.0221 | −0.0171 | 3e-8 | 41/159 | 2e-18 |

- **Mô hình train ở n = 250 kém ít hơn nhiều, nhưng không vượt `lpdual` ở lớp nào.** Trong lượt này nó vẫn kém có ý nghĩa ở n = 250 và 500 (0.012 và 0.005 điểm %). Lượt 5 không xác nhận điều đó.
  Ở n = 100 hiệu là −0.0045, không có ý nghĩa.
- **Tính cả dao động giữa các instance, chưa loại trừ được một lợi thế nhỏ ở n = 100.** Khoảng tin cậy 95% theo instance (thăm dò) là ±0.0111, ±0.0060 và ±0.0034 quanh hiệu ở n = 100, 250 và 500.
  Ở n = 100, cận trên là +0.0066, lớn hơn nhiều so với +0.0009 trong bảng. Ở n = 250 và 500, khoảng vẫn nằm dưới 0.
- **Mức kém giảm khoảng 80%, 68% và 75%** ở n = 100, 250 và 500 so với mô hình train ở n = 50. Đây là ước lượng điểm. Bootstrap theo instance và seed cho khoảng 56–81% ở n = 250 và 63–91% ở n = 500;
  ở n = 100 tỉ lệ này gần như không xác định được (44–148%).
- **Kết quả §2.14 được lặp lại** trên dữ liệu mới, với `lpdual` đo năm lần: mô hình n = 50 kém ở cả ba lớp.
- **Lượt 3 và lượt 4 khác nhau ở phép so chính** với n = 250: +0.0018 (không có ý nghĩa) và −0.0116. Năm lần đo `lpdual` ở lượt 4 chỉ lệch nhau 0.0009, nên việc đo một lần khó giải thích chênh lệch này;
  khả năng cao hơn là do instance khác nhau, điều mà kiểm định theo seed không tính đến. Trung bình hai lượt với trọng số bằng nhau (tính sau) là −0.0049 (p qua seed 0.047) ở n = 250 và −0.0036 (p = 0.019) ở n = 500,
  không qua ngưỡng 0.0167. Vậy "kém có ý nghĩa" ở hai lớp này chỉ dựa trên lượt 4. Đó là lý do có lượt 5.
  Phép so giữa hai cỡ train cùng chiều ở n = 250 và 500 trong cả hai lượt.

Bảng dưới là phân tích thăm dò. "M = 30" là nghiệm tốt nhất sau cửa sổ đầu tiên, "s, M = 30" là thời điểm xong cửa sổ đó hoặc bị ngân sách cắt. Hiệu là so với `lpdual`.

| lớp | hiệu greedy, n = 50 | hiệu greedy, n = 250 | hiệu M = 30, n = 50 | hiệu M = 30, n = 250 | s M = 30, lpdual | s M = 30, n = 50 | s M = 30, n = 250 |
|---|---|---|---|---|---|---|---|
| n = 100, m = 10 | +0.0230 | +0.0153 | −0.0383 | −0.0059 | 1.18 | 0.93 | 1.28 |
| n = 250, m = 10 | +0.0160 | +0.0125 | −0.0528 | −0.0136 | 1.60 | 0.96 | 1.67 |
| n = 500, m = 10 | −0.0022 | +0.0005 | −0.0310 | −0.0057 | 1.73 | 0.86 | 1.71 |

- **Khác biệt giữa hai cỡ train nằm ở cửa sổ.** Greedy của hai nhóm gần bằng nhau. Tỉ lệ cửa sổ đầu bị ngân sách 2 s cắt ở n = 100, 250 và 500 là 22%, 56% và 60% với mô hình n = 250,
  gần với 18%, 47% và 61% của `lpdual`, còn mô hình n = 50 chỉ 9–11%. Cửa sổ của mô hình n = 50 giải xong nhanh hơn và cho nghiệm kém hơn, như ở §2.14.
- **Greedy ratio trên val của mười mô hình n = 250** nằm trong 0.9951–0.9953. Số này đo trên val n = 250, nên không so được với 0.9797–0.9804 ở §2.14 (val n = 50).
- **Giới hạn.** Hai nhóm khác nhau cả cỡ train lẫn nguồn nhãn: nhãn n = 50 là tối ưu đã chứng minh, nhãn n = 250 dựng từ thứ tự `lpdual`, nên có thể đẩy mô hình về phía cửa sổ của `lpdual`.
  Số item trong tập train cũng gấp 5 lần. Vì vậy chưa tách được phần nào do cỡ train. Mười seed dùng chung một tập train. Chỉ thử m = 10, một ngân sách và một lịch cửa sổ.

**Lượt 5.** Lượt 3 và lượt 4 không thống nhất, và t-test theo seed coi các instance là cố định. Lượt 5 đo lại phép so chính. Thiết kế được commit sau khi thấy các lượt trước và trước khi sinh dữ liệu (a3812ac):

- 500 instance mới mỗi lớp, n = 250 và 500. Mười mô hình n = 250 như lượt 3 và 4, không bỏ seed nào. Không chạy mô hình n = 50.
- `lpdual` được đo hai lần mỗi instance. Thứ tự ngẫu nhiên, quy tắc máy yên, ngân sách 2 s và lịch cửa sổ như lượt 4.
- **Kiểm định chính tính cả dao động giữa seed lẫn giữa instance** (gọi là kiểm định hai chiều): bình phương sai số chuẩn là tổng của hai phần đó. Ngưỡng 0.05/2 = 0.025. Kiểm định này được chọn sau khi thấy các lượt trước, và chặt hơn kiểm định theo seed.
- Phân tích thứ hai: gộp 900 instance của lượt 3, 4 và 5. Nó chứa số liệu đã thấy trước khi thiết kế, nên không phải xác nhận độc lập.

Lượt 3 và 4 được tính lại bằng cùng kiểm định. Hiệu dương nghĩa là GNN tốt hơn. In đậm: p dưới 0.025.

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

- **Không thấy khác biệt có ý nghĩa giữa mô hình n = 250 và `lpdual`**, ở cả hai lớp, trong lượt 5 cũng như khi gộp ba lượt. Mức kém có ý nghĩa ở lượt 4 không được xác nhận.
- **Đây không phải bằng chứng hai bên bằng nhau.** Ở n = 500, hiệu âm trong cả ba lượt và khoảng tin cậy chỉ vừa chạm 0, nên một mức kém nhỏ vẫn có thể có.
  Theo lượt 5, lợi thế của GNN, nếu có, không quá khoảng 0.004 điểm % ở n = 250 và 0.0003 điểm % ở n = 500 (cận trên của khoảng 95%).
- **Tốc độ máy.** Bước greedy trong hai phần năm đầu của n = 250 chậm hơn phần còn lại khoảng 1.4 lần (bảng thời gian ở trên), dưới mức 2 lần đã định để coi là nhiễu. Thứ tự chạy ngẫu nhiên nên hai bên chịu như nhau.
- Với kiểm định theo seed như §2.14, lượt 5 cho p = 0.46 và 0.04; với Wilcoxon theo instance, p = 0.15 và 0.008. Hai kiểm định này mỗi cái bỏ qua một nguồn dao động, và không phải kiểm định đã định trước.

**Kiểm định hai chiều cho mô hình n = 50 (tính sau).** Các kết luận ở §2.13–2.14 dùng kiểm định bỏ qua một trong hai nguồn dao động, nên được tính lại. In đậm: dưới ngưỡng đã định của lượt đó (0.0083 cho lượt 1, 0.0167 cho lượt 2 và 4).

| lớp | lượt | hiệu | KTC 95% hai chiều | p hai chiều |
|---|---|---|---|---|
| n = 100, m = 10 | 1 | −0.0032 | ±0.0217 | 0.76 |
| n = 250, m = 10 | 1 | −0.0165 | ±0.0165 | 0.05 |
| n = 500, m = 10 | 1 | −0.0106 | ±0.0104 | 0.05 |
| n = 100, m = 10 | 2 | **−0.0269** | ±0.0196 | 0.008 |
| n = 250, m = 10 | 2 | **−0.0288** | ±0.0100 | 2e-7 |
| n = 500, m = 10 | 2 | **−0.0174** | ±0.0052 | 5e-10 |
| n = 100, m = 10 | 4 | **−0.0226** | ±0.0162 | 0.007 |
| n = 250, m = 10 | 4 | **−0.0360** | ±0.0107 | 5e-9 |
| n = 500, m = 10 | 4 | **−0.0196** | ±0.0047 | 3e-13 |

- **Mô hình train ở n = 50 kém `lpdual` ở cả ba lớp m = 10 trong cả lượt 2 và lượt 4**, cũng theo kiểm định này. Lượt 1, chỉ có năm seed, tự nó không đủ.
- Lợi ích của cỡ train n = 250 so với n = 50 ở lượt 4 cũng giữ được khi tính cả hai nguồn dao động: p = 0.014, 9e-6 và 1e-7 ở n = 100, 250 và 500.

### 2.16 Phân tích độ nhạy, tính sau khi đã thấy kết quả

Ba phép kiểm tra dưới đây được thêm ngày 2027-01-02, sau mọi lượt đo, theo góp ý khi đọc bản thảo. Chúng chỉ dùng kết quả đã lưu, không chạy thêm
phép đo nào, và không thay thế các kiểm định đã định trước ở §2.12–2.15. Mã: `src/mkp/sensitivity.py`; `check_tables` tính lại cả ba bảng.

**Cách hiệu chỉnh cho 90 phép so cùng cửa sổ (§2.12).** "Mốc" là mẫu số khi tính gap: giá trị tốt nhất đã thấy, hoặc cận LP.

| hiệu chỉnh | kiểm soát | GNN hơn, mốc tốt nhất | GNN kém, mốc tốt nhất | GNN hơn, mốc LP | GNN kém, mốc LP |
|---|---|---|---|---|---|
| không | từng phép so, 0.05 | 3 | 67 | 3 | 67 |
| Bonferroni | sai lầm toàn họ, 0.05 | 0 | 56 | 0 | 56 |
| Holm | sai lầm toàn họ, 0.05 | 0 | 59 | 0 | 59 |
| Benjamini–Hochberg | tỉ lệ phát hiện sai, 0.05 | 2 | 66 | 2 | 66 |

- **Hai loại hiệu chỉnh bảo vệ hai thứ khác nhau.** Bonferroni và Holm giới hạn xác suất có ít nhất một kết luận sai trong cả 90 phép so. Benjamini–Hochberg chỉ giới hạn
  tỉ lệ kỳ vọng của kết luận sai trong số các kết luận được đưa ra, nên bảo vệ yếu hơn.
- Theo Benjamini–Hochberg, GNN hơn ở hai ô, đều là `gnn_lp` train đúng m: 10.250 với M = 10 (0.037 điểm %, p = 0.012) và 30.250 với M = 20 (0.020 điểm %, p = 0.036).
  Hai ô này không qua Holm. Câu "không GNN nào hơn có ý nghĩa" vì vậy chỉ đúng với hiệu chỉnh sai lầm toàn họ.
- Ở cả bốn cách, số ô GNN kém nhiều hơn hẳn số ô GNN hơn. Phần lớn là GNN không có LP features hoặc train sai m.

**Kiểm định tương đương (TOST), hậu nghiệm và thăm dò.** Câu hỏi: có loại được mọi chênh lệch từ 0.01 điểm % trở lên, ở cả hai chiều, không? Biên ±0.01 điểm % được chọn **sau khi đã thấy
kết quả**, nên phần này chỉ là thăm dò. Sai số chuẩn và bậc tự do lấy từ kiểm định hai chiều ở §2.15 (seed và instance đều ngẫu nhiên).
Hiệu là gap `lpdual` trừ gap `gnn_lp`. p < 0.05 đúng khi KTC 90% nằm trọn trong (−0.01; +0.01), in đậm. Bảng có mọi phép so `gnn_lp` với `lpdual` cùng ngân sách đã đo; p chưa hiệu chỉnh cho 22 dòng.

| lớp | lượt | train n | hiệu | KTC 90% | p TOST |
|---|---|---|---|---|---|
| n = 100, m = 10 | 1 | 50 | −0.0032 | [−0.0211; +0.0147] | 0.26 |
| n = 250, m = 10 | 1 | 50 | −0.0165 | [−0.0298; −0.0032] | 0.81 |
| n = 500, m = 10 | 1 | 50 | −0.0106 | [−0.0188; −0.0023] | 0.55 |
| n = 100, m = 10 | 2 | 50 | −0.0269 | [−0.0433; −0.0104] | 0.95 |
| n = 250, m = 10 | 2 | 50 | −0.0288 | [−0.0372; −0.0204] | 1.00 |
| n = 500, m = 10 | 2 | 50 | −0.0174 | [−0.0218; −0.0130] | 1.00 |
| n = 100, m = 10 | 4 | 50 | −0.0226 | [−0.0361; −0.0090] | 0.94 |
| n = 250, m = 10 | 4 | 50 | −0.0360 | [−0.0450; −0.0271] | 1.00 |
| n = 500, m = 10 | 4 | 50 | −0.0196 | [−0.0235; −0.0156] | 1.00 |
| n = 100, m = 10 | 3 | 250 | +0.0211 | [+0.0043; +0.0380] | 0.86 |
| n = 250, m = 10 | 3 | 250 | +0.0018 | [−0.0045; +0.0082] | **0.018** |
| n = 500, m = 10 | 3 | 250 | −0.0023 | [−0.0072; +0.0026] | **0.0051** |
| n = 100, m = 10 | 4 | 250 | −0.0045 | [−0.0146; +0.0056] | 0.18 |
| n = 250, m = 10 | 4 | 250 | −0.0116 | [−0.0179; −0.0054] | 0.67 |
| n = 500, m = 10 | 4 | 250 | −0.0049 | [−0.0087; −0.0012] | **0.014** |
| n = 250, m = 10 | 5 | 250 | −0.0014 | [−0.0061; +0.0032] | **0.0019** |
| n = 500, m = 10 | 5 | 250 | −0.0031 | [−0.0060; −0.0003] | **0.00017** |
| n = 250, m = 10 | 3, 4, 5 | 250 | −0.0030 | [−0.0071; +0.0011] | **0.0038** |
| n = 500, m = 10 | 3, 4, 5 | 250 | −0.0033 | [−0.0060; −0.0007] | **0.00014** |
| n = 100, m = 30 | 1 | 50 | +0.0103 | [−0.0089; +0.0295] | 0.51 |
| n = 250, m = 30 | 1 | 50 | −0.0060 | [−0.0197; +0.0077] | 0.31 |
| n = 500, m = 30 | 1 | 50 | +0.0024 | [−0.0017; +0.0064] | **0.00099** |

- **Mô hình train ở n = 250, lượt 5:** chênh lệch trung bình nhỏ hơn 0.01 điểm % ở cả n = 250 và n = 500. Gộp ba lượt cho cùng kết quả.
  Riêng lượt 4 ở n = 250 thì không: hiệu là −0.0116.
- **Tương đương trong biên không có nghĩa là bằng nhau.** Ở n = 500, KTC 90% của lượt 5 và của ba lượt gộp nằm hẳn dưới 0: số liệu vẫn hợp với một mức kém nhỏ của GNN.
- **Không chứng minh được tương đương** cho n = 100 (m = 10 và 30), cho n = 250 với m = 30, và cho mọi mô hình train ở n = 50 với m = 10.
- Biên 0.01 không nhỏ so với gap của chính `lpdual` (0.027–0.045 điểm % ở lượt 5). Với biên khác, xem KTC 90%: tương đương giữ được khi và chỉ khi khoảng đó nằm trong biên.
  Ở lượt 5, biên nhỏ nhất còn giữ được là khoảng 0.006 điểm % ở cả hai lớp.

**Mốc tính gap.** Hai phương pháp dùng chung một mốc trên mỗi instance, nên đổi mốc không đổi dấu của hiệu trên instance đó. Nhưng nó nhân mỗi hiệu với một hệ số riêng, nên độ lớn, trung bình và thứ
hạng trong Wilcoxon có thể đổi. Giá trị tối ưu thật nằm giữa giá trị tốt nhất đã thấy và cận LP. Bảng này tính lại mọi kiểm định với cận LP làm mốc, tức là đầu kia của khoảng đó.

| nhóm | số phép so | số kết luận đổi | hiệu trung bình đổi nhiều nhất, điểm % |
|---|---|---|---|
| 90 phép so cùng cửa sổ (§2.12) | 90 | 0 | 0.0456 |
| ngân sách cố định (§2.13–2.15) | 60 | 0 | 0.0004 |
| kiểm định tương đương ở trên | 22 | 0 | 0.0004 |

- "Kết luận đổi" nghĩa là sang phía bên kia của ngưỡng: với dòng đầu là một trong bốn cách hiệu chỉnh, với dòng hai là ngưỡng đã định của lượt đó. Dòng hai gồm 20 cặp (lớp, lượt, mô hình), mỗi cặp ba kiểm định: theo instance, theo seed, và hai chiều.
- Giá trị tốt nhất đã thấy thấp hơn cận LP nhiều nhất 3.2% trên OR-Library và 3.9% trên các bộ test cùng ngân sách.
- Đây là kiểm tra ở hai đầu của khoảng, không phải chứng minh cho mọi mốc ở giữa.

## 3. Diễn giải

- **Có LP features, mô hình học được gần như chính là khóa LP.** ρ = 0.98 với dual efficiency, và khi train đúng
  m, chất lượng của nó gần lpdual trên OR-Library: không khác có ý nghĩa ở m = 30, kém một chút ở m = 10 với
  M = 20–30 khi so cùng cỡ cửa sổ; nếu lpdual bị cắt ở thời gian của `gnn_lp` (M = 30) thì không khác có ý nghĩa (§2.12). Khi hai bên có cùng ngân sách, nó vẫn kém ở m = 10 (§2.13–2.14), còn mô hình train ở n = 250 kém ít hơn nhiều và không khác `lpdual` có ý nghĩa trong lượt đo lớn nhất (§2.15). Nó chỉ học lại cách dùng x_lp mà một khóa lexsort
  một dòng đã làm được. Không có LP features, mô hình hơn `scaled` nhưng không đạt tới khóa LP: cửa sổ của nó
  lệch dần khỏi cửa sổ lpdual khi n tăng.
- **Lợi thế đo được rất nhỏ.** Ở greedy, GNN không hơn chắc chắn ở đâu: các p nhỏ nhất là 0.03 (n50, m = 10) và 0.008–0.009 (n = 100 và 250, m = 30, thăm dò, §2.13), đều chưa hiệu chỉnh. Dấu hiệu ở m = 30 lặp lại qua 5 seed và cần kiểm tra lại. Trong core-ILP, lợi thế trung bình
  qua seed không quá 0.13 điểm %. Với m = 5 nó lặp lại ở core10 (cả hai kích thước) và ở n50/core20; với n50, nó lặp lại
  ở core10 khi m = 10 và core20 khi m = 30. Trên OR-Library nó không được xác nhận. Lợi thế này nhỏ hơn nhiều so với
  khoảng cách giữa các thủ tục (greedy → core: 0.8–1.6%). Lưu ý: gap 1e-4 của nhãn không đổi
  dấu của hiệu trên từng instance, vì hai phương pháp chia cho cùng một giá trị. Độ lớn và thứ hạng của hiệu có thể đổi rất ít (§2.16).
- **Core-ILP là phát hiện thực dụng nhất.** Trên dữ liệu tự sinh, một thủ tục cổ điển, không cần học, vượt HiGHS
  ở cùng thời gian, kể cả highspy có warm start, ở 19/20 phép so (§2.7). Trên OR-Library, phạm vi hẹp hơn: ở 5.100 lợi
  thế chỉ chắc chắn ở khoảng 15–35 ms (§2.9), còn ở 5.250 với M = 40, core-ILP mất lợi thế: gap hơi cao hơn HiGHS, không có ý nghĩa (§2.10). Ở n100 nó đạt 0.9998 trong khoảng
  1 s. Ở n50 lợi thế chỉ có trước khi HiGHS giải xong cả bài toán (khoảng 0.4 s).
- **Cách gọi solver đổi được kết luận.** Hai lượt đo trong cùng ngày, lệch phiên bản HiGHS
  hoặc số luồng giữa hai phía, đã cho kết luận khác ở n50. Phải cố định cả hai.
- HiGHS qua scipy có đường anytime dạng bậc thang: dưới 20 ms nó chưa có nghiệm tốt (ở n100
  chỉ 0.971). Warm start bằng greedy lấp khoảng trống này (0.9932 ở n100 với 20 ms).

- **Khoá quyết định cửa sổ, ILP khai thác nó.** Thiếu một trong hai thì mất lợi thế (§2.11). Vì vậy
  "lợi ích đến từ tìm kiếm chính xác" chỉ đúng khi cửa sổ được đặt bằng một khoá đủ tốt. LP-dual là khoá tốt nhất đã thử và
  không cần học. Khoá của GNN không có LP features cũng đủ để thắng HiGHS trên dữ liệu tự sinh với M ≥ 20, nhưng kém
  LP-dual ở n = 100.

### Giới hạn còn lại

- GNN chỉ train ở n = 50, trừ một cấu hình n = 250, m = 10 (§2.15). Trên OR-Library cb (n tới 500, m tới 30), GNN đã chạy ở cả 9 lớp (§2.12), nhưng
  core-ILP chỉ được so với HiGHS ở ba lớp 5.100, 10.100, 5.250 (§2.9–2.10).
- Chỉ một kiến trúc GNN, một kiểu sinh dữ liệu (Chu–Beasley), và các ngân sách, cửa sổ đã đo. Kết quả không nói về mọi heuristic học máy.
- Mỗi lớp OR-Library có 30 instance, nên chênh lệch dưới khoảng 0.1 điểm % ở n = 100 không phát hiện được (§2.12). Các bộ test ở §2.13 có 200 instance.
- Phép so cùng ngân sách (§2.13–2.15) chỉ có một ngân sách cho mỗi m và một lịch cửa sổ. Chỉ lượt 4 và 5 ở §2.15 đo `lpdual` nhiều lần và kiểm tra nhiễu của máy. Chỉ m = 10 được lặp lại với seed mới.
- Bảng §2 và §2.3–2.6 dùng HiGHS qua scipy, số luồng mặc định, nên đánh giá thấp HiGHS.
  Phép so với HiGHS cần đọc ở §2.7.
- Ba lượt đo ở §2.7 chạy trên cùng một máy, trong cùng một buổi; chưa thử máy khác. §2.6 chạy
  một lượt.
- Nhãn lưu trong dữ liệu m = 5 chỉ đúng tới gap 1e-4. Với hai tập test, sai lệch thật đã đo được: 6/400
  instance, nhiều nhất 0.01% (§1).

## 4. Hướng tiếp theo

1. **Train ở n lớn:** đã làm cho n = 250, m = 10 (§2.15). Còn lại: n = 500, m = 30, và tách ảnh hưởng của cỡ train khỏi nguồn nhãn. Ở đó HiGHS không giải chính xác được trong thời gian hợp lý, và core-ILP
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
$P -m pytest tests/test_mkp.py -q       # 100 test, CPU, < 15 s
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

Các khoá greedy trên OR-Library (§2.8, khoảng 5 giây):

```bash
mkdir -p data/orlib
for f in mknapcb{1..9} mkcbres; do
  curl -sSfL -o data/orlib/$f.txt https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/$f.txt
done
$P -m src.mkp.orlib --out results/MKP/orlib_greedy.json
```

Thời gian HiGHS tới tối ưu trên 5.100 (§2.9, cần `highspy`, khoảng 100 giây mỗi lượt, chạy nối tiếp):

```bash
for r in 1 2; do $P -m src.mkp.time_to_opt --out results/MKP/time_to_opt_5.100_r$r.json; done
```

Lớp khó hơn (§2.10, lượt 1 khoảng 8–10 phút mỗi lớp, lượt sau dùng `--limit 12`):

```bash
for c in 10.100 5.250; do
  $P -m src.mkp.time_to_opt --cls $c --limit 30 --windows 10 15 20 25 30 40 \
      --out results/MKP/time_to_opt_${c}_r1.json
done
$P -m src.mkp.time_to_opt --report results/MKP/time_to_opt_5.250_r*.json   # gap theo mốc chung
```

Ablation điểm và cửa sổ ngẫu nhiên (§2.11, khoảng 21 phút; cột HiGHS cần kết quả §2.9–2.10):

```bash
$P -m src.mkp.ablation --data 5.100 10.100 data/mkp/test_n50 data/mkp/test_n100 5.250 \
    --windows 10 20 30 --draws 3 --out results/MKP/ablation.json
```

Hai loại GNN trên OR-Library (§2.12, cần `highspy`). Các mô hình `gnn_s*.pt` (không có `--lp_feats`) và `gnn_lp_s*.pt`
train như ở phần §2.5 bên dưới. Phần đo mất khoảng 45 phút với 4 tiến trình:

```bash
R=results/MKP; C="5.100 5.250 5.500 10.100 10.250 10.500 30.100 30.250 30.500"
for m in 10 30; do
  $P -m src.mkp.generate data/mkp/train_m$m    --count 1000 --n 50 --m $m --seed $m        --highspy
  $P -m src.mkp.generate data/mkp/val_m$m      --count 200  --n 50 --m $m --seed $((m+1)) --highspy
  $P -m src.mkp.generate data/mkp/test_n50_m$m --count 200  --n 50 --m $m --seed $((m+2)) --highspy
  for s in 0 1 2 3 4; do
    $P -m src.mkp.gnn --train data/mkp/train_m$m --val data/mkp/val_m$m --seed $s --out $R/gnn_m${m}_s$s.pt
    $P -m src.mkp.gnn --train data/mkp/train_m$m --val data/mkp/val_m$m --seed $s --lp_feats \
        --out $R/gnn_lp_m${m}_s$s.pt
  done
done
list() { for s in 0 1 2 3 4; do echo gnn_s$s=$R/gnn$1_s$s.pt gnn_lp_s$s=$R/gnn_lp$1_s$s.pt; done; }
cp $R/gnn.pt $R/gnn_s0.pt; cp $R/gnn_lp.pt $R/gnn_lp_s0.pt   # seed 0 của bộ m = 5
$P -m src.mkp.gnn_orlib --data $C data/mkp/test_n50 data/mkp/test_n100 --windows 10 20 \
    --models $(list "") --out $R/gnn_orlib_m20.json
# Bản đã đo chia làm hai file: gnn_orlib_m30.json (ba lớp) và gnn_orlib_m30_rest.json (sáu lớp)
$P -m src.mkp.gnn_orlib --data $C --windows 30 --models $(list "") --out $R/gnn_orlib_m30.json
for m in 10 30; do
  $P -m src.mkp.gnn_orlib --data $m.100 $m.250 $m.500 --windows 10 20 30 --models $(list _m$m) \
      --out $R/gnn_orlib_matched_m$m.json
  $P -m src.mkp.gnn_orlib --data data/mkp/test_n50_m$m --windows 10 20 --models $(list _m$m) \
      --out $R/gnn_n50_matched_m$m.json
done
# Cùng thời gian, M = 30: khoảng 29 phút, rồi 3 phút cho lpdual+
for m in 10 30; do
  $P -m src.mkp.gnn_orlib --data $m.100 $m.250 $m.500 --windows 30 --equal_time \
      --models $(for s in 0 1 2 3 4; do echo gnn_lp_s$s=$R/gnn_lp_m${m}_s$s.pt; done) --out $R/gnn_orlib_equal_time_m$m.json
done
$P -m src.mkp.gnn_orlib --windows 30 --grow $R/gnn_orlib_equal_time_m{10,30}.json --out $R/gnn_orlib_equal_time_grow.json
$P -m src.mkp.gnn_orlib --report $R/gnn_orlib_m{20,30}.json $R/gnn_orlib_matched_m{10,30}.json   # mốc chung
```

Cùng ngân sách cố định trên sáu bộ test mới (§2.13, cần các mô hình `gnn_lp_m*_s*.pt` ở trên; sinh dữ liệu rồi đo khoảng 105 phút, 4 tiến trình):

```bash
R=results/MKP
for m in 10 30; do
  for n in 100 250 500; do
    $P -m src.mkp.generate data/mkp/test_n${n}_m$m --count 200 --n $n --m $m --seed $((1000*m+n)) --highspy --time_limit 0.8 --workers 4
  done
  $P -m src.mkp.fixed_budget --data data/mkp/test_n{100,250,500}_m$m --budget $([ $m = 10 ] && echo 2 || echo 5) \
      --models $(for s in 0 1 2 3 4; do echo gnn_lp_s$s=$R/gnn_lp_m${m}_s$s.pt; done) --out $R/fixed_budget_m$m.json
done
$P -m src.mkp.fixed_budget --report $R/fixed_budget_m{10,30}.json
```

Lặp lại với mười seed mới (§2.14; train khoảng 5 phút trên GPU khi chạy 4 seed một lúc, đo khoảng 55 phút, 4 tiến trình):

```bash
R=results/MKP
for s in $(seq 5 14); do
  $P -m src.mkp.gnn --train data/mkp/train_m10 --val data/mkp/val_m10 --seed $s --lp_feats --out $R/gnn_lp_m10_s$s.pt
done
for n in 100 250 500; do
  $P -m src.mkp.generate data/mkp/test2_n${n}_m10 --count 200 --n $n --m 10 --seed $((10001+n)) --highspy --time_limit 0.8 --workers 4
done
$P -m src.mkp.fixed_budget --data data/mkp/test2_n{250,500,100}_m10 --budget 2 \
    --models $(for s in $(seq 5 14); do echo gnn_lp_s$s=$R/gnn_lp_m10_s$s.pt; done) --out $R/fixed_budget_m10_run2.json
```

Train ở n = 250 (§2.15; nhãn train khoảng 55 phút với 4 tiến trình, train khoảng 6 phút trên GPU khi chạy 4 seed một lúc, đo lượt 3 khoảng 55 phút, lượt 4 khoảng 125 phút, lượt 5 khoảng 105 phút):

```bash
R=results/MKP
$P -m src.mkp.generate data/mkp/train_n250_m10 --count 1000 --n 250 --m 10 --seed 250 --core_labels --workers 4
$P -m src.mkp.generate data/mkp/val_n250_m10 --count 200 --n 250 --m 10 --seed 251 --core_labels --workers 4
for s in $(seq 0 9); do
  $P -m src.mkp.gnn --train data/mkp/train_n250_m10 --val data/mkp/val_n250_m10 --seed $s --lp_feats --out $R/gnn_lp_m10_n250_s$s.pt
done
# Lượt 3
$P -m src.mkp.fixed_budget --data data/mkp/test2_n{250,500,100}_m10 --budget 2 \
    --models $(for s in $(seq 0 9); do echo gnn_lp_s$s=$R/gnn_lp_m10_n250_s$s.pt; done) --out $R/fixed_budget_m10_run3.json
$P -m src.mkp.fixed_budget --report $R/fixed_budget_m10_run3.json --against $R/fixed_budget_m10_run2.json
# Lượt 4
for n in 100 250 500; do
  $P -m src.mkp.generate data/mkp/test3_n${n}_m10 --count 200 --n $n --m 10 --seed $((10002+n)) --highspy --time_limit 0.8 --workers 4
done
$P -m src.mkp.fixed_budget --data data/mkp/test3_n{250,500,100}_m10 --budget 2 --repeats 5 \
    --models $(for s in $(seq 5 14); do echo gnn_lp_n50_s$s=$R/gnn_lp_m10_s$s.pt; done) \
             $(for s in $(seq 0 9); do echo gnn_lp_n250_s$s=$R/gnn_lp_m10_n250_s$s.pt; done) --out $R/fixed_budget_m10_run4.json
# Lượt 5
for n in 250 500; do
  $P -m src.mkp.generate data/mkp/test4_n${n}_m10 --count 500 --n $n --m 10 --seed $((10003+n)) --highspy --time_limit 0.8 --workers 4
done
$P -m src.mkp.fixed_budget --data data/mkp/test4_n{250,500}_m10 --budget 2 --repeats 2 \
    --models $(for s in $(seq 0 9); do echo gnn_lp_n250_s$s=$R/gnn_lp_m10_n250_s$s.pt; done) --out $R/fixed_budget_m10_run5.json
$P -m src.mkp.fixed_budget --pool $R/fixed_budget_m10_run{3,4,5}.json
```

Phương sai giữa seed và đường ratio–thời gian (§2.5–2.6):

```bash
for s in 1 2 3 4; do
  $P -m src.mkp.gnn --train data/mkp/train --val data/mkp/val --lp_feats --seed $s \
      --out results/MKP/gnn_lp_s$s.pt
done
MODELS="gnn_lp_s0=results/MKP/gnn_lp.pt"
for s in 1 2 3 4; do MODELS="$MODELS gnn_lp_s$s=results/MKP/gnn_lp_s$s.pt"; done
for W in 10 15 20 30; do
  $P -m src.mkp.evaluate --test_dirs data/mkp/test_n50 data/mkp/test_n100 --models $MODELS \
      --budget_ms 200 --top_m $W --out results/MKP/eval_seeds_m$W.json
done
$P -m src.mkp.seeds results/MKP/eval_seeds_m{10,15,20,30}.json
for n in 50 100; do   # khoảng 25 / 40 phút
  $P -m src.mkp.anytime --test_dirs data/mkp/test_n$n --models gnn_lp=results/MKP/gnn_lp.pt \
      --out results/MKP/anytime_n$n.json
done
```

HiGHS qua highspy (§2.7, cần `highspy==1.16.1` để khớp số), khoảng 15 phút mỗi lượt với một
mô hình. `$MODELS` là danh sách 5 seed ở trên:

```bash
D="data/mkp/test_n50 data/mkp/test_n100"; B="5 10 20 50 100 200 500 1000 2000"
$P -m src.mkp.core_highspy --test_dirs $D --budget_ms $B --models $MODELS \
    --out results/MKP/core_highspy_r1.json
for r in 2 3; do
  $P -m src.mkp.core_highspy --test_dirs $D --budget_ms $B \
      --models gnn_lp_s0=results/MKP/gnn_lp.pt --out results/MKP/core_highspy_r$r.json
done
$P -m src.mkp.core_highspy --test_dirs $D --budget_ms --models $MODELS \
    --out results/MKP/core_highspy_gnn.json   # GNN so với HiGHS ở thời gian của GNN, khoảng 20 phút
NOLP="gnn_s0=results/MKP/gnn.pt"
for s in 1 2 3 4; do NOLP="$NOLP gnn_s$s=results/MKP/gnn_s$s.pt"; done
$P -m src.mkp.core_highspy --test_dirs $D --windows 10 20 30 --budget_ms --models $NOLP \
    --out results/MKP/core_highspy_gnn_nolp.json   # §2.11, GNN không có LP features, khoảng 17 phút
$P -m src.mkp.core_highspy --out results/MKP/core_highspy_r2.json --plot docs/mkp_anytime.png
```

`eval_v2_m*.json` lưu ratio từng instance (`per_instance`) và các phép so theo cặp
(`paired`). Bảng §2.3 tính từ `per_instance`. Dữ liệu sinh ở trên dùng gap 0, nên
có thể khác chút ít so với dữ liệu gốc (gap 1e-4). Kiểm tra nhãn của các tập test (§1):

```bash
$P -m src.mkp.check_labels data/mkp/test_n50 data/mkp/test_n100 data/mkp/test_n50_m10 data/mkp/test_n50_m30
```

Đối chiếu các ô trong bảng §2–2.15 với kết quả đã lưu, trừ số trích từ Rezoug và dòng exact (khoảng 10 giây, chỉ đọc):

```bash
$P -m src.mkp.check_tables
```
