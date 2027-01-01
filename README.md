# GNN cho bài toán Knapsack: khi nào học máy thắng được heuristic?

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![PyG](https://img.shields.io/badge/PyTorch%20Geometric-2.x-3c2179)

Dự án nghiên cứu này so sánh **Graph Neural Network** (có giám sát) và **học tăng
cường** (REINFORCE, DQN, S2V-DQN) với các solver cổ điển (DP, Branch & Bound,
Greedy, GA, HiGHS). Bài toán là **0/1 knapsack** và **multi-dimensional knapsack
(MKP)**. Mọi phương pháp được đo bằng chất lượng nghiệm so với tối ưu và thời
gian chạy.

## Kết quả chính

| | 0/1 knapsack (1 ràng buộc) | MKP (5 ràng buộc) |
|---|---|---|
| Khoảng cách Greedy → tối ưu | 0.04–1.4% | 0.9–1.7% (greedy theo khóa LP) |
| Giải chính xác | B&B: 0.2–2.6 ms (cross_scale); DP: 1.4 ms (Pisinger t5); GNN: 1.9–7.3 ms | HiGHS: 0.56 s (n=50), 5.1 s (n=100) |
| GNN tốt nhất so với khóa greedy | không hơn ở n ≥ 100; REINFORCE hơn 0.5 điểm % ở n ≤ 50 (một seed) | không hơn (so với greedy theo x_lp + dual) |
| Tương quan hạng của mô hình với khóa greedy | ρ = 0.78–0.97 (GNN, REINFORCE) | ρ = 0.98 |
| Phần cải thiện thật đến từ | DP trên top-m item | core-ILP quanh điểm cắt greedy |

**Kết luận.** Ở cả hai bài toán, GNN xếp hạng item gần giống khóa của greedy: v/w ở 0/1 KP, khóa LP
(x_lp, dual efficiency) ở MKP khi mô hình được cho nghiệm LP. Trên 0/1 KP, DQN sau khi train và S2V-DQN kém
Greedy 5–18 điểm %. Phần lớn cải thiện chất lượng đến từ bước tìm kiếm chính xác trên tập con, không đến từ
GNN; ở MKP, bước này cần một khóa đủ tốt để đặt cửa sổ, và khóa LP-dual (không cần học) là khóa tốt nhất đã thử. Trên MKP,
core-ILP cổ điển (không cần học) đạt 0.9990–0.9993 trong khoảng 145–195 ms, vượt
HiGHS mặc định dừng ở 200 ms (p < 1e-3). Trên dữ liệu tự sinh, ở cùng thời gian (12 ms tới 0.9 s, highspy một
luồng ở cả hai phía, 3 lượt đo), nó thắng HiGHS có warm start, trừ cửa sổ 10 item ở n50
(chênh lệch không có ý nghĩa, p = 0.06). Trên OR-Library, phạm vi hẹp hơn: ở lớp 5.100 lợi thế chỉ chắc chắn ở
khoảng 15–35 ms, còn ở 10.100 và 5.250 nó kéo dài tới vài giây. Lợi thế của GNN bên trong core-ILP lặp lại qua 5 seed nhưng nhỏ: 0.02% (cửa sổ
20, chỉ n50) và 0.04–0.11% (cửa sổ 10) trên dữ liệu tự sinh với m = 5, tối đa 0.13% với m = 10 và 30. Trên 9 lớp
OR-Library, không GNN nào hơn khóa LP có ý nghĩa sau Bonferroni; GNN không có LP features kém rõ ở hầu hết các lớp.
Với cùng một ngân sách thời gian trên sáu bộ test mới (n = 100–500, m = 10 và 30, 200 instance mỗi bộ), GNN có LP features không hơn khóa LP
có ý nghĩa ở lớp nào và kém có ý nghĩa ở hai lớp (n = 250 và 500, m = 10). Lặp lại với 10 seed train mới, nó kém ở cả ba lớp m = 10
(0.017–0.029 điểm %). Trong một lượt đo sau, mô hình train ở n = 250 với nhãn dựng từ khoá LP có mức kém nhỏ hơn 68–80% so với mô hình n = 50,
và trong lượt đo lớn nhất (500 instance mới mỗi lớp) không khác khóa LP có ý nghĩa ở n = 250 và 500.

Báo cáo đầy đủ:

- **[`docs/bao_cao.md`](docs/bao_cao.md): báo cáo chính theo cấu trúc bài báo, cả hai bài toán. Đọc file này trước.**
- [`docs/negative_result.md`](docs/negative_result.md): Phụ lục A, 0/1 knapsack, kết quả âm.
- [`docs/mkp_result.md`](docs/mkp_result.md): Phụ lục B, MKP, kết quả null (bản đầu ghi "dương yếu", đã hiệu chỉnh).

<details>
<summary>Bảng chi tiết 0/1 knapsack (cross_scale, train trên n 10–50)</summary>

| Solver | small (n 10–50) | n100 | n200 | thời gian ở n200 |
|---|---|---|---|---|
| DP | 1.0000 | 1.0000 | 1.0000 | 9.1 ms |
| **B&B** | **1.0000** | **1.0000** | **1.0000** | **2.6 ms** |
| GNN+DP | 0.9995 | 0.9992 | 0.9995 | 7.6 ms |
| GA | 0.9983 | 0.9980 | 0.9959 | 53.9 ms † |
| REINFORCE | 0.9937 | 0.9984 | 0.9991 | 4.8 ms † |
| Greedy | 0.9889 | 0.9986 | 0.9996 | 0.10 ms |
| DQN (`dqn_best.pt`, thực chất chưa train) | 0.9889 | 0.9986 | 0.9996 | 57.6 ms † |
| DQN (sau 60k bước) | 0.8612 | 0.8890 | 0.8923 | — |
| GNN | 0.9850 | 0.9975 | 0.9989 | 7.3 ms |
| S2V-DQN | 0.9385 | 0.8963 | 0.8957 | 169 ms † |

† Số của lần chạy đầu, không gồm dựng đồ thị, không ghi lại thiết bị. Các số còn lại đo cùng điều kiện: CPU, một luồng.

</details>

<details>
<summary>Bảng chi tiết MKP (Chu–Beasley, m = 5)</summary>

| Solver | n50 | n100 | thời gian |
|---|---|---|---|
| greedy_dual | 0.9807 | 0.9899 | ~2 ms |
| greedy theo x_lp + dual (lpdual) | 0.9832 | 0.9913 | ~1.5 ms |
| GNN (không LP features) | 0.9726 | 0.9822 | ~1.3 ms |
| GNN + LP features | 0.9824 | 0.9910 | ~2.8 ms |
| HiGHS dừng ở 200 ms | 0.9983 | 0.9983 | 200 ms |
| lpdual + core20 | 0.9990 | 0.9993 | 145–195 ms |
| GNN + LP + core20 | 0.9993 | 0.9993 | 150–200 ms |
| HiGHS chính xác | 1.0000 | 1.0000 | 0.56 s / 5.1 s (median) |

Thời gian HiGHS chính xác được ghi lúc sinh dữ liệu: scipy, số luồng mặc định, gap 1e-4, 4 tiến trình song song.

</details>

## Cài đặt

Cần Python ≥ 3.10.

```bash
git clone https://github.com/Luongday/gnn-knapsack-heuristic.git
cd gnn-knapsack-heuristic
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q src/scripts/test_solvers.py              # kiểm tra cài đặt
```

- **Đúng phiên bản đã dùng trong báo cáo** (Python 3.14; thay `cu130` bằng `cpu` nếu không có GPU):
  `pip install -r requirements.txt -c requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu130`.
- **GPU NVIDIA:** `pip install -r requirements.txt` có thể cài bản torch chỉ chạy CPU.
  Cài bản CUDA trước, ví dụ:
  `pip install torch --index-url https://download.pytorch.org/whl/cu130`.
  Card RTX 50xx cần wheel CUDA ≥ 12.8.
- **torch-geometric:** nếu `pip` báo lỗi, cài theo
  [hướng dẫn chính thức](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

Mọi lệnh bên dưới chạy từ thư mục gốc repo. `data/` và `results/` được sinh ra khi
chạy và không được commit.

## Bắt đầu nhanh: MKP

Toàn bộ pipeline MKP nằm trong `src/mkp/` và chạy xong trong khoảng 30 phút trên
4 CPU + 1 GPU.

```bash
P=python
$P -m src.mkp.mkp                                            # self-check
$P -m pytest tests/test_mkp.py -q                            # 100 test, CPU
$P -m src.mkp.generate data/mkp/train     --count 1000 --n 50  --m 5 --seed 0
$P -m src.mkp.generate data/mkp/val       --count 200  --n 50  --m 5 --seed 1
$P -m src.mkp.generate data/mkp/test_n50  --count 200  --n 50  --m 5 --seed 2
$P -m src.mkp.generate data/mkp/test_n100 --count 200  --n 100 --m 5 --seed 3
$P -m src.mkp.gnn --train data/mkp/train --val data/mkp/val --out results/MKP/gnn_lp.pt --lp_feats
$P -m src.mkp.evaluate --test_dirs data/mkp/test_n50 data/mkp/test_n100 \
    --models gnn_lp=results/MKP/gnn_lp.pt --budget_ms 10 50 200 --top_m 20 \
    --out results/MKP/eval_v2_m20.json
```

## 0/1 knapsack

### Sinh dữ liệu

```bash
# Tương quan yếu, nhãn tối ưu bằng ILP (PuLP/CBC): samples min_n max_n
python src/scripts/Generate_Data.py 1001 10 50 -p data/cross_scale/train_small -s 0
python src/scripts/Generate_Data.py 201  10 50 -p data/cross_scale/val_small   -s 100
python src/scripts/Generate_Data.py 201  10 50 -p data/cross_scale/test_small  -s 200

# Pisinger hard instances (type 5 = almost strongly correlated)
python src/scripts/Generate_Hard.py --type 5 --n_items 100 --num_instances 1400 --out_dir data/pisinger_t5/pool
```

`genhard` sinh instance theo id. Vì vậy hãy sinh một pool duy nhất rồi chia
train/val/test theo chỉ số file, để các tập không trùng instance.

### Huấn luyện

```bash
# Config GNN mặc định trỏ tới dữ liệu Pisinger, nên truyền đường dẫn cross_scale
python src/gnn/Run_train.py --config configs/gnn_supervised.yaml \
    --generated_dir data/cross_scale/train_small --val_dir data/cross_scale/val_small \
    --test_dir data/cross_scale/test_small --save_path results/GNN/gnn_best.pt
python src/rl/REINFORCE/Train_gnn_reinforce.py --config configs/reinforce.yaml \
    --hidden_dim 256 --num_layers 4 --pretrained results/GNN/gnn_best.pt
python src/rl/DQN/train_dqn.py                 --config configs/dqn.yaml
python src/rl/S2V_DQN/train_s2v_dqn.py         --config configs/s2v_dqn.yaml
```

Mọi script nhận `--device auto|cpu|cuda`. Thứ tự ưu tiên: tham số CLI, rồi config
YAML, rồi `auto`. Với DQN, `dqn_best.pt` đã đo được lưu trước
cập nhật gradient đầu tiên, nên nó là mạng khởi tạo ngẫu nhiên và trùng Greedy. Mô hình đã train là `dqn.pt`
(xem `docs/negative_result.md` §4).

### Đánh giá

```bash
# Chạy mọi solver trên một tập test rồi merge kết quả
python src/scripts/Run_all_evaluations.py \
    --dataset_dir data/cross_scale/test_small \
    --model_path results/GNN/gnn_best.pt \
    --dqn_model results/DQN/dqn_best.pt \
    --s2v_model results/S2V_DQN/s2v_dqn_full/s2v_dqn_full_best.pt --s2v_graph_type full \
    --reinforce_model results/GNN_REINFORCE/gnn_reinforce_knn/gnn_reinforce_knn.pt
# Tuỳ chọn: --skip bb ga | --only dp greedy gnn | --n 20 | --bb_timeout 30

# Mô hình có thật sự khác Greedy không?
python src/scripts/greedy_equivalence.py \
    --test_dirs data/cross_scale/test_small data/cross_scale/test_n100 \
    --models gnn=results/GNN/gnn_best.pt --top_m 30

# Kiểm định từng cặp với Greedy, và DQN best có khác mạng khởi tạo không (đọc results/ đã lưu)
python src/scripts/audit_kp01.py

# Đo lại thời gian mọi phương pháp trong cùng điều kiện (CPU, một luồng), khoảng 3 phút
python src/scripts/time_kp01.py

# Biểu đồ và dashboard
python src/scripts/plot_results.py --results_dir results/compare --out_dir plots/
streamlit run app.py
```

Mỗi solver cũng có script đánh giá riêng (`--dataset_dir`, `--out_csv`, và `--model_path`
với mô hình neural). Xem `--help` của từng file.

## Cấu trúc

```text
src/
├── mkp/            # Multi-dimensional knapsack
│   ├── mkp.py        # sinh instance, HiGHS exact/LP, greedy, subset/core ILP
│   ├── generate.py   # sinh dataset song song, nhãn tối ưu
│   ├── gnn.py        # GNN hai phía item–ràng buộc
│   ├── evaluate.py   # baseline, HiGHS theo ngân sách thời gian, so sánh theo cặp
│   ├── anytime.py    # đường ratio–thời gian, core-ILP so với HiGHS cùng thời gian
│   ├── core_highspy.py  # core-ILP so với highspy một luồng, cùng thời gian, có warm start
│   ├── seeds.py      # tổng hợp so sánh theo cặp qua nhiều seed train
│   ├── orlib.py      # khoá greedy trên OR-Library, so với Rezoug et al. (2022, 2025)
│   ├── time_to_opt.py  # thời gian HiGHS tới tối ưu trên OR-Library, so với core-ILP
│   ├── ablation.py     # core-ILP với điểm ngẫu nhiên, cửa sổ ngẫu nhiên
│   ├── gnn_orlib.py    # GNN có và không có LP features trên OR-Library, 5 seed
│   ├── check_labels.py # giải lại nhãn đã lưu với gap 0
│   └── check_tables.py # đối chiếu bảng trong docs/ với kết quả đã lưu
├── gnn/            # GNN có giám sát cho 0/1 KP (GIN + global context, đồ thị kNN/conflict)
├── rl/             # REINFORCE, DQN, S2V-DQN
├── solvers/        # DP, Greedy, GA, Branch & Bound
├── core/           # decode (greedy / DP-subset / beam), loader, config
└── scripts/        # sinh dữ liệu, đánh giá, phân tích, vẽ biểu đồ, test
tests/              # test MKP và bảng của báo cáo chính (pytest, CPU)
configs/            # YAML cho từng phương pháp
docs/               # báo cáo kết quả
app.py              # Streamlit dashboard
```

## Chỉ số đánh giá

- **ratio** = giá trị nghiệm / giá trị tối ưu (DP cho 0/1 KP, HiGHS cho MKP), lấy trung bình trên tập test.
- **thời gian** trên mỗi instance, gồm cả thời gian chạy mô hình và decode. Các script đánh giá riêng của 0/1 KP không tính
  dựng đồ thị; để so thời gian, dùng `src/scripts/time_kp01.py`.
- **feasibility**: mọi solver trong repo đều trả nghiệm khả thi. Decode greedy và
  bước lấp dung lượng đảm bảo điều này.

## Xử lý lỗi thường gặp

| Lỗi | Cách khắc phục |
|---|---|
| `FileNotFoundError: No instance_*.npz` | Sinh dữ liệu trước (xem mục Sinh dữ liệu) |
| Feature dim mismatch | Xoá `processed_dataset.pt` cũ trong thư mục dữ liệu |
| B&B chạy rất lâu | `--bb_timeout 30` hoặc `--skip bb` |
| B&B không chứng minh được tối ưu (Pisinger) | Tăng `--bb_max_nodes` (mặc định 2 triệu; 68/200 instance chạm giới hạn này) |
| `Torch not compiled with CUDA` | Dùng `--device cpu`, hoặc cài torch bản CUDA |
| `ModuleNotFoundError: No module named 'src'` | Chạy lệnh từ thư mục gốc repo |
