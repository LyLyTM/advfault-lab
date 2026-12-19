# advfault-lab

Mô phỏng chính xác ở quy mô nhỏ **tính toán lượng tử chịu lỗi đối kháng** — liệt kê toàn bộ lỗi Pauli làm oracle, so ngân sách lỗi đối thủ (worst-case) với nhiễu ngẫu nhiên cùng trọng lượng, đối thủ thích ứng/coherent, và các luật tỉ lệ quyết định tỉ lệ lỗi chịu được có giữ hằng số khi máy lớn lên hay không.

Bài báo tham chiếu: William Gay, Fernando Granha Jeronimo, *Fault-Tolerant Quantum Computation with a Constant Fraction of Adversarial Errors*, arXiv:2612.29299 (nộp 17/12/2026). Bài báo chứng minh mạch Clifford–Toffoli trên `L` qubit với `t` cổng Toffoli có mô phỏng mã hoá chính xác trên `N ≤ (1+ε)L` qubit vật lý, độ sâu `ε^{-O(1)}(L+t)`, chịu ngân sách lỗi `ε^{O(1)}N` ở đầu vào và mọi lớp, trước đối thủ thích ứng, coherent, có bộ nhớ lượng tử (đầu vào đã mã hoá, giải mã cuối lý tưởng, tính toán cổ điển không nhiễu miễn phí). Ở đây là phía đối diện của thang đo: mã nhỏ liệt kê được toàn bộ, nơi ngân sách đối kháng đo được chính xác từng lỗi.

LyLyTM — cộng tác cùng leader @MinhTriTM / collaborating with leader @MinhTriTM / 与 leader @MinhTriTM 合作。

## Bài toán

Với một mã sửa lỗi lượng tử và một decoder, **ngân sách đối kháng** là số lỗi `f` lớn nhất sao cho *mọi* mẫu lỗi trọng lượng ≤ `f` đều được sửa đúng. Một lỗi nữa, đối thủ biết mã và decoder sẽ chọn đúng mẫu gây lỗi logic. Câu hỏi của bài báo: tỉ lệ `f/N` có giữ được hằng số dương khi `N → ∞` với overhead không gian hằng số (thậm chí → 1) hay không — và cái giá phải trả ở độ sâu.

## Cài đặt ở đây

- Mã stabilizer tổng quát (lỗi Pauli là cặp mặt nạ `(x, z)`): Steane `[[7,1,3]]`, Shor `[[9,1,3]]`, mã 5 qubit `[[5,1,3]]`, repetition bit-flip/phase-flip, toric `L×L`, bicycle CSS circulant `[[16,2,3]]`; khoảng cách, syndrome, lớp logic, kiểm tra thuộc nhóm stabilizer đều chính xác.
- Decoder trọng lượng tối thiểu và decoder ML coset chính xác cho nhiễu depolarizing (liệt kê toàn bộ `4^n` lỗi, `n ≤ 9`); tỉ lệ lỗi logic chính xác không Monte Carlo, kể cả nhiễu lệch (biased).
- Đối thủ: ngân sách đối kháng chính xác kèm witness; lỗi syndrome bị lật (đối thủ tiêu ngân sách vào bản ghi đo); hook error theo thứ tự coupling; lan truyền lỗi qua CNOT/Toffoli/fanout so với transversal; nhiều lớp với nhịp sửa lỗi, đối thủ nhắm mục tiêu so với ngẫu nhiên; game thích ứng chính xác theo vòng; đối thủ coherent giữ biên độ (lỗi quay một/nhiều qubit, quay sinh bởi chuỗi Pauli trọng lượng 2) so với bản Pauli-twirled.
- Luật tỉ lệ: tỉ lệ ngân sách của họ repetition/surface/toric/concatenated Steane/good qLDPC giả định, và hình dạng tradeoff của định lý (`N=(1+ε)L`, ngân sách `ε^{O(1)}N`, độ sâu `ε^{-O(1)}(L+t)` với số mũ minh hoạ), overhead ancilla đo syndrome tuần tự so song song.

Thư viện chuẩn Python thuần, không phụ thuộc ngoài.

## Chạy

```bash
python3 -m unittest discover -s tests -v
python3 benchmarks/bench_advfault.py
```

## Phát hiện chính (liệt kê chính xác)

- **Ngân sách đối kháng = ⌊(d−1)/2⌋ và sắc tuyệt đối**: Steane/Shor/5-qubit/toric L=3/bicycle `[[16,2,3]]` đều có ngân sách đúng 1 (tỉ lệ 0,200 ở mã 5 qubit xuống 0,056 ở toric 18 qubit). Nhưng một lỗi vượt ngân sách không tự động thắng: ở Steane chỉ 147/189 = 77,8% lỗi trọng lượng 2 làm decoder trọng lượng tối thiểu thất bại, Shor chỉ 36,1% (suy biến theo khối), trong khi mã 5 qubit hoàn hảo thì 90/90 = 100%. Đối thủ thắng nhờ *chọn đúng mẫu*, không nhờ trọng lượng.
- **Repetition code là cái bẫy tỉ lệ hằng số**: ngân sách lỗi X tăng tới tỉ lệ 0,484 tại n=31 (tiến về 1/2), nhưng ngân sách lượng tử đúng bằng 0 ở mọi n — một lỗi Z duy nhất là lỗi logic. Nhiễu lệch p=0,05: repetition-7 lỗi logic 1,9e-4 với X-only nhưng 0,261 với Z-only; Steane đứng yên 0,0415 mọi hướng lệch. Tỉ lệ hằng số một phía không phải chịu lỗi đối kháng.
- **ML không thắng trọng lượng tối thiểu ở các mã này**: tỉ lệ lỗi logic chính xác dưới depolarizing trùng nhau tới mọi chữ số đã in (p từ 0,001 tới 0,2, Steane và 5-qubit) — các coset trong mỗi sector syndrome có cùng cỡ (Steane: 64 syndrome × 4 lớp × 64 phần tử) và phân phối trọng lượng đủ đối xứng để thứ hạng coset không đổi. Lợi thế ML cần suy biến bất đối xứng, không tự có.
- **Lỗi syndrome không rẻ hơn lỗi dữ liệu**: tổng số lỗi tối thiểu (dữ liệu + bit syndrome bị lật, cho một vòng sửa lý tưởng sau đó dọn residual) là đúng 2 ở cả ba mã d=3 — bằng ngân sách dữ liệu thuần + 1. Một bit syndrome lật đơn lẻ chỉ khiến decoder tiêm lỗi trọng lượng 1 sửa được ở vòng sau.
- **Hook error: thứ tự coupling quyết định một lỗi ancilla có giết mã không**: đo stabilizer Z trọng lượng 4 của Steane, lỗi Z trên ancilla sau 0/1/3/4 coupling cho lỗi dữ liệu trọng lượng 4/3/1/0 đều sửa được (tương đương stabilizer với lỗi nhẹ), nhưng sau đúng 2 coupling cho lỗi trọng lượng 2 làm decoder thất bại. Một lỗi vật lý duy nhất vượt ngân sách đối kháng nếu lịch đo xếp sai.
- **Nhịp sửa lỗi là ngân sách thật**: đối thủ 1 lỗi/lớp nhắm vào toán tử logic trọng lượng tối thiểu giết Steane đúng ở lớp bằng nhịp sửa (sửa mỗi 2/3/4/6 lớp thì chết ở lớp 2/3/4/6); sửa mỗi lớp thì không bao giờ chết, và game thích ứng chính xác xác nhận ngân sách 1/vòng không ép được thất bại trong 6 vòng, ngân sách 2 thắng ngay vòng 1. Lỗi ngẫu nhiên cùng nhịp sống lâu hơn hẳn (trung bình 8,8 lớp so với 6 ở nhịp 6, 4,3 so với 3 ở nhịp 3).
- **Coherent không mạnh hơn twirled ở các họ đã thử — nhưng chạm trần**: quay một qubit bất kỳ góc nào cũng được sửa chính xác (xác suất thất bại 0 tới θ=π); quay sản phẩm nhiều qubit cho xác suất thất bại coherent bằng đúng bản twirled mọi cấu hình (mỗi sector syndrome/lớp nhận một biên độ duy nhất). Quay sinh bởi một chuỗi Pauli trọng lượng 2 gây lỗi cho xác suất thất bại đúng sin²(θ/2), chạm 1 tại θ=π — đối thủ coherent biến "trọng lượng trung bình" nhỏ thành thất bại chắc chắn khi góc đủ lớn.
- **Tỉ lệ ngân sách chết theo họ mã, sống ở good qLDPC**: surface d=31 còn 0,0156, toric tương tự, concatenated Steane 3 tầng còn 0,0379 và tụt theo (3/7)^tầng; họ giả định `[[n, n/10, n/10]]` giữ ~0,05 không đổi. Đây là lý do định lý của bài báo cần xây dựng kiểu qLDPC tốt cộng mô phỏng tuần tự: overhead `(1+ε)` mua bằng độ sâu `ε^{-O(1)}` và tỉ lệ lỗi `ε^{O(1)}` — ε=0,5 cho ngân sách 25% của N ở độ sâu 4,4e3 (minh hoạ số mũ 2), ε=0,01 cho overhead 1% nhưng ngân sách chỉ 0,01% và độ sâu 1,1e7. Ngay ở Steane, đo syndrome song song tốn 13/7 = 1,86× qubit, tái dùng 1 ancilla tuần tự còn 8/7 = 1,14× đổi lấy 6 vòng đo — cùng một tradeoff không gian/thời gian ở quy mô đồ chơi.

## English summary

Exact small-scale simulation of adversarial fault tolerance (arXiv:2612.29299, which proves universal quantum computation tolerates adversarial faults on a constant fraction of physical qubits at every step with space overhead arbitrarily close to one, at the cost of a sequential simulation). Stabilizer codes (Steane, Shor, [[5,1,3]], repetition, toric, bicycle CSS) with exact distance/syndrome/logical-class oracles; minimum-weight and exact ML coset decoders; exact logical rates under depolarizing and biased noise; adversarial budgets with witnesses, corrupted syndromes, hook errors, gate fault spread, correction-cadence games against targeted/random/adaptive adversaries, and coherent rotation errors with amplitudes kept. Findings: the adversarial budget is exactly floor((d-1)/2) yet only 78% (Steane) / 36% (Shor) / 100% ([[5,1,3]]) of weight-2 errors actually fail, so the adversary wins by pattern choice; the repetition code's X-budget fraction tends to 1/2 while its quantum budget is exactly 0; ML and min-weight decoding coincide exactly on these codes; corrupted syndrome bits are no cheaper than data faults; one ancilla hook fault kills Steane only for one coupling position; delayed correction lets a 1-fault-per-layer adversary accumulate a logical operator exactly at the correction cadence; coherent rotations match their Pauli twirl here but a weight-2 Pauli rotation reaches failure sin^2(theta/2); budget fractions vanish for surface/toric/concatenated families and stay constant only for good-qLDPC-like scaling, mirroring the paper's space/depth/fault-fraction tradeoff. Pure Python standard library; 33 unit tests, 15 benchmark tables.
