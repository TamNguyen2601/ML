# Phân loại bệnh tiểu đường bằng cây quyết định và SVM

Dự án so sánh cây quyết định (`DecisionTreeClassifier`) và máy vectơ hỗ trợ (`SVC`) trên bộ dữ liệu [diabetes.csv](diabetes.csv). Mục tiêu là tìm mô hình và cách tiền xử lý có **recall** cao nhất. Recall cho biết trong các mẫu thực sự có nhãn `Outcome = 1`, mô hình nhận diện đúng bao nhiêu phần trăm.

## Dữ liệu

Bộ dữ liệu có 768 mẫu, gồm tám đặc trưng đầu vào (`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`) và nhãn nhị phân `Outcome`. Có thể mở [report.html](report.html) bằng trình duyệt để xem thống kê từng biến, tương quan và các dòng dữ liệu mẫu.

## Cách chạy

Từ thư mục chứa [main.py](main.py) và `diabetes.csv`, chạy các lệnh sau trong PowerShell trên Windows với Python 3.13. Nếu đã có môi trường `.venv`, có thể bỏ qua lệnh đầu tiên.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn imbalanced-learn
.\.venv\Scripts\python.exe main.py
```

## Quy trình thực nghiệm

1. Chương trình coi số 0 ở năm cột `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` và `BMI` là giá trị thiếu. Sau đó, chương trình chia 80% dữ liệu để huấn luyện và 20% để kiểm thử, giữ tỷ lệ nhãn giữa hai tập với `random_state=42`.
2. Với mỗi mô hình, `GridSearchCV` dùng kiểm định chéo phân tầng 5 phần trên tập huấn luyện để so sánh các cấu hình. Các lựa chọn gồm điền thiếu bằng trung bình hoặc trung vị, bật hoặc tắt lọc ngoại lệ theo khoảng tứ phân vị (IQR), tạo thêm đặc trưng và giữ 50%, 75% hoặc 100% đặc trưng theo điểm ANOVA F. Khi bật lọc ngoại lệ, chỉ các hàng dùng để huấn luyện ở từng lượt mới được lọc.
3. Với cây quyết định, chương trình thử các giá trị độ sâu, số mẫu tối thiểu ở nút lá và trọng số lớp. Với SVM, chương trình thử nhân tuyến tính hoặc RBF, tham số `C`, trọng số lớp và ba phương án xử lý thang đo gồm giữ nguyên, dùng `StandardScaler` hoặc `RobustScaler`.

## Đọc kết quả

Chương trình in kết quả ra terminal. Cột `recall_cv` là recall trung bình qua 5 phần kiểm định và là tiêu chí chọn mô hình cuối cùng. Các cột có hậu tố `_test` cho biết accuracy, precision, recall, F1 và ROC AUC trên tập kiểm thử riêng.

Ma trận nhầm lẫn có dạng `[[TN, FP], [FN, TP]]`. Để biết mô hình bỏ sót bao nhiêu mẫu có nhãn `Outcome = 1`, xem ô `FN` ở hàng thứ hai, cột đầu tiên.
