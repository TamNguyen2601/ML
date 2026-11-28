# Hiểu chương trình dự đoán tiểu đường bằng Decision Tree và SVM

Hãy tưởng tượng bạn có một bảng gồm 768 dòng. Mỗi dòng là một hồ sơ có tám thông tin đầu vào và một cột đáp án tên là `Outcome`. Có 268 dòng mang nhãn 1 (có tiểu đường theo dữ liệu) và 500 dòng mang nhãn 0. Nếu che cột đáp án của một số dòng, liệu máy tính có đoán lại được không? Đó là câu hỏi của bài thực hành.

Một **đặc trưng** là một thông tin đầu vào, chẳng hạn tuổi. **Nhãn** là đáp án mà chương trình cần dự đoán. **Huấn luyện** nghĩa là cho một thuật toán xem các hồ sơ kèm đáp án để học quy luật. Quy luật học được gọi là **mô hình**. Vì có hai nhãn để chọn, đây là bài toán *phân loại nhị phân*.

## 1. Decision Tree học bằng những câu hỏi như thế nào?

Decision Tree nghĩa là **cây quyết định**. Hãy hình dung một trò chơi đoán nhãn. Bạn bắt đầu ở câu hỏi đầu tiên, gọi là *gốc*. Mỗi câu trả lời dẫn đến một nhánh. Khi đến điểm cuối, gọi là *lá*, bạn đọc nhãn dự đoán.

Ví dụ minh họa bằng sáu hồ sơ giả định:

| Glucose | 85 | 90 | 100 | 140 | 150 | 165 |
|---|---:|---:|---:|---:|---:|---:|
| Nhãn trong ví dụ | 0 | 0 | 0 | 1 | 1 | 1 |

Nếu hỏi “Glucose ≤ 120?”, ba hồ sơ bên trái đều có nhãn 0, ba hồ sơ bên phải đều có nhãn 1. Đây là cách chia tốt đối với sáu ví dụ trên vì mỗi nhánh gom được những hồ sơ cùng nhãn. Mốc 120 chỉ minh họa cách thuật toán học. Trong chương trình, cây tự thử các cột và mốc chia trên tập huấn luyện. Khi một nhánh còn lẫn nhiều nhãn, cây có thể hỏi tiếp về một cột khác. Khi dự đoán một hồ sơ mới, cây đi theo những câu hỏi đã học.

Cây càng sâu thì càng có thể hỏi chi tiết, đôi khi tới mức ghi nhớ vài hồ sơ riêng lẻ. Hiện tượng đạt điểm cao khi học nhưng dự đoán kém trên hồ sơ mới gọi là **học quá khớp**. Bài thử nhiều giới hạn độ sâu và số hồ sơ tối thiểu ở mỗi lá để xem cách nào dự đoán tốt hơn. Cây chủ yếu cần biết giá trị nào lớn hơn giá trị nào. Đổi thang đo vẫn giữ thứ tự này, nên trong bài cây chỉ chạy với dữ liệu không chuẩn hóa.

## 2. SVM phân loại bằng một đường biên như thế nào?

SVM là *Support Vector Machine*. Hãy tưởng tượng một tờ giấy có trục ngang là Glucose và trục dọc là BMI. Một hồ sơ có Glucose bằng 148 và BMI bằng 33,6 trở thành một chấm tại vị trí (148; 33,6). Tô hai màu theo nhãn 0 và 1. Bài toán bây giờ là tìm **đường biên** để một chấm mới rơi vào phía nào thì nhận nhãn tương ứng. Trong code có nhiều hơn hai đặc trưng, nhưng ta vẫn dùng ý tưởng phân chia hai phía ấy.

Có thể có nhiều đường cùng phân cách được hai nhóm. SVM tìm cách để hai nhóm có khoảng cách an toàn lớn quanh đường biên, đồng thời tính đến những hồ sơ nằm sai phía hoặc quá sát biên. Khoảng này gọi là **lề**. Những điểm có vai trò quyết định vị trí của đường biên gọi là **vector hỗ trợ**. Tham số `C` điều chỉnh mức phạt khi một điểm vi phạm lề. `linear` tạo biên thẳng trong hình hai chiều. `rbf` cho phép biên cong để mô tả quan hệ phức tạp hơn.

Vì khoảng cách có vai trò trong SVM, thang đo của các cột có thể ảnh hưởng đến kết quả. Ví dụ, chỉ cần đổi cách ghi tuổi từ năm sang tháng thì chênh lệch 2 năm đã thành 24 đơn vị. Bài thử SVM trên dữ liệu gốc và với hai cách đưa các cột về thang đo tương đương. Cả hai mô hình được so sánh bằng **recall của nhãn 1**: trong tất cả hồ sơ thực sự mang nhãn 1, mô hình nhận ra được bao nhiêu?

## 3. Đọc mã nguồn từ trên xuống

Các khối Python dưới đây ghép theo thứ tự thành một chương trình. Phiên bản được giải thích dùng bật/tắt lọc ngoại lệ, bỏ chuẩn hóa cho cây và chọn cấu hình theo recall. File Python đã chia sẻ trước đó có phiên bản chọn theo F1 và bỏ bước lọc. Bạn có thể nhận ra phiên bản đang đọc nhờ các dòng `outliers` và `scoring` ở dưới.

### 3.1. Nạp các công cụ

```python
"""So sánh Decision Tree và SVM theo recall. Đặt diabetes.csv cạnh file này."""
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn import FunctionSampler
from imblearn.pipeline import Pipeline
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
```

Dòng trong ba dấu ngoặc kép mô tả mục đích của file. `import` nạp một thư viện. `from ... import ...` lấy công cụ có tên cụ thể. `as pd` và `as np` đặt tên ngắn để dùng ở các dòng sau.

| Nhóm | Công việc |
|---|---|
| Path, pandas, numpy | Tìm file, đọc bảng và tính toán trên các cột |
| FunctionSampler, Pipeline | Ghép các bước xử lý và cho phép lọc bớt dòng trong khi học |
| SimpleImputer, FunctionTransformer, các scaler | Điền ô thiếu, gọi hàm tạo cột mới, thay đổi thang đo |
| SelectPercentile, f_classif | Chấm điểm rồi chọn các cột đầu vào |
| train_test_split, StratifiedKFold, GridSearchCV | Chia dữ liệu và thử các cấu hình |
| SVC, DecisionTreeClassifier | Tạo SVM và cây quyết định |
| sklearn.metrics | Chấm điểm dự đoán |

### 3.2. Chọn những dòng sẽ giữ lại khi bật lọc ngoại lệ

```python
def filter_outliers(x, y):
    """Chỉ lọc hàng trên phần dữ liệu dùng để fit."""
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    outliers = (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)
    keep = ~outliers.any(axis=1)
    return x.loc[keep], y.loc[keep]
```

`def` định nghĩa hàm. Hai đầu vào trong ngoặc là bảng đặc trưng `x` và danh sách nhãn `y`. Những dòng thụt vào bên dưới thuộc về hàm. Python chỉ thực hiện chúng khi hàm được gọi.

`quantile(0.25)` và `quantile(0.75)` tìm mốc 25% và 75% riêng cho từng cột. Khoảng giữa hai mốc gọi là IQR. Ví dụ, nếu một cột có Q1 = 20 và Q3 = 40, IQR = 20. Hai biên bằng 20 − 1,5 × 20 = −10 và 40 + 1,5 × 20 = 70. Giá trị 75 bị đánh dấu, còn 70 được giữ.

Các dấu `<` và `>` tạo bảng đúng/sai. Dấu `|` nghĩa là “hoặc”. `any(axis=1)` hỏi từng dòng có ít nhất một ô bị đánh dấu hay không. Dấu `~` đảo kết quả để lấy các dòng cần giữ. `return` trả cả đặc trưng lẫn nhãn có cùng chỉ số dòng. Khi tắt lọc, chương trình chuyển tất cả dòng sang bước kế tiếp.

### 3.3. Tạo thêm bảy đặc trưng (FE)

```python
def add_features(frame):
    frame = frame.copy()
    frame['glucose_bmi'] = frame['Glucose'] * frame['BMI']
    frame['insulin_log'] = np.log1p(frame['Insulin'])
    frame['insulin_glucose'] = frame['Insulin'] / frame['Glucose']
    frame['bmi_class'] = pd.cut(frame['BMI'], [-np.inf, 18.5, 25, 30, np.inf],
                                labels=False, right=False)
    frame['glucose_class'] = pd.cut(frame['Glucose'], [-np.inf, 100, 126, np.inf],
                                    labels=False, right=False)
    frame['age_group'] = pd.cut(frame['Age'], [-np.inf, 30, 45, 60, np.inf],
                                labels=False, right=False)
    frame['preg_high'] = (frame['Pregnancies'] >= 4).astype(int)
    return frame
```

Hàm nhận một bảng tên `frame`. `.copy()` tạo bản sao. Câu lệnh `frame['tên cột'] = ...` tính giá trị bên phải cho từng dòng rồi ghi vào cột bên trái. Khi bật FE (*feature engineering*), chương trình thêm cả bảy cột sau.

| Cột mới | Cách tính |
|---|---|
| glucose_bmi | Glucose × BMI |
| insulin_log | Logarit tự nhiên của (1 + Insulin), giúp thu hẹp khoảng cách giữa các giá trị lớn |
| insulin_glucose | Insulin chia cho Glucose sau khi đã xử lý ô thiếu |
| bmi_class | Mã 0, 1, 2, 3 cho các nhóm BMI chia tại 18,5; 25; 30 |
| glucose_class | Mã 0, 1, 2 cho các nhóm Glucose chia tại 100 và 126 |
| age_group | Mã 0, 1, 2, 3 cho các nhóm tuổi chia tại 30, 45 và 60 |
| preg_high | Bằng 1 nếu Pregnancies từ 4 trở lên, còn lại bằng 0 |

Ví dụ, `right=False` trong `pd.cut` đưa giá trị đúng bằng mốc vào nhóm bắt đầu tại mốc đó. Tuổi 45 thuộc nhóm từ 45 đến dưới 60. Khi FE tắt, mức chọn 75% tương ứng 6 trong 8 cột. Khi FE bật, bước chọn xét cả 15 cột. Mức 100% giữ toàn bộ cột đi vào bước này.

### 3.4. Đổi tên bước chuẩn hóa thành chữ dễ đọc

```python
def scaler_name(step):
    return 'Không chuẩn hóa' if step == 'passthrough' else type(step).__name__
```

Hàm trả về chuỗi “Không chuẩn hóa” khi bước xử lý được đặt là `passthrough` (đi xuyên qua). Với một bộ chuẩn hóa, `type(step).__name__` lấy tên lớp như `StandardScaler` để in lên bảng.

### 3.5. Tạo bảng so sánh các cách xử lý

```python
def print_comparison(search):
    # Mỗi ô là Recall CV trung bình cao nhất trong nhóm cấu hình tương ứng.
    table = pd.DataFrame(search.cv_results_)
    table['Chuẩn hóa'] = table['param_scale'].map(scaler_name)
    table['FE'] = table['param_features'].map(
        lambda step: 'Tắt' if step == 'passthrough' else 'Bật'
    )
    comparison = table.pivot_table(index=['Chuẩn hóa', 'FE'],
                                   columns='param_select__percentile',
                                   values='mean_test_score', aggfunc='max')
    comparison.columns.name = 'Giữ lại (%)'
    print('\nRecall CV tốt nhất theo chuẩn hóa, FE và tỷ lệ giữ đặc trưng:')
    print(comparison.round(4).to_string())
```

`search.cv_results_` chứa kết quả của từng cấu hình. `DataFrame` biến các kết quả đó thành bảng. `map` áp dụng một quy tắc cho từng giá trị trong cột. `lambda step: ...` là cách viết ngắn một hàm để đổi trạng thái FE thành “Bật” hoặc “Tắt”.

`pivot_table` gom kết quả thành bảng có hàng là cặp (chuẩn hóa, FE) và cột là tỷ lệ đặc trưng giữ lại. Với mỗi cấu hình, `mean_test_score` là điểm trung bình trên các phần validation trong quá trình chọn cấu hình. `aggfunc='max'` lấy điểm cao nhất trong nhóm. Chẳng hạn, ô ở hàng “RobustScaler, Bật”, cột 75 cho biết recall CV cao nhất mà SVM đạt được khi bật FE, chuẩn hóa bằng RobustScaler và giữ 75% cột. Những tham số khác có thể khác nhau giữa các ô. `round(4)` làm tròn khi in.

### 3.6. Đọc bảng và tách câu hỏi khỏi đáp án

```python
def main():
    data = pd.read_csv(Path(__file__).with_name('diabetes.csv'))
    zero_columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    data[zero_columns] = data[zero_columns].replace(0, np.nan)
    x, y = data.drop(columns='Outcome'), data['Outcome']
```

`main()` chứa công việc chính. `Path(__file__).with_name(...)` tìm CSV ngay cạnh file Python. `pd.read_csv` đọc bảng. Đây là dòng dữ liệu đầu tiên của file:

| Cột | Giá trị | Ý nghĩa trong bài |
|---|---:|---|
| Pregnancies | 6 | Số lần mang thai |
| Glucose | 148 | Chỉ số glucose |
| BloodPressure | 72 | Chỉ số huyết áp |
| SkinThickness | 35 | Độ dày nếp gấp da |
| Insulin | 0 | Chỉ số insulin. Chương trình đánh dấu số 0 ở cột này là thiếu dữ liệu |
| BMI | 33.6 | Chỉ số khối cơ thể |
| DiabetesPedigreeFunction | 0.627 | Chỉ số liên quan đến tiền sử tiểu đường trong gia đình |
| Age | 50 | Tuổi |
| Outcome | 1 | Nhãn kết quả được ghi trong bộ dữ liệu |

Trong năm cột được liệt kê ở `zero_columns`, chương trình quy ước số 0 là thiếu dữ liệu. `replace(0, np.nan)` đánh dấu những ô này để điền sau. Ở Pregnancies, 0 có nghĩa là chưa từng mang thai nên vẫn giữ. Phép gán cuối tạo hai biến: `x` gồm tám cột đầu vào và `y` chứa đáp án. Tách Outcome ra giúp mô hình không nhìn thấy đáp án trong các cột dùng để đoán.

### 3.7. Chia dữ liệu để học, chọn cấu hình và kiểm tra

```python
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

`test_size=0.2` dành 20% dữ liệu để kiểm tra cuối: 614 hồ sơ train, 154 hồ sơ test. `x_train` là câu hỏi để học, `y_train` là đáp án tương ứng. Cặp `x_test, y_test` dành cho lần đánh giá cuối. `stratify=y` giúp hai tập có tỷ lệ nhãn gần với bảng gốc. Số 42 cố định cách chia để có thể chạy lại.

Để chọn cách học trong 614 hồ sơ train, chương trình chia chúng thành năm phần (*fold*), có xáo trộn và giữ tỷ lệ nhãn gần nhau. Mỗi lượt lấy bốn phần để học, phần còn lại để chấm (*validation*). Đổi phần chấm năm lần rồi lấy điểm trung bình. Cách này gọi là *cross-validation* (CV). Cả năm lượt đều diễn ra bên trong tập train.

### 3.8. Liệt kê các cách chuẩn bị dữ liệu

```python
    preprocessing_grid = {
        'outliers': ['passthrough', FunctionSampler(func=filter_outliers, validate=False)],
        'impute__strategy': ['mean', 'median'],
        'features': ['passthrough', FunctionTransformer(add_features)],
        'scale': ['passthrough', StandardScaler(), RobustScaler()],
        'select__percentile': [50, 75, 100],
    }
```

Dấu ngoặc nhọn tạo một từ điển: bên trái là tên bước hoặc tham số, bên phải là danh sách các lựa chọn. Hai dấu gạch dưới trong `impute__strategy` chỉ rằng `strategy` thuộc bước `impute`.

| Tên | Các lựa chọn và ý nghĩa |
|---|---|
| outliers | Giữ toàn bộ dòng hoặc gọi hàm lọc IQR. `validate=False` để hàm làm việc trực tiếp với bảng pandas có phương thức `quantile` và `loc` |
| impute__strategy | Điền giá trị thiếu bằng trung bình hoặc trung vị của cột trên phần dùng để học. Với 2, 3, 10, trung bình là 5 và trung vị là 3 |
| features | Giữ đặc trưng gốc hoặc dùng `FunctionTransformer` để gọi hàm tạo thêm cột |
| scale | Giữ thang gốc, dùng StandardScaler (trừ trung bình, chia độ lệch chuẩn), hoặc RobustScaler (trừ trung vị, chia IQR). Lưới của cây sẽ được thu gọn bên dưới |
| select__percentile | Giữ các cột có điểm cao nhất theo các tỷ lệ 50%, 75% và 100%. Ví dụ tắt FE có 8 cột, giữ 75% còn 6 cột |

### 3.9. Khai báo hai mô hình và các siêu tham số

```python
    models = {
        'decision_tree': (DecisionTreeClassifier(random_state=42), {
            'model__max_depth': [3, 5, 7],
            'model__min_samples_leaf': [1, 5, 10],
            'model__class_weight': [None, 'balanced'],
        }),
        'svm': (SVC(), {
            'model__kernel': ['linear', 'rbf'],
            'model__C': [0.1, 1, 10],
            'model__class_weight': [None, 'balanced'],
        }),
    }
```

Siêu tham số là lựa chọn đặt trước khi học. Mỗi mục ở đây ghép một mô hình với các lựa chọn dành riêng cho nó. `None` là giá trị Python dùng cho trường hợp không đặt trọng số lớp riêng.

| Mô hình | Siêu tham số | Các giá trị thử | Ý nghĩa |
|---|---|---|---|
| Cây | max_depth | 3, 5, 7 | Giới hạn độ sâu của chuỗi câu hỏi |
| Cây | min_samples_leaf | 1, 5, 10 | Số mẫu tối thiểu ở một lá. Lá lớn hơn hạn chế việc học quy tắc từ vài mẫu riêng lẻ |
| SVM | kernel | linear, rbf | Cho phép đường biên tuyến tính hoặc đường biên cong |
| SVM | C | 0,1; 1; 10 | C lớn phạt mạnh hơn các vi phạm biên khi học |
| Cả hai | class_weight | None, balanced | Cho hai lớp trọng số mặc định hoặc tăng trọng số cho lớp ít mẫu |

### 3.10. Ghép các bước thành một pipeline

```python
    rows = []
    for name, (model, model_grid) in models.items():
        pipeline = Pipeline([
            ('outliers', 'passthrough'),
            ('impute', SimpleImputer().set_output(transform='pandas')),
            ('features', 'passthrough'),
            ('scale', 'passthrough'),
            ('select', SelectPercentile(score_func=f_classif)),
            ('model', model),
        ])
```

`rows = []` tạo danh sách rỗng để lưu kết quả. Vòng `for` thực hiện cùng một quy trình cho cây rồi đến SVM. `name` là tên, `model` là thuật toán đang xét, `model_grid` là các siêu tham số của thuật toán đó.

Đọc các cặp trong pipeline từ trên xuống. `set_output(transform='pandas')` giữ tên cột sau khi điền thiếu để hàm FE còn tìm được Glucose hoặc BMI. `f_classif` chấm riêng từng cột dựa trên mức chênh lệch giữa hai nhóm nhãn so với độ biến thiên trong nhóm. `SelectPercentile` giữ tỷ lệ cột có điểm cao theo cấu hình. Cuối cùng `model` học từ các cột được giữ.

Ví dụ với dòng đầu tiên trong CSV, Insulin bằng 0 được đánh dấu thiếu. Nếu dòng này ở validation và cấu hình chọn median, nó nhận trung vị insulin tính trên phần đang học. Nếu bật FE, dòng có thêm glucose_bmi = 148 × 33,6 = 4.972,8. Pipeline giúp từng lượt học tính riêng các thống kê từ dữ liệu train. Bước lọc dòng của imblearn chỉ chạy khi học, nên cả hai mô hình được chấm trên cùng các hồ sơ validation hoặc test.

### 3.11. Thử tất cả cấu hình và chọn theo recall

```python
        param_grid = {**preprocessing_grid, **model_grid}
        if name == 'decision_tree':
            param_grid['scale'] = ['passthrough']

        search = GridSearchCV(
            pipeline, param_grid,
            scoring='recall', cv=cv, refit=True, n_jobs=-1, error_score='raise',
        )
        print(f'\n=== {name} ===', flush=True)
        search.fit(x_train, y_train)
        print_comparison(search)
```

`{**preprocessing_grid, **model_grid}` gộp hai từ điển thành một lưới cho mô hình hiện tại. `if` kiểm tra tên mô hình. Với cây, dòng tiếp theo chỉ cho phép bỏ qua chuẩn hóa. Khi vòng lặp sang SVM, chương trình tạo lưới mới có đủ ba lựa chọn.

`scoring='recall'` chọn cấu hình có recall trung bình cao nhất qua năm fold. `refit=True` dùng cấu hình thắng để học lại từ toàn bộ tập train, có áp dụng lọc dòng nếu cấu hình đó bật lọc. `n_jobs=-1` cho phép dùng nhiều lõi CPU, `error_score='raise'` báo lỗi trực tiếp nếu huấn luyện thất bại. `search.fit(...)` mới là lệnh bắt đầu thử. Dòng in tên mô hình xuất hiện trước các kết quả vì quá trình học cần thời gian.

| Mô hình | Tổ hợp tiền xử lý | Tổ hợp siêu tham số | Cấu hình | Lượt học qua 5 fold |
|---|---:|---:|---:|---:|
| Decision Tree | 2 lọc × 2 điền × 2 FE × 1 thang đo × 3 tỷ lệ = 24 | 3 × 3 × 2 = 18 | 432 | 2.160 |
| SVM | 2 lọc × 2 điền × 2 FE × 3 thang đo × 3 tỷ lệ = 72 | 2 × 3 × 2 = 12 | 864 | 4.320 |

Hai mô hình có 1.296 cấu hình, tương ứng 6.480 lượt học để tính điểm CV, sau đó thêm hai lượt học lại.

### 3.12. Dùng cấu hình thắng để dự đoán

```python
        best = search.best_estimator_
        pred = best.predict(x_test)
        score = (best.predict_proba(x_test)[:, 1] if name == 'decision_tree'
                 else best.decision_function(x_test))
        params = search.best_params_
        use_outliers = params['outliers'] != 'passthrough'
        train_rows = len(filter_outliers(x_train, y_train)[0]) if use_outliers else len(x_train)
```

`best_estimator_` lấy pipeline đã học lại. `pred` chứa nhãn dự đoán 0 hoặc 1 cho từng hồ sơ test. `score` cung cấp điểm liên tục để đánh giá khả năng xếp hạng. Với cây, `[:, 1]` lấy cột xác suất của lớp 1 cho mọi dòng. Với SVM, `decision_function` cho điểm thể hiện vị trí tương đối so với biên quyết định.

`best_params_` lưu toàn bộ lựa chọn thắng. `!=` nghĩa là “khác”. `use_outliers` đúng khi cấu hình chọn lọc. `len(...)` đếm số dòng và `[0]` lấy bảng đặc trưng từ cặp (đặc trưng, nhãn) mà hàm lọc trả về. Phép tính này cho biết số hồ sơ dùng trong lần học lại.

### 3.13. In cấu hình và đếm các kiểu dự đoán

```python
        print('\nCấu hình tốt nhất theo recall CV:')
        print('Lọc ngoại lệ:', use_outliers)
        print('Tạo thêm đặc trưng:', params['features'] != 'passthrough')
        print('Chuẩn hóa:', scaler_name(params['scale']))
        for key in ['impute__strategy', 'select__percentile', *model_grid]:
            print(f'{key}: {params[key]}')
        print('Confusion matrix [[TN, FP], [FN, TP]]:')
        print(confusion_matrix(y_test, pred, labels=[0, 1]))
```

`print` hiển thị thông tin trên màn hình. `f'{key}: {params[key]}'` chèn tên tham số và giá trị vào chuỗi. `confusion_matrix(y_test, pred, labels=[0, 1])` đối chiếu nhãn thật trước, nhãn dự đoán sau.

**Ma trận nhầm lẫn.** Bảng sau minh họa cách đọc một kết quả với 154 dòng test. Các số dùng để giải thích phép tính, không phải kết quả xác nhận của lần tối ưu theo recall.

| Nhãn thật ↓ / Dự đoán → | 0 | 1 |
|---|---:|---:|
| 0 | 64 đúng âm (TN) | 36 báo dương nhầm (FP) |
| 1 | 9 bỏ sót (FN) | 45 đúng dương (TP) |

### 3.14. Tính các chỉ số cho từng mô hình

```python
        rows.append({
            'model': name,
            'train_rows': train_rows,
            'recall_cv': search.best_score_,
            'recall_cv_std': search.cv_results_['std_test_score'][search.best_index_],
            'accuracy_test': accuracy_score(y_test, pred),
            'precision_test': precision_score(y_test, pred, zero_division=0),
            'recall_test': recall_score(y_test, pred, zero_division=0),
            'f1_test': f1_score(y_test, pred, zero_division=0),
            'roc_auc_test': roc_auc_score(y_test, score),
        })
```

`append` thêm một dòng vào danh sách. `recall_cv` là điểm CV của cấu hình thắng. `recall_cv_std` là độ lệch chuẩn qua các fold: giá trị càng lớn thì điểm giữa các fold càng dao động. Các cột kết thúc bằng `_test` dùng 154 hồ sơ dành riêng từ đầu. `zero_division=0` trả về 0 khi mẫu số của chỉ số bằng 0.

| Chỉ số | Câu hỏi mà chỉ số trả lời | Ví dụ từ bảng |
|---|---|---|
| Recall | Trong những người thật sự mang nhãn 1, mô hình tìm đúng bao nhiêu? | 45 / (45 + 9) = 83,3% |
| Precision | Trong những người được dự đoán là 1, bao nhiêu người thực sự mang nhãn 1? | 45 / (45 + 36) = 55,6% |
| Accuracy | Trong tất cả hồ sơ, tỷ lệ đoán đúng là bao nhiêu? | (64 + 45) / 154 = 70,8% |
| F1 | Precision và recall cân bằng đến mức nào? | 2 × TP / (2 × TP + FP + FN) = 66,7% |
| ROC-AUC | Điểm mô hình có xu hướng xếp người mang nhãn 1 cao hơn người mang nhãn 0 đến mức nào? | Cần điểm của từng hồ sơ. Cây dùng `predict_proba`, SVM dùng `decision_function` |

Ưu tiên recall giúp tập trung vào số ca bị bỏ sót. Ví dụ cực đoan, nếu dự đoán cả 154 người là dương tính, mô hình tìm đủ 54 ca nhưng cũng đánh dấu nhầm cả 100 ca âm tính. Vì thế hãy báo cáo recall cùng precision, FP và FN.

### 3.15. So sánh hai mô hình

```python
    results = pd.DataFrame(rows)
    print('\n', results.round(4).to_string(index=False), sep='')
    print('Mô hình tốt nhất theo recall CV:', results.loc[results['recall_cv'].idxmax(), 'model'])
```

Khối này thụt vào ít hơn `rows.append`, nghĩa là nó chạy sau khi vòng lặp đã xử lý cả hai mô hình. `pd.DataFrame(rows)` tạo bảng hai dòng. `idxmax()` tìm chỉ số dòng có recall CV cao nhất, rồi `.loc[..., 'model']` lấy tên mô hình ở dòng đó. Nếu điểm bằng nhau, lệnh lấy dòng đầu tiên đạt điểm cao nhất. Dùng điểm test để mô tả hiệu quả cuối cùng sau khi đã chọn mô hình bằng CV.

### 3.16. Điểm bắt đầu khi bấm Run

```python
if __name__ == '__main__':
    main()
```

Python đọc file từ trên xuống và ghi nhận các định nghĩa hàm. Khi chạy trực tiếp file, điều kiện này đúng và `main()` được gọi. Vì vậy để theo dõi một lần chạy, hãy bắt đầu từ `main()`, rồi quay lên phần định nghĩa khi gặp tên hàm như `add_features`.

## 4. Chạy chương trình trên máy

1. Mở thư mục dự án trong PyCharm. Đặt file chương trình và `diabetes.csv` trong cùng thư mục. Nếu code dùng `pd.read_csv('diabetes.csv')`, chọn chính thư mục này làm working directory khi chạy. Biểu thức `Path(__file__).with_name('diabetes.csv')` tìm CSV cạnh file Python.
2. Chọn Python interpreter của dự án. Nếu đã tạo môi trường `.venv`, mở Terminal tại thư mục dự án và chạy lệnh dưới đây. Môi trường này chứa các thư viện riêng của bài.
3. Chạy lệnh thứ hai nếu file chương trình tên là `main.py`. Nếu tên là `diabetes_gridsearch_scalers.py`, thay tên file ở cuối lệnh. Cũng có thể mở file rồi nhấn **Run** trong PyCharm.

```powershell
.\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn imbalanced-learn
.\.venv\Scripts\python.exe main.py
```

`pandas` đọc và xử lý bảng. `numpy` hỗ trợ tính toán và biểu diễn ô thiếu. `scikit-learn` cung cấp mô hình và công cụ đánh giá. Bản có lọc dòng dùng thêm `imbalanced-learn`, được nhập trong Python bằng tên `imblearn`. Nếu gặp `No module named 'imblearn'`, kiểm tra interpreter trong cấu hình Run có trùng với interpreter vừa cài thư viện hay không. Nếu gặp `FileNotFoundError`, kiểm tra tên và vị trí CSV ở bước 1.
