import numpy as np
import pandas as pd
from imblearn import FunctionSampler
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, make_scorer,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

def filter_outliers(x, y):
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    outliers = (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)
    keep = ~outliers.any(axis=1)
    return x.loc[keep], y.loc[keep]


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


def scaler_name(step):
    return 'Không chuẩn hóa' if step == 'passthrough' else type(step).__name__


def print_comparison(search, metric):
    table = pd.DataFrame(search.cv_results_)
    table['Chuẩn hóa'] = table['param_scale'].map(scaler_name)
    table['FE'] = table['param_features'].map(
        lambda step: 'Tắt' if step == 'passthrough' else 'Bật'
    )
    comparison = table.pivot_table(index=['Chuẩn hóa', 'FE'],
                                   columns='param_select__percentile',
                                   values=f'mean_test_{metric}', aggfunc='max')
    comparison.columns.name = 'Giữ lại (%)'
    print(f'\n{metric} CV tốt nhất theo chuẩn hóa, FE và tỷ lệ giữ đặc trưng:')
    print(comparison.round(4).to_string())


def print_configuration(params, fitted, x_train):
    steps = fitted.named_steps
    example = steps['impute'].transform(x_train.iloc[:1])
    use_fe = params['features'] != 'passthrough'
    if use_fe:
        example = steps['features'].transform(example)
    selected = example.columns[steps['select'].get_support()]

    print('Thay số 0 bằng giá trị thiếu ở Glucose, BloodPressure, SkinThickness, Insulin và BMI')
    print('Lọc ngoại lệ IQR:', 'Bật' if params['outliers'] != 'passthrough' else 'Tắt')
    print('Điền thiếu:', params['impute__strategy'])
    print('Tạo thêm đặc trưng (FE):', 'Bật' if use_fe else 'Tắt')
    print('Chuẩn hóa:', scaler_name(params['scale']))
    print(f"Chọn đặc trưng theo ANOVA F: giữ {params['select__percentile']}% "
          f"({len(selected)}/{len(example.columns)} đặc trưng)")
    print('Các đặc trưng được giữ:', ', '.join(selected))
    print('Siêu tham số của mô hình:')
    for key, value in params.items():
        if key.startswith('model__'):
            print(f'  {key[7:]} = {value}')


def main():
    data = pd.read_csv('diabetes.csv')
    zero_columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    data[zero_columns] = data[zero_columns].replace(0, np.nan)
    x, y = data.drop(columns='Outcome'), data['Outcome']
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42) #shuffle: trộn dataset ngẫu nhiên và giữ tỉ lệ lớp khi chia fold

    preprocessing_grid = {
        'outliers': ['passthrough', FunctionSampler(func=filter_outliers, validate=False)],
        'impute__strategy': ['mean', 'median'],
        'features': ['passthrough', FunctionTransformer(add_features)],
        'scale': ['passthrough', StandardScaler(), RobustScaler()],
        'select__percentile': [50, 75, 100],
    }
    models = {
        'decision_tree': (DecisionTreeClassifier(criterion="entropy",random_state=42), {
            'model__max_depth': [3, 5, 7],
            'model__min_samples_leaf': [1, 5, 10],
            'model__class_weight': [None, 'balanced'], # balanced là để tăng trọng số của class ít hơn và giảm trọng số của class nhiều hơn --> giúp mô hình không bị thiên lệch về class nhiều hơn
        }),
        'svm': (SVC(), {
            'model__kernel': ['linear', 'rbf'],
            'model__C': [0.1, 1, 10], #mức phạt khi vi phạm, càng nhỏ thì mô hình càng mềm dẻo
            'model__class_weight': [None, 'balanced'],
        }),
    }

    rows = []
    configurations = {}
    scoring = {
        'accuracy': 'accuracy',
        'precision': make_scorer(precision_score, zero_division=0),
        'recall': 'recall',
        'f1': 'f1',
    }
    for name, (model, model_grid) in models.items():
        pipeline = Pipeline([
            ('outliers', 'passthrough'),
            ('impute', SimpleImputer().set_output(transform='pandas')),
            ('features', 'passthrough'),
            ('scale', 'passthrough'),
            ('select', SelectPercentile(score_func=f_classif)),
            ('model', model),
        ])
        param_grid = {**preprocessing_grid, **model_grid}
        if name == 'decision_tree':
            param_grid['scale'] = ['passthrough']

        search = GridSearchCV(
            pipeline, param_grid,
            scoring=scoring, cv=cv, refit=False, n_jobs=-1, error_score='raise',
        )
        print(f'\n=== {name} ===', flush=True)
        search.fit(x_train, y_train)
        cv_results = search.cv_results_
        for metric in scoring:
            print_comparison(search, metric)
            scores = cv_results[f'mean_test_{metric}']
            index = scores.argmax()
            params = cv_results['params'][index]
            best = clone(pipeline.set_params(**params)).fit(x_train, y_train)
            configurations[name, metric] = (params, best)
            pred = best.predict(x_test)
            use_outliers = params['outliers'] != 'passthrough'
            train_rows = len(filter_outliers(x_train, y_train)[0]) if use_outliers else len(x_train)

            print(f'\nCấu hình tốt nhất theo {metric} CV:')
            print_configuration(params, best, x_train)
            print('Confusion matrix [[TN, FP], [FN, TP]]:')
            print(confusion_matrix(y_test, pred, labels=[0, 1]))
            rows.append({
                'criterion': metric,
                'model': name,
                'train_rows': train_rows,
                'criterion_cv_mean': scores[index],
                'criterion_cv_std': cv_results[f'std_test_{metric}'][index],
                'accuracy_test': accuracy_score(y_test, pred),
                'precision_test': precision_score(y_test, pred, zero_division=0),
                'recall_test': recall_score(y_test, pred),
                'f1_test': f1_score(y_test, pred, zero_division=0),
            })

    results = pd.DataFrame(rows)
    print('\n', results.round(4).to_string(index=False), sep='')
    for metric in scoring:
        candidates = results[results['criterion'] == metric]
        top_score = candidates['criterion_cv_mean'].max()
        winners = candidates.loc[candidates['criterion_cv_mean'] == top_score, 'model']
        print(f'\n=== Mô hình tốt nhất theo {metric} CV: {", ".join(winners)} ===')
        print(f'{metric} CV trung bình: {top_score:.4f}')
        for name in winners:
            print(name)
            params, fitted = configurations[name, metric]
            print_configuration(params, fitted, x_train)


if __name__ == '__main__':
    main()



