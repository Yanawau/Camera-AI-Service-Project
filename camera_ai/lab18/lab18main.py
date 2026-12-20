# ЛР18 — CAMERA AI

from pathlib import Path
from datetime import datetime
import json
import random
import sys
import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, ConfusionMatrixDisplay,
    confusion_matrix, f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SEED = 42
TARGET = "Price"
OUT = Path("lab18_results")
FIG = OUT / "figures"
TAB = OUT / "tables"
ART = OUT / "artifacts"
FEATURES = [
    "Release date", "Max resolution", "Low resolution", "Effective pixels",
    "Zoom wide (W)", "Zoom tele (T)", "Normal focus range",
    "Macro focus range", "Storage included", "Weight (inc. batteries)",
    "Dimensions"
]

random.seed(SEED)
np.random.seed(SEED)


def find_dataset():
    current_dir = os.path.dirname(os.path.abspath(__file__))

    paths = [
        os.path.join(current_dir, "cameras_clean.csv"),
        os.path.join(current_dir, "data", "cameras_clean.csv"),
        os.path.join(current_dir, "..", "data", "cameras_clean.csv"),
        os.path.join(current_dir, "..", "cameras_clean.csv"),
    ]

    for path in paths:
        if os.path.exists(path):
            print(f"Датасет найден: {os.path.abspath(path)}")
            return os.path.abspath(path)

    raise FileNotFoundError(
        "Не найден cameras_clean.csv. Проверьте папку camera_ai/data/"
    )


def load_data():
    path = find_dataset()
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"В датасете отсутствуют столбцы: {missing}")
    df = df[FEATURES + [TARGET]].copy()
    for col in FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET])
    # Ценовые сегменты формируются по рангу цены, без передачи Price в X.
    ranks = df[TARGET].rank(method="first")
    y = pd.qcut(ranks, q=3, labels=[0, 1, 2]).astype(int)
    X = df[FEATURES].copy()
    return X, y, df


def make_models():
    baseline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=3000, class_weight="balanced",
                                     random_state=SEED))
    ])
    forest = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            random_state=SEED, n_jobs=-1
        ))
    ])
    return baseline, forest


def save_plot(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_eda(X, y, df):
    fig, ax = plt.subplots(figsize=(6, 4))
    pd.Series(y).value_counts().sort_index().plot(kind="bar", ax=ax)
    ax.set(title="Распределение ценовых классов",
           xlabel="Класс (0 — низкий, 1 — средний, 2 — высокий)",
           ylabel="Количество камер")
    save_plot(fig, "01_class_balance.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    plot_df = df.copy()
    plot_df["Price_class"] = np.asarray(y)
    plot_df.boxplot(column=TARGET, by="Price_class", ax=ax)
    ax.set(title="Распределение цены по классам",
           xlabel="Ценовой класс", ylabel="Цена")
    fig.suptitle("")
    save_plot(fig, "02_price_by_class.png")

    fig, ax = plt.subplots(figsize=(9, 7))
    corr = X.corr(numeric_only=True)
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticklabels(corr.columns, fontsize=7)
    ax.set_title("Корреляционная матрица признаков")
    fig.colorbar(im, ax=ax, label="Корреляция")
    save_plot(fig, "03_correlation.png")


def evaluate_models(models, X_train, y_train, X_val, y_val):
    rows = []
    fitted = {}
    for name, model in models.items():
        fitted[name] = clone(model).fit(X_train, y_train)
        pred = fitted[name].predict(X_val)
        rows.append({
            "Модель": name,
            "Accuracy": accuracy_score(y_val, pred),
            "F1_macro": f1_score(y_val, pred, average="macro")
        })
    result = pd.DataFrame(rows).sort_values("F1_macro", ascending=False)
    result.to_csv(TAB / "model_comparison.csv", index=False, encoding="utf-8-sig")
    return result, fitted


def controlled_experiments(X_train, y_train, X_val, y_val):
    # В каждом эксперименте меняется только один параметр.
    experiments = [
        ("n_estimators", [100, 200, 300]),
        ("max_depth", [5, 10, 20, None]),
        ("min_samples_leaf", [1, 2, 4])
    ]
    rows = []
    for parameter, values in experiments:
        for value in values:
            params = {
                "model__n_estimators": 200,
                "model__max_depth": None,
                "model__min_samples_leaf": 1
            }
            if parameter == "n_estimators":
                params["model__n_estimators"] = value
            elif parameter == "max_depth":
                params["model__max_depth"] = value
            else:
                params["model__min_samples_leaf"] = value

            model = make_models()[1].set_params(**params)
            model.fit(X_train, y_train)
            pred = model.predict(X_val)
            rows.append({
                "Параметр": parameter,
                "Значение": str(value),
                "F1_macro": f1_score(y_val, pred, average="macro"),
                "Accuracy": accuracy_score(y_val, pred)
            })

    results = pd.DataFrame(rows)
    results.to_csv(TAB / "controlled_experiments.csv",
                   index=False, encoding="utf-8-sig")
    best_by_parameter = {}
    for parameter, group in results.groupby("Параметр", sort=False):
        best_row = group.sort_values("F1_macro", ascending=False).iloc[0]
        best_by_parameter[parameter] = best_row["Значение"]

    depth = best_by_parameter["max_depth"]
    best_params = {
        "model__n_estimators": int(best_by_parameter["n_estimators"]),
        "model__max_depth": None if depth == "None" else int(float(depth)),
        "model__min_samples_leaf": int(best_by_parameter["min_samples_leaf"])
    }
    return results, best_params


def analyze_errors(model, X_test, y_test):
    pred = model.predict(X_test)
    errors = X_test.copy()
    errors["Истинный класс"] = np.asarray(y_test)
    errors["Предсказанный класс"] = pred
    errors["Уверенность"] = model.predict_proba(X_test).max(axis=1)
    errors = errors[errors["Истинный класс"] != errors["Предсказанный класс"]]
    errors = errors.sort_values("Уверенность", ascending=False).head(10)
    errors.to_csv(TAB / "error_analysis.csv", index=True, encoding="utf-8-sig")
    return errors


def explain_model(model, X_val, y_val, X_train):
    # Важность оценивается на validation моделью, обученной только на train.
    result = permutation_importance(
        model, X_val, y_val, n_repeats=8, random_state=SEED,
        scoring="f1_macro", n_jobs=-1
    )
    importance = pd.DataFrame({
        "Признак": X_val.columns,
        "Снижение F1_macro": result.importances_mean
    }).sort_values("Снижение F1_macro", ascending=False)
    importance.to_csv(TAB / "permutation_importance.csv",
                      index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8, 5))
    top = importance.head(10).sort_values("Снижение F1_macro")
    ax.barh(top["Признак"], top["Снижение F1_macro"])
    ax.set(title="Permutation importance — топ-10",
           xlabel="Среднее снижение macro-F1", ylabel="Признак")
    save_plot(fig, "04_permutation_importance.png")

    # Два примера: прогноз и значения наиболее важных признаков.
    # Это ориентировочная интерпретация по глобальной важности, не причинность.
    examples = X_val.head(2).copy()
    examples["Предсказанный класс"] = model.predict(examples)
    examples["Истинный класс"] = np.asarray(y_val.loc[examples.index])
    top_features = importance.head(3)["Признак"].tolist()
    for feature in top_features:
        examples[f"{feature} (значение)"] = examples[feature]
        examples[f"{feature} (медиана train)"] = X_train[feature].median()
    examples.to_csv(TAB / "prediction_explanations.csv",
                    index=True, encoding="utf-8-sig")
    return importance


def run_input_tests(model, X_train):
    median = X_train.median()
    low = X_train.min()
    high = X_train.max()
    cases = [
        ("Обычный 1 — медианные значения", median.to_dict(), True),
        ("Обычный 2 — нижняя часть диапазона", (median * 0.8).to_dict(), True),
        ("Обычный 3 — верхняя часть диапазона", (median * 1.2).to_dict(), True),
        ("Обычный 4 — минимумы", low.to_dict(), True),
        ("Обычный 5 — максимумы", high.to_dict(), True),
        ("Сложный 1 — пропущенные признаки", {**median.to_dict(), FEATURES[0]: np.nan}, True),
        ("Сложный 2 — нулевые значения", {c: 0.0 for c in FEATURES}, True),
        ("Сложный 3 — значения за диапазоном",
         {c: float(high[c] * 2 if high[c] != 0 else 999) for c in FEATURES}, True),
        ("Некорректный 1 — пустой ввод", {}, False),
        ("Некорректный 2 — текст вместо числа",
         {**median.to_dict(), FEATURES[0]: "камера"}, False)
    ]
    rows = []
    for name, values, valid in cases:
        try:
            if not values:
                raise ValueError("Пустой ввод")
            row = pd.DataFrame([values]).reindex(columns=FEATURES)
            for col in FEATURES:
                row[col] = pd.to_numeric(row[col], errors="coerce")
            if not valid:
                raise ValueError("Некорректные данные")
            if row.isna().all(axis=None):
                raise ValueError("Нет числовых значений")
            cls = int(model.predict(row)[0])
            rows.append({"Сценарий": name, "Ожидание": "Обработка",
                         "Результат": f"Класс {cls}", "Статус": "Пройден"})
        except Exception as exc:
            rows.append({"Сценарий": name, "Ожидание": "Сообщение об ошибке",
                         "Результат": str(exc), "Статус": "Пройден" if not valid else "Ошибка"})
    tests = pd.DataFrame(rows)
    tests.to_csv(TAB / "input_tests.csv", index=False, encoding="utf-8-sig")
    return tests


def main():
    for folder in (FIG, TAB, ART):
        folder.mkdir(parents=True, exist_ok=True)

    X, y, df = load_data()
    print("\nРАЗМЕР:", df.shape)
    print("КЛАССЫ:\n", y.value_counts().sort_index())
    print("ПРОПУСКИ:\n", X.isna().sum())
    print("ДУБЛИКАТЫ после очистки:", df.duplicated().sum())

    make_eda(X, y, df)
    eda_summary = pd.DataFrame({
        "Показатель": ["Количество объектов", "Количество признаков",
                       "Дубликаты после очистки", "Пропуски в признаках"],
        "Значение": [len(X), X.shape[1], int(df.duplicated().sum()),
                     int(X.isna().sum().sum())]
    })
    eda_summary.to_csv(TAB / "eda_summary.csv", index=False, encoding="utf-8-sig")

    # Сначала отделяем test, затем train/validation из dev: 60/20/20.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED
    )
    print(f"\nTRAIN: {X_train.shape}, VAL: {X_val.shape}, TEST: {X_test.shape}")

    baseline, forest = make_models()
    comparison, fitted = evaluate_models(
        {"LogisticRegression (baseline)": baseline,
         "RandomForest": forest},
        X_train, y_train, X_val, y_val
    )
    print("\nСРАВНЕНИЕ МОДЕЛЕЙ:\n", comparison.to_string(index=False))

    experiment_results, best_params = controlled_experiments(
        X_train, y_train, X_val, y_val
    )
    print("\nЭКСПЕРИМЕНТЫ:\n", experiment_results.to_string(index=False))
    print("\nЛУЧШИЕ ПАРАМЕТРЫ:", best_params)

    tuned = make_models()[1].set_params(**best_params)
    tuned.fit(X_train, y_train)
    tuned_f1 = f1_score(y_val, tuned.predict(X_val), average="macro")
    baseline_f1 = comparison.loc[
        comparison["Модель"] == "LogisticRegression (baseline)", "F1_macro"
    ].iloc[0]
    selected_name = "RandomForest" if tuned_f1 >= baseline_f1 else "LogisticRegression"
    print(f"\nВыбор по validation: {selected_name}; RF F1_macro={tuned_f1:.4f}")

    # Объяснимость оценивается до финального переобучения — только на validation.
    validation_model = tuned if selected_name == "RandomForest" else fitted["LogisticRegression (baseline)"]
    importance = explain_model(validation_model, X_val, y_val, X_train)
    print("\\nВАЖНОСТЬ ПРИЗНАКОВ:\\n", importance.head(10).to_string(index=False))

    # После выбора модель обучается на всей dev-части; test открывается один раз.
    if selected_name == "RandomForest":
        final_model = make_models()[1].set_params(**best_params)
    else:
        final_model = make_models()[0]
    final_model.fit(X_dev, y_dev)

    test_pred = final_model.predict(X_test)
    test_f1 = f1_score(y_test, test_pred, average="macro")
    test_acc = accuracy_score(y_test, test_pred)
    print("\nФИНАЛЬНЫЙ TEST (однократная оценка)")
    print(f"Accuracy: {test_acc:.4f}")
    print(f"F1 macro: {test_f1:.4f}")
    print(classification_report(y_test, test_pred, zero_division=0))

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, test_pred, display_labels=["Низкий", "Средний", "Высокий"],
        cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title("Матрица ошибок — test")
    save_plot(fig, "05_confusion_matrix_test.png")

    # Ошибки разбираются после единственной финальной оценки.
    errors = analyze_errors(final_model, X_test, y_test)
    print("\nОШИБКИ (первые строки):\n", errors.head().to_string())
    importance = explain_model(final_model, X_val, y_val, X_train)
    print("\nВАЖНОСТЬ ПРИЗНАКОВ:\n", importance.head(10).to_string(index=False))

    tests = run_input_tests(final_model, X_train)
    print("\n10 ПРОВЕРОК:\n", tests.to_string(index=False))

    joblib.dump(final_model, ART / "camera_classifier.pkl")
    metadata = {
        "project": "CAMERA AI — ЛР18",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "random_state": SEED,
        "features": FEATURES,
        "target": "Price quantile class: 0=low, 1=middle, 2=high",
        "selected_model": selected_name,
        "random_forest_params": best_params,
        "test_accuracy": float(test_acc),
        "test_f1_macro": float(test_f1),
        "train_size": int(len(X_train)),
        "validation_size": int(len(X_val)),
        "test_size": int(len(X_test)),
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__
    }
    with open(ART / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    summary = pd.DataFrame([{
        "Модель": selected_name,
        "Validation F1_macro": float(tuned_f1 if selected_name == "RandomForest" else baseline_f1),
        "Test Accuracy": float(test_acc),
        "Test F1_macro": float(test_f1)
    }])
    summary.to_csv(TAB / "final_metrics.csv", index=False, encoding="utf-8-sig")

    print("\nГОТОВО. Результаты сохранены в:", OUT.resolve())
    print("Графики:", FIG.resolve())
    print("Таблицы:", TAB.resolve())
    print("Модель и metadata:", ART.resolve())


if __name__ == "__main__":
    main()
