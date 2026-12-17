
import pandas as pd
import numpy as np
import json
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Путь к исходному Excel-файлу
file_path = "Выборки_Ozon_две_категории.xlsx"

# Загрузка таблиц из Excel
clothes = pd.read_excel(file_path, sheet_name="Одежда_Женщинам_98")
books = pd.read_excel(file_path, sheet_name="Книги_117")


# Функция первичного анализа данных
def analyze_data(data, name):

    print("\n" + "=" * 60)
    print("ПЕРВИЧНЫЙ АНАЛИЗ:", name)
    print("=" * 60)

    # Размер таблицы
    print("\nРазмер таблицы:")
    print("Строк:", data.shape[0])
    print("Столбцов:", data.shape[1])

    # Типы данных
    print("\nТипы данных:")
    print(data.dtypes)

    # Количество пропусков
    print("\nКоличество пропусков:")
    print(data.isna().sum())

    # Общее количество пропущенных ячеек
    print("\nВсего пропусков:", data.isna().sum().sum())

    # Проверка полных дубликатов
    print("\nПолные дубликаты:", data.duplicated().sum())

    # Проверка повторяющихся SKU
    print("Повторяющиеся SKU:", data["sku"].duplicated().sum())

    # Описательная статистика числовых признаков
    print("\nОписательная статистика:")
    print(data.describe().round(2))


# Первичный анализ обеих таблиц
analyze_data(clothes, "Женская одежда")
analyze_data(books, "Книги")


# Функция подготовки структуры данных
def prepare_data(data, category):

    # Создание копии исходной таблицы
    data = data.copy()

    # Удаление неинформативных и дублирующих столбцов
    columns_to_drop = [
        "currency",
        "original_product",
        "additional_information",
        "delivery_options",
        "initial_price",
        "product_details"
    ]

    data = data.drop(columns=columns_to_drop)

    # Выбор характеристик для извлечения
    if category == "clothes":
        selected_features = ["Сезон", "Стиль"]

    elif category == "books":
        selected_features = ["Тип обложки", "Язык издания"]

    else:
        selected_features = []

    # Функция извлечения характеристик из JSON
    def extract_characteristic(value, feature):

        try:
            characteristics = json.loads(value)

            for item in characteristics:
                if item.get("type") == feature:
                    result = item.get("value")

                    if isinstance(result, str):
                        return result.strip()

                    return result

        except (TypeError, json.JSONDecodeError):
            pass

        return np.nan

    # Извлечение выбранных характеристик
    for feature in selected_features:
        data[feature] = data["characteristics"].apply(
            lambda value: extract_characteristic(value, feature)
        )

    # Удаление исходного JSON-поля после извлечения признаков
    data = data.drop(columns=["characteristics"])

    # Удаление лишних пробелов в текстовых столбцах
    for column in data.select_dtypes(include=["object", "str"]).columns:
        data[column] = data[column].apply(
            lambda value: value.strip() if isinstance(value, str) else value
        )

    return data


# Подготовка обеих таблиц
clothes_prepared = prepare_data(clothes, "clothes")
books_prepared = prepare_data(books, "books")


# Проверка результатов подготовки
print("\nПОДГОТОВКА СТРУКТУРЫ ДАННЫХ")

print("\nЖенская одежда:")
print("Размер таблицы:", clothes_prepared.shape)
print("Новые признаки:", ["Сезон", "Стиль"])
print(clothes_prepared[["Сезон", "Стиль"]].head())

print("\nКниги:")
print("Размер таблицы:", books_prepared.shape)
print("Новые признаки:", ["Тип обложки", "Язык издания"])
print(books_prepared[["Тип обложки", "Язык издания"]].head())


def create_duplicates(data):
    data = data.copy()

    # Добавляем два полных дубликата
    data = pd.concat([data, data.iloc[[0, 1]]], ignore_index=True)

    # Добавляем строку с повторяющимся SKU, но изменённым названием
    duplicate_sku = data.iloc[[2]].copy()
    duplicate_sku["name"] = duplicate_sku["name"].iloc[0] + " (копия)"

    data = pd.concat([data, duplicate_sku], ignore_index=True)

    return data

# Создаём тестовые таблицы с дубликатами
clothes_test = create_duplicates(clothes_prepared)
books_test = create_duplicates(books_prepared)

print("\nПРОВЕРКА ИСКУССТВЕННО ДОБАВЛЕННЫХ ДУБЛИКАТОВ")

for name, data in [
    ("Женская одежда", clothes_test),
    ("Книги", books_test)
]:
    print("\n", name)
    print("Количество строк:", len(data))
    print("Полные дубликаты:", data.duplicated().sum())
    print("Повторяющиеся SKU:", data["sku"].duplicated().sum())

def remove_duplicates(data):
    data = data.copy()

    # Удаляем полные дубликаты
    data = data.drop_duplicates()

    # Удаляем строки с повторяющимися SKU
    data = data.drop_duplicates(subset=["sku"], keep="first")

    return data

clothes_clean = remove_duplicates(clothes_test)
books_clean = remove_duplicates(books_test)

print("\nРЕЗУЛЬТАТ УДАЛЕНИЯ ДУБЛИКАТОВ")

for name, data in [
    ("Женская одежда", clothes_clean),
    ("Книги", books_clean)
]:
    print("\n", name)
    print("Количество строк после обработки:", len(data))
    print("Полные дубликаты:", data.duplicated().sum())
    print("Повторяющиеся SKU:", data["sku"].duplicated().sum())

# функция обработки пропущенных значений
def fill_missing_values(data):
    data = data.copy()

    # Числовые признаки, для которых используем медиану
    numeric_columns = [
        "final_price",
        "review_count",
        "count_videos",
        "count_questions"
    ]

    for column in numeric_columns:
        if column in data.columns:
            if data[column].isna().any():
                median_value = data[column].median()
                data[column] = data[column].fillna(median_value)

    # Категориальные признаки, для которых используем моду
    categorical_columns = [
        "Сезон",
        "Стиль",
        "Тип обложки",
        "Язык издания"
    ]

    for column in categorical_columns:
        if column in data.columns:
            if data[column].isna().any():
                mode_value = data[column].mode()

                if not mode_value.empty:
                    data[column] = data[column].fillna(mode_value[0])

    # Отсутствующий бренд обозначаем отдельно
    if "brand" in data.columns:
        data["brand"] = data["brand"].fillna("Не указан")

    return data

# Обрабатываем пропуски в обеих категориях
clothes_filled = fill_missing_values(clothes_prepared)
books_filled = fill_missing_values(books_prepared)

print("\nРЕЗУЛЬТАТ ОБРАБОТКИ ПРОПУСКОВ")

for name, data in [
    ("Женская одежда", clothes_filled),
    ("Книги", books_filled)
]:
    print("\n", name)
    print("Количество пропусков по столбцам:")
    print(data.isna().sum())

    print("Всего пропусков:", data.isna().sum().sum())

# обработка выбросов
def detect_outliers(data, name):
    numeric_columns = [
        "final_price",
        "review_count",
        "count_questions"
    ]

    print("\nВЫЯВЛЕНИЕ ВЫБРОСОВ:", name)

    for column in numeric_columns:
        values = data[column]

        # Расчет границ методом IQR
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        iqr_outliers = values[
            (values < lower_bound) | (values > upper_bound)
        ]

        # Расчет Z-оценки
        mean_value = values.mean()
        std_value = values.std(ddof=0)

        if std_value != 0:
            z_scores = (values - mean_value) / std_value
            z_outliers = values[abs(z_scores) > 3]
        else:
            z_outliers = values.iloc[0:0]

        print("\nПризнак:", column)
        print("Выбросы по IQR:", len(iqr_outliers))
        print("Границы IQR:", round(lower_bound, 2), "-", round(upper_bound, 2))
        print("Выбросы по Z-score:", len(z_outliers))
        
detect_outliers(clothes_filled, "Женская одежда")
detect_outliers(books_filled, "Книги")

# винзоризация

def winsorize_data(data):
    data = data.copy()

    numeric_columns = [
        "final_price",
        "review_count",
        "count_questions"
    ]

    for column in numeric_columns:
        q1 = data[column].quantile(0.25)
        q3 = data[column].quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        # Если верхняя граница IQR равна нулю,
        # используем границу по Z-score
        if upper_bound == 0:
            mean_value = data[column].mean()
            std_value = data[column].std(ddof=0)

            if std_value > 0:
                z_bound = mean_value + 3 * std_value
                upper_bound = z_bound

        # Ограничиваем значения установленными границами
        data[column] = data[column].clip(
            lower=max(0, lower_bound),
            upper=upper_bound
        )
        if column in ["review_count", "count_questions"]:
            data[column] = data[column].round().astype(int)
    return data

clothes_winsorized = winsorize_data(clothes_filled)
books_winsorized = winsorize_data(books_filled)

print("\nРЕЗУЛЬТАТ ВИНЗОРИЗАЦИИ")

for name, data in [
    ("Женская одежда", clothes_winsorized),
    ("Книги", books_winsorized)
]:
    print("\n", name)

    print("Количество строк:", len(data))

    print("Минимальные значения:")
    print(data[["final_price", "review_count", "count_questions"]].min())

    print("Максимальные значения:")
    print(data[["final_price", "review_count", "count_questions"]].max())

# Функция кодирования и нормализации Min-Max   
def encode_minmax(data):
    data = data.copy()

    # Категориальные признаки
    categorical_columns = [
        "Сезон",
        "Стиль",
        "Тип обложки",
        "Язык издания"
    ]

    categorical_columns = [
        column for column in categorical_columns
        if column in data.columns
    ]

    # One-Hot Encoding
    data = pd.get_dummies(
        data,
        columns=categorical_columns,
        dtype=int
    )

    # Числовые признаки для нормализации
    numeric_columns = [
        "final_price",
        "review_count",
        "count_questions"
    ]

    scaler = MinMaxScaler()

    data[numeric_columns] = scaler.fit_transform(
        data[numeric_columns]
    )

    return data
# Функция кодирования и стандартизации

def encode_standard(data):
    data = data.copy()

    # Категориальные признаки
    categorical_columns = [
        "Сезон",
        "Стиль",
        "Тип обложки",
        "Язык издания"
    ]

    categorical_columns = [
        column for column in categorical_columns
        if column in data.columns
    ]

    # One-Hot Encoding
    data = pd.get_dummies(
        data,
        columns=categorical_columns,
        dtype=int
    )

    # Числовые признаки для стандартизации
    numeric_columns = [
        "final_price",
        "review_count",
        "count_questions"
    ]

    scaler = StandardScaler()

    data[numeric_columns] = scaler.fit_transform(
        data[numeric_columns]
    )

    return data

# Вариант 1: One-Hot Encoding + Min-Max
clothes_minmax = encode_minmax(clothes_winsorized)
books_minmax = encode_minmax(books_winsorized)

# Вариант 2: One-Hot Encoding + Standard Scaling
clothes_standard = encode_standard(clothes_winsorized)
books_standard = encode_standard(books_winsorized)
print("\nРЕЗУЛЬТАТ КОДИРОВАНИЯ И МАСШТАБИРОВАНИЯ")

for name, data_minmax, data_standard in [
    ("Женская одежда", clothes_minmax, clothes_standard),
    ("Книги", books_minmax, books_standard)
]:
    print("\n", name)

    print("\nMin-Max Scaling:")
    print(data_minmax[
        ["final_price", "review_count", "count_questions"]
    ].describe().round(3))

    print("\nStandard Scaling:")
    print(data_standard[
        ["final_price", "review_count", "count_questions"]
    ].describe().round(3))

    print("\nРазмер таблиц:")
    print("Min-Max:", data_minmax.shape)
    print("Standard:", data_standard.shape)
    

# функция вывода итоговой таблицы
def final_comparison(original, filled, winsorized, minmax, standard, name):
    print("\nИТОГОВОЕ СРАВНЕНИЕ:", name)

    datasets = [
        ("Исходные данные", original),
        ("После обработки пропусков", filled),
        ("После винзоризации", winsorized),
        ("Min-Max", minmax),
        ("Standard Scaling", standard)
    ]

    print("\nОБЩИЕ ПОКАЗАТЕЛИ")

    for label, data in datasets:
        print("\n", label)
        print("Количество строк:", data.shape[0])
        print("Количество столбцов:", data.shape[1])
        print("Количество пропусков:", data.isna().sum().sum())
        print("Полные дубликаты:", data.duplicated().sum())
        print("Повторяющиеся SKU:", data["sku"].duplicated().sum())

    numeric_columns = [
        "final_price", "review_count", "count_questions"
    ]

    print("\nСТАТИСТИКА ЧИСЛОВЫХ ПРИЗНАКОВ")

    for label, data in datasets:
        print("\n", label)
        print(data[numeric_columns].describe().round(2))
        
final_comparison(
    clothes, clothes_filled, clothes_winsorized,
    clothes_minmax, clothes_standard, "Женская одежда"
)

final_comparison(
    books, books_filled, books_winsorized,
    books_minmax, books_standard, "Книги"
)
