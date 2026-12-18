
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Названия числовых признаков с единицами измерения
axis_labels = {
    "final_price": "Цена товара, руб.",
    "review_count": "Количество отзывов, шт.",
    "count_questions": "Количество вопросов, шт."
}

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

# Функция визуализации удаления дубликатов
def visualize_duplicates(before, after, name):

    labels = ["До удаления", "После удаления"]

    # Количество строк и дубликатов
    metrics = [("Количество строк", [len(before), len(after)]),
        ("Полные дубликаты", [before.duplicated().sum(),
            after.duplicated().sum()]),
        ("Повторяющиеся SKU", [ before["sku"].duplicated().sum(),
            after["sku"].duplicated().sum()])]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    fig.suptitle("Результаты удаления дубликатов: " + name,
        fontsize=14)

    for ax, (title, values) in zip(axes, metrics):
        # Построение столбцов
        bars = ax.bar(labels, values)
        ax.bar_label(bars,padding=4,fmt="%.0f")
        ax.margins(y=0.15)
        ax.set_title(title)
        ax.set_ylabel("Количество, шт.")
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=6))
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=[0, 0, 1, 0.92])

# Визуализация удаления дубликатов
visualize_duplicates(clothes_test,clothes_clean,"Женская одежда")
visualize_duplicates(books_test,books_clean,"Книги")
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
    categorical_columns = ["Сезон","Стиль","Тип обложки","Язык издания"]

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
clothes_filled = fill_missing_values(clothes_clean)
books_filled = fill_missing_values(books_clean)

# Функция визуализации обработки пропусков
def visualize_missing_values(before, after, name):

    # Подсчёт пропусков по столбцам
    missing_before = before.isna().sum()
    missing_after = after.isna().sum()

    # Выбираем столбцы, в которых есть пропуски
    columns = [
        column for column in before.columns
        if missing_before[column] > 0 or missing_after[column] > 0
    ]

    if not columns:
        print("Пропущенные значения отсутствуют:", name)
        return

    # Перевод названий столбцов
    translations = {
        "description": "Описание",
        "discription": "Описание",
        "url_video": "Ссылка на видео",
        "final_price": "Цена товара",
        "review_count": "Количество отзывов",
        "count_questions": "Количество вопросов",
        "count_videos": "Количество видео",
        "brand": "Бренд",
        "name": "Название товара",
        "sku": "Артикул"
    }

    # Подготовка подписей на русском и английском
    display_labels = [
        translations.get(column, column.replace("_", " ").capitalize())
        + "\n(" + column + ")"
        for column in columns
    ]

    positions = np.arange(len(columns))

    fig, ax = plt.subplots(
        figsize=(12, max(5, len(columns) * 0.65))
    )

    before_counts = [
        missing_before[column] for column in columns
    ]

    after_counts = [
        missing_after[column] for column in columns
    ]

    # Построение столбцов до и после обработки
    bars_before = ax.barh(
        positions - 0.18,
        before_counts,
        height=0.35,
        label="До обработки"
    )

    bars_after = ax.barh(
        positions + 0.18,
        after_counts,
        height=0.35,
        label="После обработки"
    )

    # Подписи столбцов
    ax.set_yticks(positions)

    ax.set_yticklabels(
        display_labels,
        ha="right",
        multialignment="center"
    )

    # Вывод количества пропусков на каждом столбце
    for bars in [bars_before, bars_after]:
        for bar in bars:

            value = int(bar.get_width())

            ax.annotate(
                str(value),
                (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=9
            )

    ax.set_xlabel("Количество пропусков, шт.")
    ax.set_title("Обработка пропущенных значений: " + name)
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()
    fig.subplots_adjust(left=0.35,right=0.97,top=0.90,bottom=0.12)

# Визуализация обработки пропусков
visualize_missing_values(clothes_clean,clothes_filled,"Женская одежда")
visualize_missing_values(books_clean,books_filled,"Книги")

# обработка выбросов
def detect_outliers(data, name):
    numeric_columns = ["final_price","review_count","count_questions"]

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

    numeric_columns = ["final_price","review_count","count_questions"]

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

# Функция визуализации результатов винзоризации
def visualize_winsorization(before, after, name):

    numeric_columns = [
        "final_price",
        "review_count",
        "count_questions"
    ]

    column_names = {
        "final_price": "Цена товара",
        "review_count": "Количество отзывов",
        "count_questions": "Количество вопросов"
    }

    # Цвета линий
    colors = ["darkorange", "blue"]

    # Построение графиков для каждого признака
    for column in numeric_columns:

        # Получение отсортированных значений
        before_values = (
            before[column].dropna().sort_values().to_numpy()
        )

        after_values = (
            after[column].dropna().sort_values().to_numpy()
        )

        # Проверка количества наблюдений
        if len(before_values) != len(after_values):
            raise ValueError("Количество значений не совпадает")

        # Номера наблюдений
        x = np.arange(1, len(before_values) + 1)

        # Выбор девяти равномерно распределённых позиций
        indexes = np.linspace(
            0,
            len(x) - 1,
            9,
            dtype=int
        )

        fig, ax = plt.subplots(figsize=(12, 7))

        # Два набора значений
        values_list = [before_values, after_values]

        labels = [
            "До винзоризации",
            "После винзоризации"
        ]

        # Построение обеих линий
        for i, values in enumerate(values_list):

            ax.plot(
                x,
                values,
                color=colors[i],
                linewidth=1.8,
                label=labels[i]
            )

            # Выделение девяти точек
            ax.scatter(
                x[indexes],
                values[indexes],
                color=colors[i],
                marker="o" if i == 0 else "s",
                s=55,
                zorder=3
            )

            # Числовые значения над точками
            for index in indexes:

                point_value = values[index]

                if column == "final_price":
                    label = f"{point_value:.2f}"
                else:
                    label = f"{point_value:.0f}"

                ax.annotate(
                    label,
                    xy=(x[index], point_value),
                    xytext=(0, 9 if i == 0 else 19),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=colors[i]
                )

        # Заголовок графика
        ax.set_title(
            column_names[column] + " — " + name,
            fontsize=14
        )

        # Подписи осей
        ax.set_xlabel(
            "Номер наблюдения (значения отсортированы)"
        )

        ax.set_ylabel(axis_labels[column])

        # Настройка делений
        ax.xaxis.set_major_locator(
            plt.MaxNLocator(integer=True, nbins=8)
        )

        if column in ["review_count", "count_questions"]:
            ax.yaxis.set_major_locator(
                plt.MaxNLocator(integer=True, nbins=8)
            )
        else:
            ax.yaxis.set_major_locator(
                plt.MaxNLocator(nbins=8)
            )

        # Сетка и легенда
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Подсчёт изменённых значений
        changed_count = before[column].ne(after[column]).sum()

        print("\nПризнак:", column)
        print("Изменено значений:", changed_count)
        print("Всего значений:", len(before_values))

        plt.tight_layout()

visualize_winsorization(clothes_filled, clothes_winsorized,"Женская одежда")
visualize_winsorization(books_filled,books_winsorized,"Книги")
       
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
    categorical_columns = ["Сезон","Стиль",
        "Тип обложки",
        "Язык издания"]
    categorical_columns = [
        column for column in categorical_columns
        if column in data.columns]
    # One-Hot Encoding
    data = pd.get_dummies(
        data, columns=categorical_columns,
        dtype=int)

    # Числовые признаки для нормализации
    numeric_columns = ["final_price","review_count",
        "count_questions"]
    scaler = MinMaxScaler()
    data[numeric_columns] = scaler.fit_transform(
        data[numeric_columns])

    return data
# Функция кодирования и стандартизации

def encode_standard(data):
    data = data.copy()

    # Категориальные признаки
    categorical_columns = [
        "Сезон","Стиль",
        "Тип обложки",
        "Язык издания"]
    categorical_columns = [column for column in categorical_columns
        if column in data.columns]

    # One-Hot Encoding
    data = pd.get_dummies(data,columns=categorical_columns,
        dtype=int)

    # Числовые признаки для стандартизации
    numeric_columns = ["final_price","review_count",
        "count_questions"]
    scaler = StandardScaler()
    data[numeric_columns] = scaler.fit_transform(
        data[numeric_columns])

    return data

# Вариант 1: One-Hot Encoding + Min-Max
clothes_minmax = encode_minmax(clothes_winsorized)
books_minmax = encode_minmax(books_winsorized)

# Функция визуализации One-Hot Encoding
def visualize_onehot_encoding(data, name):
    categorical_columns = [
        "Сезон",
        "Стиль",
        "Тип обложки",
        "Язык издания"]

    # Находим созданные бинарные столбцы
    categorical_columns = [
        column for column in categorical_columns
        if any(item.startswith(column + "_")
            for item in data.columns
        )
    ]

    if not categorical_columns:
        print("Категориальные признаки отсутствуют:", name)
        return

    fig, axes = plt.subplots(
        nrows=len(categorical_columns),
        ncols=1,
        figsize=(12, 4 * len(categorical_columns))
    )

    # Подготовка осей для обработки
    if len(categorical_columns) == 1:
        axes = [axes]

    fig.suptitle(
        "Распределение категориальных признаков: " + name,
        fontsize=14
    )

    for ax, column in zip(axes, categorical_columns):

        # Находим бинарные столбцы одного признака
        dummy_columns = [
            item for item in data.columns
            if item.startswith(column + "_")
        ]

        # Подсчитываем количество единиц
        counts = data[dummy_columns].sum().sort_values()

        # Получаем названия категорий
        labels = [item[len(column) + 1:]
            for item in counts.index
        ]

        # Построение диаграммы
        bars = ax.barh(labels, counts.values)

        # Вывод количества товаров справа от каждого столбца
        ax.bar_label(bars,
            labels=[str(int(value)) for value in counts.values],
            padding=4)

        ax.margins(x=0.15)
        ax.set_title(column)
        ax.set_xlabel("Количество товаров, шт.")
        ax.xaxis.set_major_locator(
            plt.MaxNLocator(integer=True, nbins=8))
        ax.grid(axis="x", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.93])

# Визуализация One-Hot Encoding
visualize_onehot_encoding(clothes_minmax, "Женская одежда")
visualize_onehot_encoding(books_minmax,"Книги")

# Вариант 2: One-Hot Encoding + Standard Scaling
clothes_standard = encode_standard(clothes_winsorized)
books_standard = encode_standard(books_winsorized)

# Функция визуализации масштабирования
def visualize_scaling(before, minmax, standard, name):

    numeric_columns = [
        "final_price",
        "review_count",
        "count_questions"
    ]

    scale_labels = {
        "final_price": [
            "Цена товара, руб.",
            "Цена товара, норм. ед. (0–1)",
            "Цена товара, z-оценка (безразм.)"
        ],
        "review_count": [
            "Количество отзывов, шт.",
            "Количество отзывов, норм. ед. (0–1)",
            "Количество отзывов, z-оценка (безразм.)"
        ],
        "count_questions": [
            "Количество вопросов, шт.",
            "Количество вопросов, норм. ед. (0–1)",
            "Количество вопросов, z-оценка (безразм.)"
        ]
    }

    colors = ["darkorange", "blue", "deeppink"]
    line_styles = ["-", "--", "-."]
    markers = ["o", "s", "^"]

    titles = [
        "До масштабирования",
        "Min-Max Scaling",
        "Standard Scaling"
    ]

    fig, axes = plt.subplots(nrows=3,ncols=3,figsize=(19, 13))
    fig.suptitle("Сравнение методов масштабирования: " + name,
        fontsize=15)

    for i, column in enumerate(numeric_columns):
        # Получение отсортированных значений
        values_list = [
            before[column].dropna().sort_values().to_numpy(),
            minmax[column].dropna().sort_values().to_numpy(),
            standard[column].dropna().sort_values().to_numpy()
        ]

        # Проверка количества наблюдений
        if len(set(map(len, values_list))) != 1:
            raise ValueError(
                "Количество наблюдений не совпадает: " + column
            )

        if len(values_list[0]) < 9:
            raise ValueError(
                "Недостаточно наблюдений: " + column
            )

        # Номера наблюдений
        x = np.arange(1, len(values_list[0]) + 1)

        # Выбор девяти равномерно распределённых точек
        indexes = np.linspace(0,len(x) - 1,9,dtype=int)

        # Построение трех графиков
        for j, values in enumerate(values_list):

            ax = axes[i, j]

            # Линия по всем наблюдениям
            ax.plot(x,values, color=colors[j],linestyle=line_styles[j],
                linewidth=1.6)

            # Выделение девяти точек
            ax.scatter(x[indexes],values[indexes],color=colors[j],
                marker=markers[j],s=65,zorder=3)

            # Числовые значения над точками
            for index in indexes:

                point_value = values[index]

                # Форматирование подписей
                if j == 0 and column != "final_price":
                    label = f"{point_value:.0f}"
                elif j == 0:
                    label = f"{point_value:.2f}"
                else:
                    label = f"{point_value:.3f}"

                ax.annotate(
                    label,
                    xy=(x[index], point_value),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color=colors[j]
                )

            ax.set_xlabel("Номер наблюдения")
            ax.set_ylabel(scale_labels[column][j],
                fontsize=9,labelpad=7)

            # Настройка горизонтальной шкалы
            ax.xaxis.set_major_locator(
                plt.MaxNLocator(integer=True, nbins=8)
            )

            # Настройка вертикальной шкалы
            if j == 1:
                ax.set_ylim(-0.05, 1.05)
                ax.set_yticks(np.arange(0, 1.01, 0.1))
            else:
                minimum = values.min()
                maximum = values.max()
                value_range = maximum - minimum

                if value_range > 0:
                    padding = value_range * 0.08
                else:
                    padding = max(abs(minimum) * 0.08, 0.1)
                ax.set_ylim(minimum - padding,maximum + padding)
                ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=10))
            ax.tick_params(axis="both",labelsize=8)
            ax.grid(True,alpha=0.3)
            if i == 0:
                ax.set_title(titles[j],fontsize=11)
    fig.tight_layout(rect=[0.03, 0, 1, 0.94] )

visualize_scaling(clothes_winsorized,clothes_minmax,
    clothes_standard,"Женская одежда")
visualize_scaling(books_winsorized,books_minmax,
    books_standard,"Книги")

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
plt.show()
