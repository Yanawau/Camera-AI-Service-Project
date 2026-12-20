
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DOCUMENTS = [
    "Разрешение камеры определяет количество пикселей изображения.",
    "Максимальное разрешение показывает наибольший размер фотографии.",
    "Минимальное разрешение определяет наименьший размер изображения.",
    "Эффективные пиксели используются для формирования изображения.",
    "Широкоугольный зум позволяет снимать с широким углом обзора.",
    "Телефото зум приближает удалённые объекты.",
    "Оптический зум изменяет фокусное расстояние объектива.",
    "Цифровой зум увеличивает изображение программно.",
    "Нормальный диапазон фокусировки показывает расстояния для фокусировки.",
    "Макродиапазон позволяет фотографировать объекты с близкого расстояния.",
    "Встроенная память показывает объём внутреннего хранилища.",
    "Вес камеры с батареями влияет на удобство переноски.",
    "Размеры камеры определяют её физические габариты.",
    "Цена фотоаппарата зависит от его характеристик.",
    "Дата выпуска показывает период появления модели.",
    "Модель камеры используется для её идентификации.",
    "Для выбора камеры важны разрешение, зум, вес и размеры.",
    "Для съёмки удалённых объектов важен телефото зум.",
    "Для макросъёмки важно минимальное расстояние фокусировки.",
    "Для путешествий подходят камеры с небольшим весом.",
    "Высокое разрешение позволяет получать детализированные фотографии.",
    "Сравнение камер помогает определить различия в характеристиках.",
    "Выбор фотоаппарата зависит от задач и бюджета."
]

SYNONYMS = {
    "приближение": "зум увеличение",
    "удалённых": "телефото дальних",
    "стоимость": "цена",
    "детализация": "разрешение пиксели"
}

THRESHOLD = 0.05

vectorizer = TfidfVectorizer(ngram_range=(1, 2))
document_vectors = vectorizer.fit_transform(DOCUMENTS)


def expand_query(query):
    expanded = query.lower()

    for word, synonym in SYNONYMS.items():
        if word in expanded:
            expanded += " " + synonym

    return expanded


def search_documents(query, limit=3):
    query = expand_query(query)

    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(
        query_vector,
        document_vectors
    )[0]

    indices = np.argsort(scores)[::-1][:limit]

    results = []

    for index in indices:
        results.append({
            "document_id": int(index),
            "text": DOCUMENTS[index],
            "similarity": round(float(scores[index]), 3)
        })

    return results


def answer_question(query):
    query = str(query).strip()

    if not query:
        return {
            "accepted": False,
            "error": "Введите вопрос."
        }

    results = search_documents(query)
    best = results[0]

    accepted = best["similarity"] >= THRESHOLD

    if accepted:
        answer = best["text"]
        source = f"Документ {best['document_id']}"
    else:
        answer = "Не найдено подтверждённого ответа."
        source = None

    return {
        "accepted": accepted,
        "answer": answer,
        "source": source,
        "similarity": best["similarity"],
        "threshold": THRESHOLD,
        "results": results
    }


def get_rag_info():
    return {
        "documents": len(DOCUMENTS),
        "method": "TF-IDF",
        "ngram_range": "Unigram + Bigram",
        "threshold": THRESHOLD
    }
