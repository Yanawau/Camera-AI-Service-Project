const FEATURES = [
    ["Release date", "Год выпуска"],
    ["Max resolution", "Максимальное разрешение"],
    ["Low resolution", "Низкое разрешение"],
    ["Effective pixels", "Эффективные пиксели"],
    ["Zoom wide (W)", "Широкоугольное фокусное расстояние"],
    ["Zoom tele (T)", "Телефото фокусное расстояние"],
    ["Normal focus range", "Обычная дистанция фокусировки"],
    ["Macro focus range", "Макродистанция фокусировки"],
    ["Storage included", "Встроенная память"],
    ["Weight (inc. batteries)", "Вес с батареями"],
    ["Dimensions", "Размеры камеры"]
];

const FEATURE_META = {
    "Model": {
        label: "Модель",
        unit: ""
    },
    "Release date": {
        label: "Год выпуска",
        unit: "г."
    },
    "Max resolution": {
        label: "Максимальное разрешение",
        unit: "px"
    },
    "Low resolution": {
        label: "Низкое разрешение",
        unit: "px"
    },
    "Effective pixels": {
        label: "Эффективные пиксели",
        unit: "px"
    },
    "Zoom wide (W)": {
        label: "Широкоугольное фокусное расстояние",
        unit: "мм"
    },
    "Zoom tele (T)": {
        label: "Телефото фокусное расстояние",
        unit: "мм"
    },
    "Normal focus range": {
        label: "Обычная дистанция фокусировки",
        unit: "мм"
    },
    "Macro focus range": {
        label: "Макродистанция фокусировки",
        unit: "мм"
    },
    "Storage included": {
        label: "Встроенная память",
        unit: "ГБ"
    },
    "Weight (inc. batteries)": {
        label: "Вес с батареями",
        unit: "г"
    },
    "Dimensions": {
        label: "Размеры камеры",
        unit: "мм"
    },
    "Price": {
        label: "Цена",
        unit: "$"
    }
};

function escapeHTML(value) {
    return String(value ?? "—").replace(/[&<>"']/g, char => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
    })[char]);
}

function formatValue(key, value) {
    if (value === null || value === undefined || value === "") {
        return "—";
    }

    const meta = FEATURE_META[key];

    if (!meta || !meta.unit) {
        return String(value);
    }

    if (key === "Price") {
        return "$" + value;
    }

    return `${value} ${meta.unit}`;
}

function showPage(page) {
    document.querySelectorAll(".page").forEach(element => {
        element.classList.toggle("active", element.id === page);
    });

    document.querySelectorAll(".nav-item").forEach(element => {
        element.classList.toggle(
            "active",
            element.dataset.page === page
        );
    });

    const names = {
        overview: "Обзор",
        catalog: "Каталог камер",
        prediction: "Прогнозирование",
        assistant: "ИИ-помощник",
        about: "О системе"
    };

    document.getElementById("current-section").textContent =
        names[page] || "Camera AI";
}

document.querySelectorAll(".nav-item").forEach(button => {
    button.addEventListener("click", () => {
        showPage(button.dataset.page);
    });
});

async function loadStats() {
    try {
        const response = await fetch("/api/stats");
        const data = await response.json();

        document.getElementById("total-cameras").textContent =
            data.total_cameras.toLocaleString("ru-RU");

        document.getElementById("total-features").textContent =
            data.features;

        document.getElementById("total-classes").textContent =
            data.classes;

        document.getElementById("average-price").textContent =
            "$" + Math.round(data.average_price).toLocaleString("ru-RU");

    } catch (error) {
        console.error("Ошибка загрузки статистики:", error);
    }
}

function cameraItem(camera) {
    return `
        <div class="camera-item">
            <div>
                <strong>${escapeHTML(camera.model)}</strong>
                <small>
                    Цена в датасете:
                    ${camera.price == null ? "—" : "$" + camera.price}
                </small>
            </div>

            <button onclick="openCamera(${camera.id})">
                Характеристики →
            </button>
        </div>
    `;
}

async function loadCameras(query = "") {
    const container = document.getElementById("catalog-results");

    try {
        const response = await fetch(
            "/api/cameras?q=" + encodeURIComponent(query)
        );

        const cameras = await response.json();

        container.innerHTML = cameras.length
            ? cameras.map(cameraItem).join("")
            : '<p class="empty-message">Камеры не найдены.</p>';

        return cameras;

    } catch (error) {
        container.innerHTML =
            '<p class="empty-message">Не удалось загрузить каталог.</p>';

        console.error(error);
        return [];
    }
}

async function loadRecent() {
    try {
        const response = await fetch("/api/cameras");
        const cameras = await response.json();

        document.getElementById("recent-cameras").innerHTML =
            cameras.slice(0, 5).map(cameraItem).join("");

    } catch (error) {
        console.error("Ошибка загрузки камер:", error);
    }
}

async function openCamera(id) {
    try {
        const response = await fetch(`/api/cameras/${id}`);
        const camera = await response.json();

        if (!response.ok) {
            throw new Error(camera.error || "Камера не найдена");
        }

        const details = document.getElementById("camera-details");

        const cells = Object.entries(camera).map(([key, value]) => {
            const meta = FEATURE_META[key] || {
                label: key,
                unit: ""
            };

            return `
                <div class="detail-cell">
                    <span>${escapeHTML(meta.label)}</span>
                    <strong>${escapeHTML(formatValue(key, value))}</strong>
                </div>
            `;
        }).join("");

        details.innerHTML = `
            <div class="details-heading">
                <div>
                    <span class="eyebrow">CAMERA SPECIFICATIONS</span>
                    <h3>${escapeHTML(camera.Model)}</h3>
                </div>
                <span class="model-badge">DATABASE</span>
            </div>

            <div class="details-grid">
                ${cells}
            </div>

            <button
                class="primary-button details-predict"
                onclick="fillPrediction(${id})">
                Использовать для прогноза →
            </button>
        `;

        details.classList.remove("hidden");

        details.scrollIntoView({
            behavior: "smooth",
            block: "nearest"
        });

    } catch (error) {
        alert(error.message);
    }
}

function createPredictionForm() {
    const form = document.getElementById("prediction-form");

    form.innerHTML = FEATURES.map(([key], index) => {
        const meta = FEATURE_META[key];

        return `
            <div class="form-field">
                <label for="field-${index}">
                    ${escapeHTML(meta.label)}
                    ${meta.unit
                        ? `<span class="field-unit">${escapeHTML(meta.unit)}</span>`
                        : ""}
                </label>

                <input
                    type="number"
                    step="any"
                    id="field-${index}"
                    data-feature="${escapeHTML(key)}"
                    placeholder="Введите значение"
                >
            </div>
        `;
    }).join("");
}

async function fillPrediction(id) {
    try {
        const response = await fetch(`/api/cameras/${id}`);
        const camera = await response.json();

        if (!response.ok) {
            throw new Error(camera.error || "Камера не найдена");
        }

        FEATURES.forEach(([key], index) => {
            const input = document.getElementById(`field-${index}`);
            input.value = camera[key] ?? "";
        });

        showPage("prediction");

        document.getElementById("prediction-result")
            .classList.add("hidden");

    } catch (error) {
        alert(error.message);
    }
}

async function makePrediction() {
    const data = {};

    FEATURES.forEach(([key], index) => {
        data[key] = document.getElementById(`field-${index}`).value;
    });

    const button = document.getElementById("predict-button");
    const result = document.getElementById("prediction-result");

    if (FEATURES.some(([key], index) => {
        return data[key] === "";
    })) {
        result.innerHTML = `
            <h3>Заполните все характеристики</h3>
            <p>Для выполнения прогноза необходимы все 11 признаков.</p>
        `;

        result.classList.remove("hidden");
        return;
    }

    button.disabled = true;
    button.textContent = "Выполняется прогноз...";

    try {
        const response = await fetch("/api/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(data)
        });

        const answer = await response.json();

        if (!response.ok) {
            throw new Error(
                answer.error || "Ошибка прогнозирования"
            );
        }

        const probabilities = answer.probabilities.map(item => `
            <div class="probability">
                <div class="probability-top">
                    <span>${escapeHTML(item.name)}</span>
                    <strong>${item.probability}%</strong>
                </div>

                <div class="progress">
                    <div style="width: ${item.probability}%"></div>
                </div>
            </div>
        `).join("");

        result.innerHTML = `
            <span class="eyebrow">РЕЗУЛЬТАТ МОДЕЛИ</span>

            <h3>
                ${escapeHTML(
                    answer.accepted
                        ? answer.prediction
                        : "Недостаточная уверенность"
                )}
            </h3>

            <div class="prediction-confidence">
                Уверенность модели:
                <strong>${answer.confidence}%</strong>
            </div>

            <p class="result-description">
                ${answer.accepted
                    ? "Уверенность достигла установленного порога. Прогноз принят."
                    : "Уверенность ниже установленного порога. Система не принимает прогноз как достаточно надёжный."}
            </p>

            <p class="threshold-note">
                Порог принятия: ${answer.threshold}%
            </p>

            <div class="probability-list">
                ${probabilities}
            </div>

            <p class="result-disclaimer">
                Это прогноз ценовой категории, а не точная стоимость камеры.
            </p>
        `;

        result.classList.remove("hidden");

    } catch (error) {
        result.innerHTML = `
            <h3>Не удалось выполнить прогноз</h3>
            <p>${escapeHTML(error.message)}</p>
        `;

        result.classList.remove("hidden");

    } finally {
        button.disabled = false;
        button.textContent = "Рассчитать прогноз →";
    }
}

document.getElementById("predict-button")
    .addEventListener("click", makePrediction);

let searchTimeout;

document.getElementById("camera-search")
    .addEventListener("input", event => {
        clearTimeout(searchTimeout);

        searchTimeout = setTimeout(() => {
            loadCameras(event.target.value);
            document.getElementById("camera-details")
                .classList.add("hidden");
        }, 250);
    });

createPredictionForm();
loadStats();
loadRecent();
loadCameras();


// AI ASSISTANT

const assistantForm = document.getElementById("assistant-form");
const assistantInput = document.getElementById("assistant-input");
const assistantMessages = document.getElementById("assistant-messages");
const assistantSend = document.getElementById("assistant-send");

function addAssistantMessage(role, content, details = null) {
    const message = document.createElement("div");
    message.className = `chat-message ${role === "user" ? "chat-user" : "chat-bot"}`;

    const label = role === "user" ? "Вы" : "CAMERA AI";
    let detailsHTML = "";

    if (details) {
        const similarity = Number(details.similarity || 0);
        const threshold = Number(details.threshold || 0);
        const source = details.source
            ? `<span><b>Источник:</b> ${escapeHTML(details.source)}</span>`
            : `<span><b>Источник:</b> не найден</span>`;

        const matches = Array.isArray(details.results) && details.results.length
            ? `<div class="assistant-matches">
                    <strong>Найденные документы</strong>
                    ${details.results.map(item => `
                        <div class="assistant-match">
                            <span>${escapeHTML(item.text)}</span>
                            <small>Документ ${Number(item.document_id)} · сходство ${(Number(item.similarity || 0) * 100).toFixed(1)}%</small>
                        </div>
                    `).join("")}
               </div>`
            : "";

        detailsHTML = `
            <div class="assistant-answer-meta">
                ${source}
                <span><b>Сходство:</b> ${(similarity * 100).toFixed(1)}%</span>
                <span><b>Порог:</b> ${(threshold * 100).toFixed(1)}%</span>
            </div>
            ${matches}
        `;
    }

    message.innerHTML = `
        <div class="chat-message-label">${label}</div>
        <div class="chat-message-content">${escapeHTML(content).replace(/\n/g, "<br>")}</div>
        ${detailsHTML}
    `;

    assistantMessages.appendChild(message);
    assistantMessages.scrollTop = assistantMessages.scrollHeight;
}

function removeAssistantWelcome() {
    const welcome = assistantMessages.querySelector(".assistant-welcome");
    if (welcome) welcome.remove();
}

async function askAssistant(question) {
    const query = String(question || "").trim();

    if (!query) return;

    removeAssistantWelcome();
    addAssistantMessage("user", query);

    assistantInput.value = "";
    assistantInput.focus();
    assistantSend.disabled = true;
    assistantSend.textContent = "Ищу...";
    assistantForm.classList.add("is-loading");

    const loading = document.createElement("div");
    loading.className = "chat-loading";
    loading.id = "assistant-loading";
    loading.textContent = "Поиск по базе знаний...";
    assistantMessages.appendChild(loading);
    assistantMessages.scrollTop = assistantMessages.scrollHeight;

    try {
        const response = await fetch("/api/assistant", {
            method: "POST",
            headers: {
                "Content-Type": "application/json; charset=utf-8"
            },
            body: JSON.stringify({ question: query })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Не удалось обработать вопрос.");
        }

        if (data.accepted) {
            addAssistantMessage("assistant", data.answer, data);
        } else {
            addAssistantMessage(
                "assistant",
                data.answer || "Не найдено подтверждённого ответа.",
                data
            );
        }
    } catch (error) {
        addAssistantMessage(
            "assistant",
            `Не удалось связаться с сервером: ${error.message}`
        );
    } finally {
        const loadingElement = document.getElementById("assistant-loading");
        if (loadingElement) loadingElement.remove();

        assistantSend.disabled = false;
        assistantSend.innerHTML = 'Отправить <span aria-hidden="true">→</span>';
        assistantForm.classList.remove("is-loading");
    }
}

if (assistantForm) {
    assistantForm.addEventListener("submit", event => {
        event.preventDefault();
        askAssistant(assistantInput.value);
    });

    assistantInput.addEventListener("keydown", event => {
        if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            assistantForm.requestSubmit();
        }
    });
}

document.querySelectorAll(".assistant-suggestion").forEach(button => {
    button.addEventListener("click", () => {
        askAssistant(button.dataset.question);
    });
});

document.getElementById("clear-assistant")?.addEventListener("click", () => {
    assistantMessages.innerHTML = `
        <div class="assistant-welcome">
            <div class="assistant-welcome-icon">✳</div>
            <strong>Диалог очищен.</strong>
            <p>Задайте новый вопрос о фотоаппаратах.</p>
            <span>Например:</span>
            <div class="assistant-suggestions">
                <button type="button" class="assistant-suggestion" data-question="Что такое оптический зум?">Что такое оптический зум?</button>
                <button type="button" class="assistant-suggestion" data-question="Для чего нужен телефото зум?">Для чего нужен телефото зум?</button>
                <button type="button" class="assistant-suggestion" data-question="Какие камеры подходят для путешествий?">Какие камеры подходят для путешествий?</button>
            </div>
        </div>
    `;

    assistantMessages.querySelectorAll(".assistant-suggestion").forEach(button => {
        button.addEventListener("click", () => askAssistant(button.dataset.question));
    });
});
