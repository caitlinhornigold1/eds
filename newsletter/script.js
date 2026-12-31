
const promptInput = document.getElementById("prompt");
const toneInput = document.getElementById("tone");
const lengthInput = document.getElementById("length");

const generateButton = document.getElementById("generateButton");
const buttonText = document.getElementById("buttonText");
const statusMessage = document.getElementById("statusMessage");

const results = document.getElementById("results");
const newsletterEditor = document.getElementById("newsletterEditor");
const explanationList = document.getElementById("explanationList");

const sourceList = document.getElementById("sourceList");
const sourceCount = document.getElementById("sourceCount");
const sourceSelection = document.getElementById("sourceSelection");

let availableSources = [];


// Escape HTML to prevent document content being interpreted as HTML
function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, character => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
    })[character]);
}


// Load available EDS sources
async function loadSources() {
    try {
        const response = await fetch("/sources/");

        if (!response.ok) {
            throw new Error("Could not retrieve sources.");
        }

        availableSources = await response.json();

        sourceCount.textContent = `${availableSources.length} documents available`;

        if (availableSources.length === 0) {
            sourceList.textContent = "No source documents found.";
            return;
        }

        sourceList.innerHTML = availableSources.map((source, index) => `
            <div class="source-item">
                <input
                    type="checkbox"
                    id="source-${index}"
                    value="${escapeHTML(source.title)}"
                    class="source-checkbox"
                >

                <label for="source-${index}">
                    ${escapeHTML(source.title)}
                    <span class="source-date">
                        ${escapeHTML(source.date || "Date unavailable")}
                    </span>
                </label>
            </div>
        `).join("");

    } catch (error) {
        sourceCount.textContent = "Unable to load sources.";
        sourceList.textContent = error.message;
    }
}


// Show or hide source selection
document.getElementById("toggleSources").addEventListener("click", () => {
    const isHidden = sourceSelection.classList.toggle("hidden");

    document.getElementById("toggleSources").textContent =
        isHidden ? "Show sources" : "Hide sources";
});


// Clear selected sources
document.getElementById("clearSources").addEventListener("click", () => {
    document.querySelectorAll(".source-checkbox").forEach(checkbox => {
        checkbox.checked = false;
    });
});


// Get selected source document titles
function getSelectedSources() {
    return Array.from(
        document.querySelectorAll(".source-checkbox:checked")
    ).map(checkbox => checkbox.value);
}


// Generate newsletter
generateButton.addEventListener("click", generateNewsletter);

async function generateNewsletter() {

    const prompt = promptInput.value.trim();

    if (!prompt) {
        statusMessage.textContent = "Please enter a newsletter topic.";
        promptInput.focus();
        return;
    }

    generateButton.disabled = true;
    buttonText.textContent = "Generating newsletter...";
    statusMessage.textContent = "Searching EDS documents and generating content...";

    results.classList.add("hidden");

    const requestData = {
        prompt: prompt,
        tone: toneInput.value,
        length: lengthInput.value,
        selected_sources: getSelectedSources()
    };

    try {
        const response = await fetch("/newsletter/generate", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(requestData)
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Newsletter generation failed.");
        }

        displayNewsletter(data.newsletter);
        displayExplanations(data.source_explanations || []);

        results.classList.remove("hidden");
        statusMessage.textContent = "Newsletter generated successfully!";

        results.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });

    } catch (error) {
        statusMessage.textContent = error.message;
    } finally {
        generateButton.disabled = false;
        buttonText.textContent = "✦ Generate newsletter";
    }
}


// Display newsletter content
function displayNewsletter(newsletter) {

    let html = `
        <h1>${escapeHTML(newsletter.title || "Untitled newsletter")}</h1>
    `;

    if (newsletter.introduction) {
        html += newsletter.introduction.map(paragraph => `
            <p>${escapeHTML(paragraph)}</p>
        `).join("");
    }

    if (newsletter.sections) {
        newsletter.sections.forEach(section => {

            html += `
                <h2>${escapeHTML(section.heading || "")}</h2>
            `;

            if (section.paragraphs) {
                html += section.paragraphs.map(paragraph => `
                    <p>${escapeHTML(paragraph)}</p>
                `).join("");
            }
        });
    }

    if (newsletter.conclusion) {
        html += newsletter.conclusion.map(paragraph => `
            <p>${escapeHTML(paragraph)}</p>
        `).join("");
    }

    newsletterEditor.innerHTML = html;
}


// Display source explanations separately
function displayExplanations(sources) {

    document.getElementById("sourceTotal").textContent =
        `${sources.length} sources`;

    if (sources.length === 0) {
        explanationList.innerHTML = `
            <p>No source explanations were returned.</p>
        `;
        return;
    }

    explanationList.innerHTML = sources.map(source => {

        const reviewWarning = source.needs_review
            ? `<span class="review-warning">Manual review required</span>`
            : "";

        const sourceUrl = source.url &&
            /^https?:\/\//i.test(source.url)
            ? `<a href="${escapeHTML(source.url)}" target="_blank" rel="noopener noreferrer">
                   View original document ↗
               </a>`
            : "No source URL available";

        return `
            <div class="explanation-card">

                <h3>${escapeHTML(source.title)}</h3>

                <div class="explanation-meta">
                    ${escapeHTML(source.organisation || "EDS")}
                    · ${escapeHTML(source.date || "Date unavailable")}
                </div>

                <p>
                    <strong>Relevant sections:</strong>
                    ${escapeHTML(
                        (source.relevant_sections || []).join(", ") ||
                        "Not specified"
                    )}
                </p>

                <p>
                    <strong>Information used:</strong><br>
                    ${escapeHTML(source.information_used)}
                </p>

                <p>
                    <strong>Explanation:</strong><br>
                    ${escapeHTML(source.explanation)}
                </p>

                <p>${sourceUrl}</p>

                ${reviewWarning}

            </div>
        `;

    }).join("");
}


// Copy editable newsletter content
document.getElementById("copyButton").addEventListener("click", async () => {

    try {
        await navigator.clipboard.writeText(
            newsletterEditor.innerText
        );

        const button = document.getElementById("copyButton");
        button.textContent = "Copied!";

        setTimeout(() => {
            button.textContent = "Copy newsletter";
        }, 2000);

    } catch (error) {
        alert("Unable to copy newsletter. Please select and copy the text manually.");
    }
});


// Load sources when page opens
loadSources();
