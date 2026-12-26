
"use strict";

const API = "http://127.0.0.1:8000";

const $ = id => document.getElementById(id);

let selectedFile = null;
let latestInspection = null;
let historyRecords = [];

const imageInput = $("imageInput");
const previewImage = $("previewImage");
const analyzeBtn = $("analyzeBtn");
const statusMessage = $("statusMessage");


// ======================================
// SAFE DISPLAY HELPERS
// ======================================

function setText(id, value) {
    const element = $(id);
    if (element) {
        element.textContent =
            value === null || value === undefined || value === ""
                ? "--"
                : String(value);
    }
}

function showImage(id, base64) {
    const element = $(id);

    if (!base64) {
        element.removeAttribute("src");
        element.alt = "Visualization unavailable";
        return;
    }

    element.src = "data:image/png;base64," + base64;
}

function clearElement(element) {
    while (element.firstChild) {
        element.removeChild(element.firstChild);
    }
}


// ======================================
// FILE UPLOAD AND PREVIEW
// ======================================

$("browseBtn").addEventListener("click", () => {
    imageInput.click();
});

imageInput.addEventListener("change", event => {
    const file = event.target.files[0];
    if (file) selectImage(file);
});

function selectImage(file) {

    if (!file.type.startsWith("image/")) {
        statusMessage.textContent = "Please select a valid image.";
        return;
    }

    if (file.size > 15 * 1024 * 1024) {
        statusMessage.textContent = "Image must be smaller than 15 MB.";
        return;
    }

    selectedFile = file;

    if (previewImage.dataset.objectUrl) {
        URL.revokeObjectURL(previewImage.dataset.objectUrl);
    }

    const objectUrl = URL.createObjectURL(file);
    previewImage.dataset.objectUrl = objectUrl;
    previewImage.src = objectUrl;
    previewImage.style.display = "block";

    $("previewPlaceholder").style.display = "none";

    analyzeBtn.disabled = false;
    statusMessage.textContent = "Image ready: " + file.name;
}

const dropArea = $("dropArea");

dropArea.addEventListener("dragover", event => {
    event.preventDefault();
    dropArea.classList.add("dragover");
});

dropArea.addEventListener("dragleave", () => {
    dropArea.classList.remove("dragover");
});

dropArea.addEventListener("drop", event => {
    event.preventDefault();
    dropArea.classList.remove("dragover");

    const file = event.dataTransfer.files[0];
    if (file) selectImage(file);
});


// ======================================
// PROBABILITY GRAPH
// ======================================

function drawProbabilityChart(probabilities) {

    const canvas = $("probabilityChart");
    const ctx = canvas.getContext("2d");

    const entries = Object.entries(probabilities || {});
    const width = canvas.clientWidth || 600;
    const height = 230;
    const dpr = window.devicePixelRatio || 1;

    canvas.width = width * dpr;
    canvas.height = height * dpr;

    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    if (!entries.length) {
        ctx.fillStyle = "#91a8c2";
        ctx.font = "12px Inter";
        ctx.fillText("Probability data unavailable", 15, 35);
        return;
    }

    const left = 92;
    const right = 50;
    const usable = width - left - right;
    const top = 14;
    const rowGap = 40;

    entries.forEach(([name, raw], index) => {

        const value = Math.max(0, Math.min(100, Number(raw) || 0));
        const y = top + index * rowGap;

        ctx.font = "11px Inter";
        ctx.fillStyle = "#d8e7f7";
        ctx.textAlign = "left";
        ctx.fillText(name, 0, y + 13);

        ctx.fillStyle = "#203850";
        ctx.fillRect(left, y, usable, 12);

        const gradient = ctx.createLinearGradient(left, 0, left + usable, 0);
        gradient.addColorStop(0, "#1675e8");
        gradient.addColorStop(1, "#45d9ff");

        ctx.fillStyle = gradient;
        ctx.fillRect(left, y, usable * value / 100, 12);

        ctx.fillStyle = "#45d9ff";
        ctx.textAlign = "right";
        ctx.fillText(value.toFixed(2) + "%", width, y + 12);
    });
}


function renderProbabilityList(probabilities) {

    const container = $("probabilityBars");
    clearElement(container);

    Object.entries(probabilities || {}).forEach(([name, raw]) => {

        const value = Math.max(0, Math.min(100, Number(raw) || 0));

        const row = document.createElement("div");
        row.className = "probability-row";

        const label = document.createElement("div");
        label.className = "probability-label";

        const title = document.createElement("span");
        title.textContent = name;

        const percentage = document.createElement("span");
        percentage.textContent = value.toFixed(2) + "%";

        label.append(title, percentage);

        const track = document.createElement("div");
        track.className = "probability-track";

        const fill = document.createElement("div");
        fill.className = "probability-fill";

        track.appendChild(fill);
        row.append(label, track);
        container.appendChild(row);

        requestAnimationFrame(() => {
            fill.style.width = value + "%";
        });
    });

    drawProbabilityChart(probabilities);
}


// ======================================
// OUTPUT 1: CLASSIFICATION
// ======================================

function renderClassification(data) {

    setText("predictedDefect", data.predicted_defect);
    setText("confidenceValue", Number(data.confidence).toFixed(2) + "%");
    setText("inspectionId", "#" + data.inspection_id);

    const knownClasses = [
        "Normal", "Dent", "Nick", "Scratch", "Corrosion"
    ];

    if (!knownClasses.includes(data.predicted_defect)) {
        throw new Error("Unexpected classification label from backend.");
    }
}


// ======================================
// OUTPUTS 3, 4, 5: VISUALIZATIONS
// ======================================

function renderVisualizations(data) {

    const visuals = data.visualizations || {};

    showImage("originalOutput", visuals.original_image);
    showImage("maskOutput", visuals.segmentation_mask);
    showImage("overlayOutput", visuals.defect_overlay);
    showImage("gradcamOutput", visuals.gradcam_heatmap);
}


// ======================================
// OUTPUT 6: SEVERITY
// ======================================

function renderSeverity(data) {

    const severity = data.severity_assessment || {};
    const level = severity.level || "Not available";

    setText("severityValue", level);
    setText("severityBadge", level.toUpperCase());

    const area = Number(severity.affected_area_percentage);

    if (Number.isFinite(area)) {
        const safeArea = Math.max(0, Math.min(100, area));

        setText("areaValue", safeArea.toFixed(2) + "%");
        setText("areaLarge", safeArea.toFixed(2) + "%");

        $("areaMeterFill").style.width = safeArea + "%";
    } else {
        setText("areaValue", "Not available");
        setText("areaLarge", "Not available");
        $("areaMeterFill").style.width = "0%";
    }

    const explanations = {
        "Low": "Prototype assessment indicates a lower predicted affected image area.",
        "Medium": "Prototype assessment indicates a moderate predicted affected image area.",
        "High": "Prototype assessment indicates a larger predicted affected image area.",
        "No defect classified": "The CNN classified the image as Normal."
    };

    setText(
        "severityDescription",
        explanations[level] || "Severity information unavailable."
    );

    setText(
        "severityNote",
        severity.assessment_type ||
        "Prototype heuristic, not a certified engineering rating."
    );
}


// ======================================
// OUTPUT 7: HEALTH
// ======================================

function renderHealth(data) {

    const health = data.blade_health_assessment || {};

    setText("healthCondition", health.condition);
    setText("healthPriority", health.inspection_priority);
    setText("healthScore", health.note);
}


// ======================================
// OUTPUT 8: MAINTENANCE
// ======================================

function renderMaintenance(data) {

    const container = $("maintenanceList");
    clearElement(container);

    const recommendations = data.maintenance_recommendations || [];

    if (!recommendations.length) {
        const li = document.createElement("li");
        li.textContent = "No maintenance recommendations returned.";
        container.appendChild(li);
        return;
    }

    recommendations.forEach(item => {
        const li = document.createElement("li");
        li.textContent = item;
        container.appendChild(li);
    });
}


// ======================================
// OUTPUT 9: HISTORY AND ANALYTICS
// ======================================

function drawHistoryChart(records) {

    const canvas = $("historyChart");
    const ctx = canvas.getContext("2d");

    const width = canvas.clientWidth || 600;
    const height = 180;
    const dpr = window.devicePixelRatio || 1;

    canvas.width = width * dpr;
    canvas.height = height * dpr;

    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    if (!records.length) {
        ctx.fillStyle = "#91a8c2";
        ctx.font = "12px Inter";
        ctx.fillText("No inspection history available yet", 12, 30);
        return;
    }

    const counts = {};

    records.forEach(record => {
        const name = record.predicted_defect || "Unknown";
        counts[name] = (counts[name] || 0) + 1;
    });

    const entries = Object.entries(counts);
    const max = Math.max(1, ...entries.map(item => item[1]));

    const left = 12;
    const gap = 12;
    const barWidth = Math.max(
        12,
        (width - left * 2 - gap * (entries.length - 1)) / entries.length
    );

    entries.forEach(([name, count], index) => {

        const x = left + index * (barWidth + gap);
        const barHeight = (count / max) * 100;

        ctx.fillStyle = "#1d3854";
        ctx.fillRect(x, 18, barWidth, 112);

        const gradient = ctx.createLinearGradient(0, 130, 0, 20);
        gradient.addColorStop(0, "#1675e8");
        gradient.addColorStop(1, "#45d9ff");

        ctx.fillStyle = gradient;
        ctx.fillRect(x, 130 - barHeight, barWidth, barHeight);

        ctx.fillStyle = "#45d9ff";
        ctx.font = "11px Inter";
        ctx.textAlign = "center";
        ctx.fillText(String(count), x + barWidth / 2, 14);

        ctx.save();
        ctx.translate(x + barWidth / 2, 150);
        ctx.rotate(-0.3);
        ctx.fillStyle = "#a9bdd2";
        ctx.font = "9px Inter";
        ctx.fillText(name, 0, 0);
        ctx.restore();
    });
}


async function loadHistory() {

    const body = $("historyBody");
    body.innerHTML = "<tr><td colspan='5'>Loading records...</td></tr>";

    try {

        const response = await fetch(API + "/history");

        if (!response.ok) {
            throw new Error("History endpoint unavailable");
        }

        const result = await response.json();
        historyRecords = result.inspections || [];

        setText("historyCount", result.total_inspections ?? historyRecords.length);

        clearElement(body);

        if (!historyRecords.length) {
            body.innerHTML =
                "<tr><td colspan='5'>No inspection records yet.</td></tr>";
        } else {

            [...historyRecords].reverse().forEach(item => {

                const row = document.createElement("tr");

                const values = [
                    "#" + item.inspection_id,
                    item.filename,
                    item.predicted_defect,
                    Number(item.confidence).toFixed(2) + "%",
                    item.inspection_time
                ];

                values.forEach(value => {
                    const cell = document.createElement("td");
                    cell.textContent = value ?? "--";
                    row.appendChild(cell);
                });

                body.appendChild(row);
            });
        }

        drawHistoryChart(historyRecords);

    } catch (error) {

        body.innerHTML =
            "<tr><td colspan='5'>History could not be loaded.</td></tr>";

        console.error(error);
    }
}


// ======================================
// OUTPUT 10: PREDICTIVE MAINTENANCE
// ======================================

function renderPredictiveMaintenance(data) {

    const p = data.predictive_maintenance || {};

    setText("rulValue", p.remaining_useful_life ?? "Not available");
    setText("failureRisk", p.failure_probability ?? "Not available");
    setText("nextInspection", p.next_inspection_date ?? "Not available");

    setText(
        "predictiveStatus",
        p.status || "Operating history and a validated predictive model are required."
    );
}


// ======================================
// MODEL LIMITATIONS
// ======================================

function renderLimitations(data) {

    const container = $("limitationsList");
    clearElement(container);

    (data.limitations || []).forEach(item => {
        const li = document.createElement("li");
        li.textContent = item;
        container.appendChild(li);
    });
}


// ======================================
// COMPLETE DASHBOARD
// ======================================

function renderDashboard(data) {

    latestInspection = data;

    $("dashboardEmpty").hidden = true;
    $("dashboardContent").hidden = false;

    setText("inspectionTitle", "Inspection #" + data.inspection_id);

    setText(
        "inspectionMeta",
        (data.filename || "Blade image") +
        " | " + (data.inspection_time || "")
    );

    renderClassification(data);
    renderProbabilityList(data.all_class_probabilities);
    renderVisualizations(data);
    renderSeverity(data);
    renderHealth(data);
    renderMaintenance(data);
    renderPredictiveMaintenance(data);
    renderLimitations(data);

    loadHistory();

    $("dashboard").scrollIntoView({ behavior: "smooth" });
}


// ======================================
// RUN INSPECTION
// ======================================

analyzeBtn.addEventListener("click", async () => {

    if (!selectedFile) {
        statusMessage.textContent = "Select an image first.";
        return;
    }

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "AI Processing...";
    statusMessage.textContent =
        "Running CNN classification, U-Net segmentation and Grad-CAM...";

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {

        const response = await fetch(API + "/upload", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Inspection failed.");
        }

        renderDashboard(data);

        statusMessage.textContent =
            "Inspection completed. All available model outputs loaded.";

    } catch (error) {

        console.error("Inspection error:", error);

        statusMessage.textContent =
            "Inspection error: " + error.message;

    } finally {

        analyzeBtn.disabled = false;
        analyzeBtn.textContent = "Run AI Inspection →";
    }
});


// ======================================
// REPORT EXPORT
// ======================================

$("downloadReportBtn").addEventListener("click", () => {

    if (!latestInspection) {
        setText("reportStatus", "Run an inspection before exporting.");
        return;
    }

    setText(
        "reportStatus",
        "In the print dialog, select Save as PDF."
    );

    window.print();
});


// ======================================
// NAVIGATION AND REFRESH
// ======================================

$("backBtn").addEventListener("click", () => {
    $("inspection").scrollIntoView({ behavior: "smooth" });
});

$("refreshHistoryBtn").addEventListener("click", loadHistory);

window.addEventListener("resize", () => {

    if (latestInspection) {
        drawProbabilityChart(latestInspection.all_class_probabilities);
        drawHistoryChart(historyRecords);
    }
});


// ======================================
// INITIAL STATUS CHECK
// ======================================

async function checkBackend() {

    try {

        const response = await fetch(API + "/model-status");

        if (!response.ok) throw new Error("Backend unavailable");

        const status = await response.json();

        if (
            status.cnn === "Loaded successfully" &&
            status.unet === "Loaded successfully"
        ) {
            statusMessage.textContent =
                "✓ CNN and U-Net connected. Ready for inspection.";
        } else {
            statusMessage.textContent =
                "Backend is running, but check model status.";
        }

    } catch (error) {

        statusMessage.textContent =
            "Backend connection unavailable. Start FastAPI first.";
    }
}

checkBackend();
