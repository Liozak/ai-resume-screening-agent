/**
 * AI Resume Screening Agent — Frontend Logic
 * Handles file upload, analysis request, and results rendering.
 */

const API_BASE = '/api';

// ─── DOM Elements ───────────────────────────────────────────────────
const uploadZone = document.getElementById('upload-zone');
const fileInput = document.getElementById('file-input');
const fileList = document.getElementById('file-list');
const uploadBtn = document.getElementById('upload-btn');
const uploadStatus = document.getElementById('upload-status');
const jobDesc = document.getElementById('job-description');
const topKInput = document.getElementById('top-k');
const thresholdInput = document.getElementById('threshold');
const analyzeBtn = document.getElementById('analyze-btn');
const loadingSection = document.getElementById('loading-section');
const loadingText = document.getElementById('loading-text');
const progressFill = document.getElementById('progress-fill');
const resultsSection = document.getElementById('results-section');
const resultsSummary = document.getElementById('results-summary');
const spotlightSection = document.getElementById('spotlight-section');
const spotlightName = document.getElementById('spotlight-name');
const spotlightScore = document.getElementById('spotlight-score');
const spotlightExplanation = document.getElementById('spotlight-explanation');
const candidatesGrid = document.getElementById('candidates-grid');

// ─── State ──────────────────────────────────────────────────────────
let selectedFiles = [];
let resumesUploaded = false;

// ─── Upload Zone Events ─────────────────────────────────────────────
uploadZone.addEventListener('click', () => fileInput.click());

uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('drag-over');
});

uploadZone.addEventListener('dragleave', () => {
    uploadZone.classList.remove('drag-over');
});

uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    const files = Array.from(e.dataTransfer.files).filter(f => f.name.toLowerCase().endsWith('.pdf'));
    addFiles(files);
});

fileInput.addEventListener('change', () => {
    addFiles(Array.from(fileInput.files));
    fileInput.value = '';
});

function addFiles(files) {
    files.forEach(f => {
        if (!selectedFiles.find(s => s.name === f.name)) {
            selectedFiles.push(f);
        }
    });
    renderFileList();
}

function renderFileList() {
    fileList.innerHTML = selectedFiles.map((f, i) =>
        `<div class="file-chip">
            <span>📄 ${f.name}</span>
            <span class="remove-file" data-index="${i}">&times;</span>
        </div>`
    ).join('');
    fileList.querySelectorAll('.remove-file').forEach(btn => {
        btn.addEventListener('click', (e) => {
            selectedFiles.splice(parseInt(e.target.dataset.index), 1);
            renderFileList();
        });
    });
    uploadBtn.disabled = selectedFiles.length === 0;
}

// ─── Upload Handler ─────────────────────────────────────────────────
uploadBtn.addEventListener('click', async () => {
    if (selectedFiles.length === 0) return;

    uploadBtn.disabled = true;
    uploadBtn.textContent = 'Uploading...';
    uploadStatus.innerHTML = '';

    const formData = new FormData();
    selectedFiles.forEach(f => formData.append('files', f));

    try {
        const res = await fetch(`${API_BASE}/upload-resumes`, {
            method: 'POST',
            body: formData,
        });
        const data = await res.json();

        if (res.ok) {
            resumesUploaded = true;
            uploadStatus.innerHTML = `<span class="status-success">✅ ${data.message}</span>`;
            if (data.errors && data.errors.length > 0) {
                uploadStatus.innerHTML += `<br><span class="status-error">⚠️ Errors: ${data.errors.join(', ')}</span>`;
            }
            updateAnalyzeBtn();
        } else {
            uploadStatus.innerHTML = `<span class="status-error">❌ ${data.detail || 'Upload failed'}</span>`;
        }
    } catch (err) {
        uploadStatus.innerHTML = `<span class="status-error">❌ Connection error: ${err.message}</span>`;
    }

    uploadBtn.disabled = false;
    uploadBtn.textContent = 'Upload Resumes';
});

// ─── Analyze Button State ───────────────────────────────────────────
jobDesc.addEventListener('input', updateAnalyzeBtn);

function updateAnalyzeBtn() {
    analyzeBtn.disabled = !(resumesUploaded && jobDesc.value.trim().length >= 50);
}

// ─── Analyze Handler ────────────────────────────────────────────────
analyzeBtn.addEventListener('click', async () => {
    const jd = jobDesc.value.trim();
    if (jd.length < 50) return alert('Job description must be at least 50 characters.');

    // Show loading
    loadingSection.style.display = 'block';
    resultsSection.style.display = 'none';
    analyzeBtn.disabled = true;
    analyzeBtn.textContent = 'Processing...';

    // Animate progress bar
    let progress = 0;
    const progressInterval = setInterval(() => {
        progress = Math.min(progress + Math.random() * 8, 90);
        progressFill.style.width = progress + '%';
        if (progress < 30) loadingText.textContent = 'Embedding documents...';
        else if (progress < 60) loadingText.textContent = 'Computing similarity scores...';
        else loadingText.textContent = 'Evaluating candidates with Gemini AI...';
    }, 800);

    const body = {
        job_description: jd,
        top_k: parseInt(topKInput.value) || 5,
    };
    const threshold = parseFloat(thresholdInput.value);
    if (!isNaN(threshold)) body.threshold_score = threshold;

    try {
        const res = await fetch(`${API_BASE}/analyze`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        const data = await res.json();

        clearInterval(progressInterval);
        progressFill.style.width = '100%';

        setTimeout(() => {
            loadingSection.style.display = 'none';
            if (res.ok) {
                renderResults(data);
            } else {
                alert('Analysis failed: ' + (data.detail || 'Unknown error'));
            }
        }, 500);
    } catch (err) {
        clearInterval(progressInterval);
        loadingSection.style.display = 'none';
        alert('Connection error: ' + err.message);
    }

    analyzeBtn.disabled = false;
    analyzeBtn.textContent = 'Analyze Candidates';
});

// ─── Render Results ─────────────────────────────────────────────────
function renderResults(data) {
    resultsSection.style.display = 'block';
    resultsSummary.textContent = `${data.candidates_evaluated} candidate(s) evaluated from ${data.total_resumes_processed} resume(s)`;

    // Spotlight for #1
    if (data.candidates && data.candidates.length > 0) {
        const top = data.candidates[0];
        spotlightSection.style.display = 'block';
        spotlightName.textContent = top.name || top.filename;
        spotlightScore.textContent = top.weighted_score + '/10';
        spotlightExplanation.textContent = data.top_candidate_explanation || top.final_summary;
    } else {
        spotlightSection.style.display = 'none';
    }

    // Candidate cards
    candidatesGrid.innerHTML = data.candidates.map(c => `
        <div class="candidate-card">
            <div class="candidate-top">
                <div class="candidate-info">
                    <div class="candidate-rank">${c.rank}</div>
                    <div>
                        <div class="candidate-name">${c.name || 'Unknown'}</div>
                        <div class="candidate-file">${c.filename}</div>
                    </div>
                </div>
                <div class="candidate-score-big">${c.weighted_score}/10</div>
            </div>
            <div class="scores-row">
                <div class="score-pill">Skills <span>${c.skills_score}/10</span></div>
                <div class="score-pill">Experience <span>${c.experience_score}/10</span></div>
                <div class="score-pill">Projects <span>${c.projects_score}/10</span></div>
                <div class="score-pill">Similarity <span>${(c.similarity_score * 100).toFixed(1)}%</span></div>
            </div>
            ${renderTags('Skills', c.skills, 'tag-skill')}
            ${renderTags('Strengths', c.strengths, 'tag-strength')}
            ${renderTags('Weaknesses', c.weaknesses, 'tag-weakness')}
            ${renderTags('Skill Gaps', c.skill_gaps, 'tag-gap')}
            <div class="candidate-summary">${c.final_summary}</div>
        </div>
    `).join('');

    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function renderTags(label, items, cls) {
    if (!items || items.length === 0) return '';
    return `
        <div class="tags-section">
            <div class="tags-label">${label}</div>
            <div class="tags">${items.map(t => `<span class="tag ${cls}">${t}</span>`).join('')}</div>
        </div>
    `;
}
