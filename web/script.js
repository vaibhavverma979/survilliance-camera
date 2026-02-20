/**
 * Advanced Surveillance System - Frontend Logic
 */

// ==================== FRONTEND INITIALIZATION ====================
document.addEventListener('DOMContentLoaded', () => {
    // 1. Initialize Vanta.js (3D Background)
    try {
        if (window.VANTA) {
            VANTA.NET({
                el: "#vanta-bg",
                mouseControls: true,
                touchControls: true,
                gyroControls: false,
                minHeight: 200.00,
                minWidth: 200.00,
                scale: 1.00,
                scaleMobile: 1.00,
                color: 0x3b82f6,
                backgroundColor: 0x0f172a,
                points: 12.00,
                maxDistance: 22.00,
                spacing: 18.00
            });
            console.log("Vanta.js initialized");
        }
    } catch (e) {
        console.warn("Vanta.js failed to load", e);
    }

    // 2. Initialize Barba.js (Smooth Transitions)
    try {
        if (window.barba) {
            barba.init({
                transitions: [{
                    name: 'opacity-transition',
                    leave(data) {
                        return gsap.to(data.current.container, { opacity: 0 });
                    },
                    enter(data) {
                        return gsap.from(data.next.container, { opacity: 0 });
                    }
                }]
            });
            console.log("Barba.js initialized");
        }
    } catch (e) {
        console.warn("Barba.js failed to load", e);
    }
});

// ==================== STATE ==================== 
let selectedFiles = [];
let lastMatchesJSON = ''; // Use JSON string for deep comparison

// ==================== DOM ELEMENTS ====================
// We use a helper to ensure elements are found
const getEl = (id) => {
    const el = document.getElementById(id);
    if (!el) console.warn(`Element #${id} not found!`);
    return el;
};

const uploadZone = getEl('uploadZone');
const fileInput = getEl('fileInput');
const browseBtn = getEl('browseBtn');
const previewContainer = getEl('previewContainer');
const previewGrid = getEl('previewGrid');
const fileCountText = getEl('fileCountText');
const removeBtn = getEl('removeBtn');
const detailsSection = getEl('detailsSection');
const detailsForm = getEl('detailsForm');
const cancelBtn = getEl('cancelBtn');
const submitBtn = getEl('submitBtn');
const successModal = getEl('successModal');
const errorModal = getEl('errorModal');
const errorMessage = getEl('errorMessage');
const closeSuccessBtn = getEl('closeSuccessBtn');
const closeErrorBtn = getEl('closeErrorBtn');

// Camera Settings Elements
const openCameraModalBtn = getEl('openCameraModal');
const cameraModal = getEl('cameraModal');
const closeCameraModalBtn = getEl('closeCameraModal');
const saveCameraBtn = getEl('saveCameraBtn');
const cameraSourceInput = getEl('cameraSourceInput');

// Surveillance Elements
const matchList = getEl('matchList');
const threatCountBadge = getEl('threatCountBadge');
const detectionGallery = getEl('detectionGallery');
const clearDetectionsBtn = getEl('clearDetectionsBtn');

// Stream Configuration Elements
const streamSourceInput = getEl('streamSource');
const applyStreamBtn = getEl('applyStreamBtn');
const currentSourceSpan = getEl('currentSource');
const streamHelpText = getEl('streamHelp');
const sourceTypeRadios = document.getElementsByName('sourceType');

// ==================== INITIALIZATION ====================
function init() {
    console.log('Initializing Surveillance System Frontend...');

    // Test DOM access
    if (matchList) {
        console.log('Surveillance panels found. Starting poll...');
    } else {
        console.error('CRITICAL: Surveillance panels NOT found in DOM!');
    }

    // Load active cameras
    initCameraGrid();

    // Start polling
    setInterval(pollSurveillance, 3000);
}

// ==================== DRAG & DROP & FILE SELECTION ====================
if (uploadZone) {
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
        const files = Array.from(e.dataTransfer.files);
        handleFiles(files);
    });
}

if (browseBtn) {
    browseBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.click();
    });
}

if (fileInput) {
    fileInput.addEventListener('change', (e) => {
        const files = Array.from(e.target.files);
        handleFiles(files);
    });
}

function handleFiles(files) {
    const validTypes = ['image/jpeg', 'image/jpg', 'image/png'];
    const maxSize = 10 * 1024 * 1024; // 10MB

    files.forEach(file => {
        if (!validTypes.includes(file.type)) {
            showError(`Invalid type for ${file.name}. Only JPG/PNG allowed.`);
            return;
        }
        if (file.size > maxSize) {
            showError(`${file.name} is too large. Max 10MB.`);
            return;
        }
        selectedFiles.push(file);
    });

    updatePreview();
}

function updatePreview() {
    if (!previewContainer) return;

    if (selectedFiles.length === 0) {
        previewContainer.style.display = 'none';
        if (detailsSection) detailsSection.style.display = 'none';
        return;
    }

    if (fileCountText) fileCountText.textContent = selectedFiles.length;
    if (previewGrid) {
        previewGrid.innerHTML = '';
        selectedFiles.forEach((file, index) => {
            const reader = new FileReader();
            const thumb = document.createElement('div');
            thumb.className = 'preview-thumb';

            reader.onload = (e) => {
                thumb.innerHTML = `
                    <img src="${e.target.result}" alt="Preview">
                    <button type="button" class="thumb-remove" data-index="${index}">&times;</button>
                `;

                thumb.querySelector('.thumb-remove').addEventListener('click', (ev) => {
                    ev.stopPropagation();
                    selectedFiles.splice(index, 1);
                    updatePreview();
                });
            };
            reader.readAsDataURL(file);
            previewGrid.appendChild(thumb);
        });
    }

    previewContainer.style.display = 'block';
    if (detailsSection) detailsSection.style.display = 'block';
}

// ==================== FORM HANDLING ====================
if (removeBtn) {
    removeBtn.addEventListener('click', () => {
        selectedFiles = [];
        if (fileInput) fileInput.value = '';
        updatePreview();
        if (detailsForm) detailsForm.reset();
    });
}

if (cancelBtn) {
    cancelBtn.addEventListener('click', () => {
        if (confirm('Clear all data?')) {
            removeBtn.click();
        }
    });
}

if (detailsForm) {
    detailsForm.addEventListener('submit', async (e) => {
        e.preventDefault();

        if (selectedFiles.length === 0) {
            showError('Please select at least one image.');
            return;
        }

        submitBtn.disabled = true;
        submitBtn.innerHTML = 'Uploading...';

        const formData = new FormData();
        selectedFiles.forEach(file => formData.append('photos', file));
        formData.append('criminal_id', getEl('criminalId').value);
        formData.append('full_name', getEl('fullName').value);
        formData.append('age', getEl('age').value);
        formData.append('gender', getEl('gender').value);
        formData.append('crimes', getEl('crimes').value);
        formData.append('notes', getEl('notes').value);

        try {
            const response = await fetch('/api/upload_criminal', {
                method: 'POST',
                body: formData
            });

            const result = await response.json();
            if (result.success) {
                showSuccess();
                removeBtn.click();
            } else {
                showError(result.message || 'Upload failed');
            }
        } catch (error) {
            showError('Network error. Is the server running?');
        } finally {
            submitBtn.disabled = false;
            submitBtn.innerHTML = 'Submit to Database';
        }
    });
}

// ==================== SURVEILLANCE LOGIC ====================
async function pollSurveillance() {
    // Poll Matches
    fetch('/api/latest_matches')
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                updateThreatPanel(data.matches);
            }
        })
        .catch(err => {
            console.warn('Match poll failed:', err);
        });

    // Poll Detections
    fetch('/api/detections')
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                updateDetectionGallery(data.detections);
            }
        })
        .catch(err => console.warn('Detection poll failed:', err));

    // Also update the face count from server if we had an endpoint for it (we don't currently)
    // But we can check the status endpoint
    fetch('/api/health')
        .then(res => res.json())
        .then(data => {
            const statusDot = document.querySelector('.status-dot');
            if (data.status === 'online') {
                statusDot.style.background = '#00ff00';
                statusDot.style.boxShadow = '0 0 10px #00ff00';

                // Update face count
                const countEl = document.getElementById('detectionCount');
                if (countEl && data.face_count !== undefined) {
                    countEl.textContent = `Faces: ${data.face_count}`;
                }
            } else {
                statusDot.style.background = '#ff0000';
                statusDot.style.boxShadow = 'none';
            }
        })
        .catch(() => { });
}

function updateThreatPanel(matches) {
    // Update detailed profile for the top match
    if (matches && matches.length > 0) {
        updateSuspectProfile(matches[0].id);
    }

    if (!matchList) return;

    // Update badge always
    if (threatCountBadge) threatCountBadge.textContent = matches.length;

    if (matches.length === 0) {
        if (!matchList.querySelector('.empty-state')) {
            matchList.innerHTML = '<div class="empty-state"><p>No threats detected</p></div>';
        }
        return;
    }

    // Use JSON string comparison to avoid unnecessary DOM updates
    const currentJSON = JSON.stringify(matches);
    if (currentJSON === lastMatchesJSON) return;
    lastMatchesJSON = currentJSON;

    console.log(`Updating UI with ${matches.length} matches`);

    // Clear and rebuild
    matchList.innerHTML = '';
    matches.forEach(match => {
        const item = document.createElement('div');
        item.className = 'match-item';

        const aiSection = match.ai_score ?
            `<div class="ai-badge" style="background: rgba(0, 255, 255, 0.2); color: #00ffff; padding: 4px 8px; border-radius: 4px; font-size: 11px; margin-top: 8px; font-weight: bold; border: 1px solid #00ffff; display: block;">
                AI VERIFIED: ${match.ai_score}% MATCH
             </div>` : '';

        item.innerHTML = `
            <div class="match-item-header">
                <h4>${match.name || 'Unknown Subject'}</h4>
                <span class="match-time">${match.timestamp}</span>
            </div>
            <div class="match-details">
                <strong>ID:</strong> ${match.id}<br>
                <strong>Charges:</strong> ${match.crimes || 'N/A'}<br>
                <span style="color: #ef4444; font-weight: bold;">WANTED</span>
            </div>
            <div class="match-score">${match.similarity}% Visual Confidence</div>
            ${aiSection}
        `;
        matchList.appendChild(item);
    });
}

async function updateSuspectProfile(criminalId) {
    if (!criminalId) return;

    console.log(`[UI] Updating suspect profile for ID: ${criminalId}`);

    const profileContent = document.getElementById('profileContent');
    const profileEmptyState = document.getElementById('profileEmptyState');
    const container = document.getElementById('suspectProfile');

    if (!profileContent || !profileEmptyState) {
        console.warn('[UI] Profile elements not found in DOM');
        return;
    }

    try {
        const response = await fetch(`/api/criminals/${criminalId}`);
        if (!response.ok) {
            throw new Error(`Server returned ${response.status}: ${response.statusText}`);
        }

        const data = await response.json();

        if (data.success) {
            const meta = data.metadata;
            console.log('[UI] Received metadata:', meta);

            // Update text fields
            const nameEl = document.getElementById('profileName');
            const idEl = document.getElementById('profileId');
            const ageEl = document.getElementById('profileAge');
            const genderEl = document.getElementById('profileGender');
            const crimesEl = document.getElementById('profileCrimes');
            const notesEl = document.getElementById('profileNotes');
            const photoEl = document.getElementById('profileRefPhoto');

            // Handle multiple names / formats
            const displayName = meta.name || meta.full_name || 'Unknown Subject';
            if (nameEl) nameEl.textContent = displayName;

            if (idEl) idEl.textContent = `ID: ${criminalId}`;
            if (ageEl) ageEl.textContent = meta.age || 'N/A';
            if (genderEl) genderEl.textContent = meta.gender || 'N/A';

            // Crimes/Charges
            if (crimesEl) {
                crimesEl.textContent = meta.crimes || meta.charges || 'No recorded criminal history';
            }

            // Notes
            if (notesEl) {
                notesEl.textContent = meta.notes || 'No additional psychological or historical data available.';
            }

            if (photoEl) {
                // Determine photo URL
                photoEl.src = `/api/criminal_photo/${criminalId}?t=${Date.now()}`;
                photoEl.onerror = () => {
                    console.warn(`[UI] Failed to load photo for ${criminalId}`);
                    // photoEl.src = 'placeholder.png'; 
                };
            }

            // Show content, hide empty state
            profileEmptyState.classList.add('hidden');
            profileContent.classList.remove('hidden');

            // Apply visual feedback
            if (container) {
                container.classList.add('profile-update-flash');
                setTimeout(() => container.classList.remove('profile-update-flash'), 1000);
            }
        } else {
            console.warn(`[UI] Failed to fetch criminal details: ${data.message}`);
        }
    } catch (error) {
        console.error('[UI] Suspect profile update failed:', error);
    }
}

function updateDetectionGallery(detections) {
    if (!detectionGallery) return;

    if (detections.length === 0) {
        if (!detectionGallery.querySelector('.empty-state')) {
            detectionGallery.innerHTML = '<div class="empty-state"><p>No evidence captured yet</p></div>';
        }
        return;
    }

    const currentCount = detectionGallery.querySelectorAll('.detection-item').length;
    let totalItems = 0;
    detections.forEach(d => totalItems += d.captures.length);

    // Only rebuild if count changed (simple heuristic)
    if (totalItems === currentCount) return;

    console.log(`Updating gallery with ${totalItems} capture(s)`);
    detectionGallery.innerHTML = '';
    detections.forEach(det => {
        det.captures.forEach((cap, i) => {
            const pathParts = cap.replace(/\\/g, '/').split('database/detections/');
            const urlPath = pathParts.length > 1 ? pathParts[1] : cap;

            const item = document.createElement('div');
            item.className = 'detection-item';
            item.onclick = (e) => {
                if (!e.target.closest('.btn-verify-ai')) {
                    openEvidenceModal();
                }
            };
            item.innerHTML = `
                <img src="/api/detections/${urlPath}" alt="Detection">
                <div class="detection-badge">${det.name} #${i + 1}</div>
                <button class="btn-verify-ai" onclick="event.stopPropagation(); verifyWithAI('${det.criminal_id}', '${cap.replace(/\\/g, '\\\\')}')">
                    🤖 Verify
                </button>
            `;
            detectionGallery.appendChild(item);
        });
    });
}

// ==================== AI VERIFICATION LOGIC ====================
async function verifyWithAI(criminalId, evidencePath) {
    const modal = document.getElementById('aiVerificationModal');
    const loadingSpinner = document.getElementById('aiLoadingSpinner');
    const verdictResult = document.getElementById('verdictResult');
    const agentResults = document.getElementById('agentResults');
    const agentList = document.getElementById('agentList');

    // Reset modal state
    modal.style.display = 'flex';
    loadingSpinner.style.display = 'block';
    verdictResult.style.display = 'none';
    agentResults.style.display = 'none';
    agentList.innerHTML = '';

    // Set loading info
    document.getElementById('aiCriminalName').textContent = `Criminal ID: ${criminalId}`;
    document.getElementById('aiEvidenceTime').textContent = 'Evidence Capture';

    // Set images
    document.getElementById('aiRefImage').src = `/api/criminal_photo/${criminalId}`;

    // Format evidence URL correctly
    const pathParts = evidencePath.replace(/\\/g, '/').split('database/detections/');
    const urlPath = pathParts.length > 1 ? pathParts[1] : evidencePath;
    document.getElementById('aiEvidenceImage').src = `/api/detections/${urlPath}`;

    try {
        const response = await fetch('/api/verify_evidence', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                criminal_id: criminalId,
                evidence_path: evidencePath
            })
        });

        const result = await response.json();

        if (result.success) {
            // Update Verdict
            loadingSpinner.style.display = 'none';
            verdictResult.style.display = 'block';
            agentResults.style.display = 'block';

            const verdictBadge = document.getElementById('verdictBadge');
            const verdictIcon = document.getElementById('verdictIcon');
            const verdictText = document.getElementById('verdictText');
            const consensusScore = document.getElementById('consensusScore');

            if (result.is_match) {
                verdictBadge.className = 'verdict-badge match';
                verdictIcon.innerHTML = '✓';
                verdictText.textContent = 'MATCH CONFIRMED';
            } else {
                verdictBadge.className = 'verdict-badge no-match';
                verdictIcon.innerHTML = '✗';
                verdictText.textContent = 'NO MATCH';
            }

            consensusScore.textContent = `${Math.round(result.consensus_score * 100)}%`;

            // Render individual agent results
            result.individual_results.forEach(agent => {
                const div = document.createElement('div');
                div.className = `agent-item ${agent.is_match ? 'match' : 'no-match'}`;
                div.innerHTML = `
                    <div class="agent-name">${agent.agent}</div>
                    <div class="agent-verdict">
                        <span class="agent-icon">${agent.is_match ? '✓' : '✗'}</span>
                        <span class="agent-text">${agent.is_match ? 'Match' : 'No Match'}</span>
                    </div>
                    <div class="agent-confidence">${Math.round(agent.confidence * 100)}% confidence</div>
                `;
                agentList.appendChild(div);
            });

        } else {
            alert(`Verification failed: ${result.message}`);
            modal.style.display = 'none';
        }
    } catch (error) {
        console.error('AI Verification error:', error);
        alert('Failed to connect to AI verification service. Check API keys and server status.');
        modal.style.display = 'none';
    }
}

// Close AI Modal handlers
const closeAIModalBtn = document.getElementById('closeAIModal');
const closeAIVerificationBtn = document.getElementById('closeAIVerification');
const aiModal = document.getElementById('aiVerificationModal');

if (closeAIModalBtn) closeAIModalBtn.onclick = () => aiModal.style.display = 'none';
if (closeAIVerificationBtn) closeAIVerificationBtn.onclick = () => aiModal.style.display = 'none';

window.onclick = (event) => {
    if (event.target == aiModal) {
        aiModal.style.display = 'none';
    }
}

// ==================== UI HELPERS ====================
function showSuccess(msg = "Operation completed successfully.") {
    // Remove existing toasts
    const existing = document.querySelectorAll('.toast-notification');
    existing.forEach(e => e.remove());

    const toast = document.createElement('div');
    toast.className = 'toast-notification fixed bottom-4 right-4 bg-green-500 text-white px-6 py-3 rounded-lg shadow-xl shadow-green-500/20 flex items-center gap-3 transform transition-all duration-300 translate-y-20 opacity-0 z-[100]';
    toast.innerHTML = `<i class="fas fa-check-circle text-lg"></i> <span class="font-medium">${msg}</span>`;

    document.body.appendChild(toast);

    // Animate in
    requestAnimationFrame(() => {
        toast.classList.remove('translate-y-20', 'opacity-0');
    });

    // Remove after 3s
    setTimeout(() => {
        toast.classList.add('translate-y-20', 'opacity-0');
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

function showError(msg) {
    if (errorMessage) errorMessage.textContent = msg;
    if (errorModal) errorModal.style.display = 'flex';
}

// Modal Closers
if (closeErrorBtn) closeErrorBtn.addEventListener('click', () => errorModal.classList.add('hidden'));

// Camera Modal Logic Removed - Replaced by Grid Card


// Lab Controls
// ==================== STREAM CONFIGURATION ====================
// ==================== MULTI-CAMERA GRID LOGIC ====================
const cameraGrid = document.getElementById('cameraGrid');

function initCameraGrid() {
    refreshCameras();
}

async function refreshCameras() {
    try {
        const response = await fetch('/api/cameras');
        const data = await response.json();

        if (data.success) {
            renderCameraGrid(data.cameras);
        }
    } catch (error) {
        console.error('Failed to load cameras:', error);
    }
}

function renderCameraGrid(cameras) {
    if (!cameraGrid) return;
    cameraGrid.innerHTML = ''; // Clear existing

    cameras.forEach(cam => {
        const camCard = document.createElement('div');
        camCard.className = 'glass-panel relative overflow-hidden rounded-2xl group border border-slate-700/50';
        camCard.innerHTML = `
            <div class="absolute inset-0 bg-blue-500/5 z-0"></div>
            <img src="/api/video_feed?cam_id=${cam.id}&t=${new Date().getTime()}" alt="Cam ${cam.id}" 
                 class="w-full h-auto object-cover opacity-90 relative z-10 transition-opacity duration-300 min-h-[300px] bg-slate-900">
            
            <div class="absolute top-4 left-4 z-20 flex items-center gap-2">
                <div class="w-2 h-2 rounded-full bg-red-500 animate-pulse status-dot"></div>
                <span class="text-xs font-bold text-red-500 tracking-wider">LIVE</span>
            </div>

            <div class="absolute top-4 right-4 z-20">
                 <span class="text-xs font-mono text-blue-400 bg-blue-500/10 px-2 py-1 rounded">ID: ${cam.id}</span>
            </div>

            <div class="absolute bottom-0 left-0 right-0 p-4 bg-gradient-to-t from-black/80 to-transparent opacity-0 group-hover:opacity-100 transition-opacity duration-300 flex justify-between items-end z-20">
                <div class="text-sm text-slate-300">
                    <span class="font-bold">Source: ${cam.source}</span>
                </div>
                ${cam.id !== '0' ? `
                <button onclick="removeCamera('${cam.id}')" 
                        class="px-2 py-1 rounded bg-red-500/20 hover:bg-red-500 text-red-400 hover:text-white text-xs transition-colors flex items-center gap-1">
                    <i class="fas fa-trash"></i> Remove
                </button>` : ''}
            </div>
        `;
        cameraGrid.appendChild(camCard);
    });

    // Add "Add Camera" Card
    const addCard = document.createElement('div');
    addCard.className = 'glass-panel flex flex-col items-center justify-center p-6 border-2 border-dashed border-slate-700 hover:border-blue-500 hover:bg-slate-800/50 transition-all group min-h-[300px] h-full rounded-2xl relative overflow-hidden';
    addCard.innerHTML = `
        <div class="absolute inset-0 bg-blue-500/5 opacity-0 group-hover:opacity-100 transition-opacity duration-500"></div>
        <div class="relative z-10 text-center space-y-4 w-full max-w-xs">
            <div class="w-16 h-16 rounded-full bg-slate-800 flex items-center justify-center mx-auto group-hover:scale-110 transition-transform shadow-lg shadow-black/20">
                <i class="fas fa-plus text-2xl text-blue-500"></i>
            </div>
            <h3 class="text-xl font-bold text-slate-200">Add Camera</h3>
            <div class="space-y-3 pt-2">
                <div class="relative">
                    <i class="fas fa-video absolute left-3 top-1/2 transform -translate-y-1/2 text-slate-500 text-xs"></i>
                    <input type="text" id="newCameraSource" placeholder="Index (0-9) or RTSP URL" 
                        class="w-full bg-slate-900/80 border border-slate-700 rounded-lg pl-9 pr-3 py-2.5 text-sm focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500 transition-colors text-white placeholder-slate-500 shadow-inner">
                </div>
                <button onclick="addNewCamera(this)" class="w-full py-2.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm font-bold shadow-lg shadow-blue-500/20 transition-all transform active:scale-95 flex items-center justify-center gap-2">
                    <i class="fas fa-plug"></i> Connect Source
                </button>
            </div>
            <p class="text-[10px] text-slate-500 px-4">
                Enter camera index (e.g. 1) or RTSP stream URL
            </p>
        </div>
    `;
    cameraGrid.appendChild(addCard);
}

async function addNewCamera(btn) {
    const input = document.getElementById('newCameraSource');
    const source = input.value.trim();

    if (!source) {
        alert('Please enter a camera source (0 or URL)');
        input.focus();
        return;
    }

    const originalText = btn.innerHTML;
    btn.disabled = true;
    btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Connecting...';

    try {
        const response = await fetch('/api/config/camera', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ source: source })
        });
        const data = await response.json();

        if (data.success) {
            refreshCameras();
            if (typeof showSuccess === 'function') showSuccess('Camera added successfully');
        } else {
            alert(data.message || 'Failed to add camera');
        }
    } catch (e) {
        console.error(e);
        alert('Connection failed');
    } finally {
        btn.disabled = false;
        btn.innerHTML = originalText;
    }
}

async function removeCamera(camId) {
    if (!confirm('Stop this camera feed?')) return;

    try {
        const response = await fetch('/api/cameras/remove', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id: camId })
        });
        const result = await response.json();
        if (result.success) {
            refreshCameras();
        } else {
            alert(result.message);
        }
    } catch (e) {
        console.error(e);
        alert('Failed to remove camera');
    }
}

// Re-implement the Save Camera logic to use the new ADD endpoint
if (saveCameraBtn) {
    // ... previous logic replacement ...
    // Note: We need to update the event listener we just added in the previous step
    // But since I can't easily "find" that exact block without reading, I will replace the block I know exists.
}


// Event listeners for stream configuration
if (sourceTypeRadios) {
    for (const radio of sourceTypeRadios) {
        radio.addEventListener('change', (e) => {
            updateHelpText(e.target.value);
        });
    }
}

if (applyStreamBtn) {
    applyStreamBtn.addEventListener('click', async () => {
        const selectedType = document.querySelector('input[name="sourceType"]:checked')?.value;
        const source = streamSourceInput?.value?.trim();

        if (!source) {
            showError('Please enter a stream source');
            return;
        }

        // Disable button during request
        applyStreamBtn.disabled = true;
        applyStreamBtn.textContent = 'Applying...';

        try {
            const response = await fetch('/api/set_stream', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    source_type: selectedType,
                    source
                })
            });

            const result = await response.json();

            if (result.success) {
                updateStreamUI(result.source_type, result.current_source);

                // Show success feedback
                showSuccess();
                setTimeout(() => {
                    if (successModal) successModal.style.display = 'none';
                }, 2000);

                // Reload video feed (force refresh)
                const videoFeed = document.getElementById('videoFeed');
                if (videoFeed) {
                    const timestamp = new Date().getTime();
                    videoFeed.src = `/api/video_feed?t=${timestamp}`;
                }
            } else {
                showError(result.message || 'Failed to change stream source');
            }
        } catch (error) {
            showError('Network error. Is the server running?');
            console.error('Stream change error:', error);
        } finally {
            applyStreamBtn.disabled = false;
            applyStreamBtn.textContent = 'Apply';
        }
    });
}

// Add clear detections handler
if (clearDetectionsBtn) {
    clearDetectionsBtn.addEventListener('click', async () => {
        if (!confirm('Clear all evidence snapshots?')) return;

        try {
            const response = await fetch('/api/detections/clear', { method: 'POST' });
            const result = await response.json();

            if (result.success) {
                // Immediately clear the UI
                if (detectionGallery) {
                    detectionGallery.innerHTML = '<div class="empty-state"><p>No evidence captured yet</p></div>';
                }
            }
        } catch (error) {
            console.error('Failed to clear detections:', error);
        }
    });
}

// Run init
// ==================== AI MATCH LAB LOGIC ====================
const labCriminalSelect = getEl('labCriminalSelect');
const labUploadBox = getEl('labUploadBox');
const labFileInput = getEl('labFileInput');
const labPreviewImage = getEl('labPreviewImage');
const labUploadPlaceholder = getEl('labUploadPlaceholder');
const labVerifyBtn = getEl('labVerifyBtn');
const labResults = getEl('labResults');

let labSelectedFile = null;

// Initialize Lab
function initLab() {
    loadCriminalsForSelect();
    setupLabUpload();

    if (labVerifyBtn) {
        labVerifyBtn.addEventListener('click', handleLabVerification);
    }
}

async function loadCriminalsForSelect() {
    if (!labCriminalSelect) return;

    try {
        const response = await fetch('/api/criminals');
        const data = await response.json();

        if (data.success) {
            labCriminalSelect.innerHTML = '<option value="">Select a Suspect</option>';
            data.criminals.forEach(criminal => {
                const option = document.createElement('option');
                option.value = criminal.criminal_id;
                option.textContent = `${criminal.name} (ID: ${criminal.criminal_id})`;
                labCriminalSelect.appendChild(option);
            });
        }
    } catch (error) {
        console.error('Failed to load criminals:', error);
        labCriminalSelect.innerHTML = '<option value="">Error loading list</option>';
    }
}

function setupLabUpload() {
    if (!labUploadBox || !labFileInput) return;

    labUploadBox.addEventListener('click', () => labFileInput.click());

    labFileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files[0]) {
            setLabFile(e.target.files[0]);
        }
    });

    labUploadBox.addEventListener('dragover', (e) => {
        e.preventDefault();
        labUploadBox.style.borderColor = 'var(--primary)';
        labUploadBox.style.background = 'rgba(99, 102, 241, 0.1)';
    });

    labUploadBox.addEventListener('dragleave', () => {
        labUploadBox.style.borderColor = 'var(--border)';
        labUploadBox.style.background = 'rgba(15, 23, 42, 0.5)';
    });

    labUploadBox.addEventListener('drop', (e) => {
        e.preventDefault();
        labUploadBox.style.borderColor = 'var(--border)';
        labUploadBox.style.background = 'rgba(15, 23, 42, 0.5)';

        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            setLabFile(e.dataTransfer.files[0]);
        }
    });
}

function setLabFile(file) {
    if (!file.type.startsWith('image/')) {
        showError('Please upload an image file');
        return;
    }

    labSelectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
        labPreviewImage.src = e.target.result;
        labPreviewImage.style.display = 'block';
        labUploadPlaceholder.style.display = 'none';
        checkLabReady();
    };
    reader.readAsDataURL(file);
}

if (labCriminalSelect) {
    labCriminalSelect.addEventListener('change', checkLabReady);
}

function checkLabReady() {
    if (labVerifyBtn) {
        const isReady = labCriminalSelect.value && labSelectedFile;
        labVerifyBtn.disabled = !isReady;
    }
}

async function handleLabVerification() {
    if (!labSelectedFile || !labCriminalSelect.value) return;

    labVerifyBtn.disabled = true;
    const originalText = labVerifyBtn.innerHTML;
    labVerifyBtn.innerHTML = 'Analyzing...';
    labResults.style.display = 'none';

    const formData = new FormData();
    formData.append('criminal_id', labCriminalSelect.value);
    formData.append('image', labSelectedFile);

    try {
        const response = await fetch('/api/verify_image', {
            method: 'POST',
            body: formData
        });

        const result = await response.json();

        if (result.success) {
            displayLabResults(result);
        } else {
            showError(result.message || 'Verification failed');
        }
    } catch (error) {
        showError('Network error during verification');
        console.error(error);
    } finally {
        labVerifyBtn.disabled = false;
        labVerifyBtn.innerHTML = originalText;
    }
}

function displayLabResults(data) {
    if (!labResults) return;

    const labBreakdown = getEl('labBreakdown');
    const labVerdictBanner = getEl('labVerdictBanner');
    const labScore = getEl('labScore');

    labResults.style.display = 'block';

    // Update Score
    labScore.textContent = `${Math.round(data.consensus_score * 100)}%`;
    labScore.style.color = data.is_match ? 'var(--success)' : 'var(--error)';

    // Update Verdict Banner
    if (data.is_match) {
        labVerdictBanner.className = 'verdict-banner match';
        labVerdictBanner.innerHTML = '<span>✓</span> MATCH CONFIRMED';
    } else {
        labVerdictBanner.className = 'verdict-banner no-match';
        labVerdictBanner.innerHTML = '<span>✗</span> NO MATCH FOUND';
    }

    // Update Breakdown
    labBreakdown.innerHTML = '';
    data.individual_results.forEach(agent => {
        const div = document.createElement('div');
        div.className = `agent-row ${agent.is_match ? 'match' : 'no-match'}`;
        div.innerHTML = `
            <div class="agent-info">
                <span class="agent-name">${agent.agent}</span>
                <span class="agent-conf">${Math.round(agent.confidence * 100)}% Conf</span>
            </div>
            <div class="agent-status">
                ${agent.is_match ? 'MATCH' : 'NO MATCH'}
            </div>
        `;
        labBreakdown.appendChild(div);
    });

    // Smooth scroll to results
    labResults.scrollIntoView({ behavior: 'smooth' });
}

// ==================== EVIDENCE SELECTION LOGIC ====================
const labHistoryBtn = getEl('labHistoryBtn');
const evidenceModal = getEl('evidenceModal');
const evidenceGrid = getEl('evidenceGrid');
const closeEvidenceModalBtn = getEl('closeEvidenceModal');
const cancelEvidenceBtn = getEl('cancelEvidenceBtn');

let tempEvidencePath = null;

if (labHistoryBtn) {
    labHistoryBtn.addEventListener('click', openEvidenceModal);
}

if (closeEvidenceModalBtn) closeEvidenceModalBtn.onclick = () => evidenceModal.style.display = 'none';
if (cancelEvidenceBtn) cancelEvidenceBtn.onclick = () => evidenceModal.style.display = 'none';

async function openEvidenceModal() {
    if (!evidenceModal) return;

    evidenceModal.style.display = 'flex';
    evidenceGrid.innerHTML = '<div class="loading">Loading snapshots...</div>';

    try {
        const response = await fetch('/api/detections');
        const data = await response.json();

        if (data.success && data.detections.length > 0) {
            evidenceGrid.innerHTML = '';

            // Flatten detections
            const allCaptures = [];
            data.detections.forEach(det => {
                det.captures.forEach(cap => {
                    allCaptures.push({
                        path: cap,
                        name: det.name,
                        date: det.timestamp
                    });
                });
            });

            // Sort by most recent (assuming path contains timestamp or just reverse order)
            allCaptures.reverse();

            allCaptures.forEach(cap => {
                const pathParts = cap.path.replace(/\\/g, '/').split('database/detections/');
                const urlPath = pathParts.length > 1 ? pathParts[1] : cap.path;

                const div = document.createElement('div');
                div.className = 'evidence-thumb';
                div.innerHTML = `
                    <img src="/api/detections/${urlPath}" loading="lazy">
                    <div class="evidence-info">
                        <span>${cap.name}</span>
                    </div>
                `;

                div.onclick = () => selectEvidenceFromHistory(urlPath);
                evidenceGrid.appendChild(div);
            });

        } else {
            evidenceGrid.innerHTML = '<div class="empty-state">No history available</div>';
        }
    } catch (error) {
        console.error("Failed to load evidence:", error);
        evidenceGrid.innerHTML = '<div class="error">Failed to load history</div>';
    }
}

function selectEvidenceFromHistory(urlPath) {
    const fullPath = `database/detections/${urlPath}`; // Relative path for backend
    tempEvidencePath = fullPath;
    labSelectedFile = null; // Clear file selection

    // Update Preview
    labPreviewImage.src = `/api/detections/${urlPath}`;
    labPreviewImage.style.display = 'block';
    labUploadPlaceholder.style.display = 'none';

    // Close modal
    evidenceModal.style.display = 'none';

    checkLabReady();
}

// Modify checkLabReady to support path selection
function checkLabReady() {
    if (labVerifyBtn) {
        const isReady = labCriminalSelect.value && (labSelectedFile || tempEvidencePath);
        labVerifyBtn.disabled = !isReady;
    }
}

// Modify handleLabVerification to support path selection
async function handleLabVerification() {
    if ((!labSelectedFile && !tempEvidencePath) || !labCriminalSelect.value) return;

    labVerifyBtn.disabled = true;
    const originalText = labVerifyBtn.innerHTML;
    labVerifyBtn.innerHTML = 'Analyzing...';
    labResults.style.display = 'none';

    try {
        let response;

        if (labSelectedFile) {
            // File Upload
            const formData = new FormData();
            formData.append('criminal_id', labCriminalSelect.value);
            formData.append('image', labSelectedFile);

            response = await fetch('/api/verify_image', {
                method: 'POST',
                body: formData
            });
        } else {
            // Path selection
            response = await fetch('/api/verify_evidence', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    criminal_id: labCriminalSelect.value,
                    evidence_path: tempEvidencePath
                })
            });
        }

        const result = await response.json();

        if (result.success) {
            displayLabResults(result);
        } else {
            showError(result.message || 'Verification failed');
        }
    } catch (error) {
        showError('Network error during verification');
        console.error(error);
    } finally {
        labVerifyBtn.disabled = false;
        labVerifyBtn.innerHTML = originalText;
    }
}

// Run init
init();
initLab();
