// static/js/script.js - Kịch bản điều khiển giao diện Giám Sát Mũ Bảo Hiểm

let currentImageUrl = "";
let stream = null;
let capturedFile = null;
let reportItems = JSON.parse(localStorage.getItem('trafficViolationReport')) || [];

// ==========================================
// ĐIỀU KHIỂN SLIDER & THANH CÔNG CỤ
// ==========================================
function updateRangeLabel(labelId, val) {
    const el = document.getElementById(labelId);
    if (el) el.innerText = val;
}

// Lắng nghe sự kiện chọn file ảnh
const imageInputElement = document.getElementById('imageInput');
if (imageInputElement) {
    imageInputElement.addEventListener('change', function() {
        capturedFile = null;
        if (this.files.length > 0) {
            analyzeImage();
        }
    });
}

// ==========================================
// CAMERA STREAMING & CHỤP KHUNG HÌNH
// ==========================================
async function startCamera() {
    const cameraContainer = document.getElementById('cameraContainer');
    const video = document.getElementById('videoElement');

    try {
        stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } }
        });
        video.srcObject = stream;
        cameraContainer.classList.remove('hidden');
        cameraContainer.scrollIntoView({ behavior: 'smooth', block: 'center' });
    } catch (err) {
        console.error("Lỗi mở camera:", err);
        alert("Không thể khởi động Camera. Hãy đảm bảo bạn đã cấp quyền truy cập webcam trong trình duyệt.");
    }
}

function stopCamera() {
    const cameraContainer = document.getElementById('cameraContainer');
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
    }
    cameraContainer.classList.add('hidden');
}

function capturePhoto() {
    const video = document.getElementById('videoElement');
    const canvas = document.getElementById('canvasElement');
    canvas.width = video.videoWidth || 1280;
    canvas.height = video.videoHeight || 720;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(function(blob) {
        capturedFile = new File([blob], "camera_traffic_frame.jpg", { type: "image/jpeg" });
        stopCamera();
        analyzeImage();
    }, 'image/jpeg', 0.92);
}

// ==========================================
// TAB 1: PHÂN TÍCH ẢNH (POST /analyze)
// ==========================================
async function analyzeImage() {
    const fileInput = document.getElementById('imageInput');
    const loadingDiv = document.getElementById('loading');
    const statsSection = document.getElementById('statsSection');
    const resultsSection = document.getElementById('resultsSection');

    let fileToUpload = null;
    if (capturedFile) {
        fileToUpload = capturedFile;
    } else if (fileInput.files.length > 0) {
        fileToUpload = fileInput.files[0];
    }

    if (!fileToUpload) {
        alert("Vui lòng tải ảnh lên hoặc chụp từ camera!");
        return;
    }

    const modelType = document.getElementById('modelSelect').value;
    const selectedLang = document.getElementById('outputLanguage').value;
    const conf = document.getElementById('confRange').value;
    const iou = document.getElementById('iouRange').value;
    const useSahi = document.getElementById('checkSahi').checked;
    const useOcr = document.getElementById('checkOcr').checked;

    const formData = new FormData();
    formData.append('file', fileToUpload);
    formData.append('model', modelType);
    formData.append('conf', conf);
    formData.append('iou', iou);
    formData.append('sahi', useSahi ? 'true' : 'false');
    formData.append('ocr', useOcr ? 'true' : 'false');
    formData.append('language', selectedLang);
    formData.append('mode', 'scan');

    loadingDiv.classList.remove('hidden');
    statsSection.classList.add('hidden');
    resultsSection.classList.add('hidden');
    loadingDiv.scrollIntoView({ behavior: 'smooth', block: 'center' });

    try {
        const response = await fetch('/analyze', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();
        loadingDiv.classList.add('hidden');

        if (data.success) {
            // Cập nhật số liệu thống kê
            const stats = data.statistics;
            document.getElementById('statHelmet').innerText = stats.helmet_count;
            document.getElementById('statNoHelmet').innerText = stats.nohelmet_count;
            document.getElementById('statRate').innerText = `${stats.violation_rate}%`;
            document.getElementById('statSpeed').innerText = `${stats.latency_ms} ms (${stats.estimated_fps} FPS)`;
            statsSection.classList.remove('hidden');

            // Cập nhật ảnh kết quả Bounding Box
            const imgEl = document.getElementById('annotatedImage');
            imgEl.src = data.annotated_image_url;
            const downloadLink = document.getElementById('downloadAnnotatedLink');
            downloadLink.href = data.annotated_image_url;

            // Render danh sách vi phạm / phát hiện
            renderDetectionsList(data.detections);

            resultsSection.classList.remove('hidden');
            resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

            capturedFile = null;
            fileInput.value = "";
        } else {
            alert("Lỗi phân tích từ máy chủ: " + (data.error || "Không rõ nguyên nhân"));
        }
    } catch (err) {
        console.error("Lỗi:", err);
        loadingDiv.classList.add('hidden');
        alert("Không thể kết nối đến máy chủ. Hãy kiểm tra kết nối mạng hoặc server Flask!");
    }
}

function renderDetectionsList(detections) {
    const listContainer = document.getElementById('detectionsList');
    listContainer.innerHTML = '';

    if (!detections || detections.length === 0) {
        listContainer.innerHTML = '<p style="color: #94a3b8; text-align: center; padding: 20px;">Không tìm thấy người điều khiển xe nào trong khung hình.</p>';
        return;
    }

    detections.forEach(item => {
        const isViolation = (item.class_name === 'nohelmet');
        const card = document.createElement('div');
        card.className = `violation-entry-card ${isViolation ? '' : 'safe'}`;

        const report = item.violation_report || {};
        const tagsHtml = (report.tags && report.tags.length > 0)
            ? `<div class="tags-row">${report.tags.map(t => `<span class="smart-tag">${t}</span>`).join('')}</div>`
            : '';

        const badgeClass = isViolation ? 'violation' : 'safe';
        const badgeText = isViolation ? '🔴 KHÔNG MŨ BẢO HIỂM' : '🟢 ĐÃ ĐỘI MŨ';
        const plateHtml = isViolation
            ? `<span class="plate-badge">BS: ${item.license_plate || 'Không đọc được'}</span>`
            : '';

        // Nút thêm vào báo cáo và xóa ảnh bằng chứng chỉ áp dụng cho người vi phạm
        const addBtnHtml = isViolation
            ? `<div style="display: flex; gap: 8px; flex-wrap: wrap; margin-top: 8px;">
                <button onclick='addToReportFromData(${JSON.stringify(item).replace(/'/g, "&#39;")})' class="btn-trigger btn-secondary" style="padding: 4px 10px; font-size: 0.78rem;">➕ Thêm vào báo cáo</button>
                <button onclick="deleteEvidenceFromCard('${item.image_url}', this)" class="btn-trigger btn-danger" style="padding: 4px 10px; font-size: 0.78rem;">🗑️ Xóa ảnh</button>
               </div>`
            : '';

        card.innerHTML = `
            <img src="${item.image_url}" class="entry-thumb" alt="Crop">
            <div class="entry-body">
                <div class="entry-title-row">
                    <span class="entry-badge ${badgeClass}">${badgeText} (${(item.confidence * 100).toFixed(1)}%)</span>
                    ${plateHtml}
                </div>
                <div class="entry-desc">${report.violation_summary || ''}</div>
                <div class="entry-legal">${report.legal_note || ''}</div>
                ${tagsHtml}
                ${addBtnHtml}
            </div>
        `;
        listContainer.appendChild(card);
    });
}

// ==========================================
// TAB 2: PHÂN TÍCH VIDEO (POST /analyze_video)
// ==========================================
async function analyzeVideo(inputElement) {
    if (!inputElement.files || inputElement.files.length === 0) return;

    const file = inputElement.files[0];
    const loadingDiv = document.getElementById('videoLoading');
    const progressBar = document.getElementById('videoProgressBar');
    const resultArea = document.getElementById('videoResultArea');

    const modelType = document.getElementById('modelSelect').value;
    const selectedLang = document.getElementById('outputLanguage').value;
    const conf = document.getElementById('confRange').value;
    const iou = document.getElementById('iouRange').value;
    const useOcr = document.getElementById('checkOcr').checked;

    const formData = new FormData();
    formData.append('file', file);
    formData.append('model', modelType);
    formData.append('conf', conf);
    formData.append('iou', iou);
    formData.append('ocr', useOcr ? 'true' : 'false');
    formData.append('language', selectedLang);

    loadingDiv.classList.remove('hidden');
    resultArea.classList.add('hidden');
    progressBar.style.width = '10%';

    // Giả lập tiến độ thanh progress
    let progress = 10;
    const timer = setInterval(() => {
        if (progress < 90) {
            progress += 5;
            progressBar.style.width = `${progress}%`;
        }
    }, 1500);

    try {
        const response = await fetch('/analyze_video', {
            method: 'POST',
            body: formData
        });

        clearInterval(timer);
        progressBar.style.width = '100%';

        const data = await response.json();
        loadingDiv.classList.add('hidden');

        if (data.success) {
            const vData = data.data;

            // Cập nhật thống kê Video
            document.getElementById('vidStatHelmet').innerText = vData.unique_helmets;
            document.getElementById('vidStatViolation').innerText = vData.unique_violations;
            document.getElementById('vidStatRate').innerText = `${vData.violation_rate}%`;
            document.getElementById('vidStatFPS').innerText = `${vData.average_fps} FPS`;

            // Tải video vào trình phát
            const videoPlayer = document.getElementById('annotatedVideoPlayer');
            videoPlayer.src = vData.output_video_url;
            videoPlayer.load();

            document.getElementById('downloadVideoBtn').href = vData.output_video_url;

            // Render gallery các Track ID vi phạm
            renderVideoTracksGallery(vData.violations);

            resultArea.classList.remove('hidden');
            resultArea.scrollIntoView({ behavior: 'smooth', block: 'start' });
            inputElement.value = "";
        } else {
            alert("Lỗi xử lý video: " + (data.error || "Không xác định"));
        }
    } catch (err) {
        clearInterval(timer);
        console.error("Lỗi:", err);
        loadingDiv.classList.add('hidden');
        alert("Lỗi kết nối máy chủ trong khi tải hoặc xử lý video.");
    }
}

function renderVideoTracksGallery(violations) {
    const gallery = document.getElementById('videoTracksGallery');
    gallery.innerHTML = '';

    if (!violations || violations.length === 0) {
        gallery.innerHTML = '<p style="color: #94a3b8; grid-column: 1/-1; text-align: center; padding: 25px;">Không phát hiện đối tượng nào vi phạm không đội mũ trong video này.</p>';
        return;
    }

    violations.forEach(v => {
        const card = document.createElement('div');
        card.className = 'violation-entry-card';

        const report = v.violation_report || {};
        const tagsHtml = (report.tags && report.tags.length > 0)
            ? `<div class="tags-row">${report.tags.map(t => `<span class="smart-tag">${t}</span>`).join('')}</div>`
            : '';

        card.innerHTML = `
            <img src="${v.evidence_image_url}" class="entry-thumb" alt="Track Crop">
            <div class="entry-body">
                <div class="entry-title-row">
                    <span class="entry-badge violation">Track #${v.track_id} (${v.timestamp})</span>
                    <span class="plate-badge">BS: ${v.license_plate}</span>
                </div>
                <div class="entry-desc">${report.violation_summary || 'Phát hiện không đội mũ'}</div>
                <div class="entry-legal">${report.legal_note || ''}</div>
                ${tagsHtml}
                <div style="display: flex; gap: 8px; flex-wrap: wrap; margin-top: 8px;">
                    <button onclick='addToReportFromVideoTrack(${JSON.stringify(v).replace(/'/g, "&#39;")})' class="btn-trigger btn-secondary" style="padding: 4px 10px; font-size: 0.78rem;">➕ Thêm vào báo cáo</button>
                    <button onclick="deleteEvidenceFromCard('${v.evidence_image_url}', this)" class="btn-trigger btn-danger" style="padding: 4px 10px; font-size: 0.78rem;">🗑️ Xóa ảnh</button>
                </div>
            </div>
        `;
        gallery.appendChild(card);
    });
}

// ==========================================
// TAB 3: BÁO CÁO VI PHẠM (REPORT / DOCKET)
// ==========================================
function addToReportFromData(item) {
    const report = item.violation_report || {};
    const newItem = {
        id: Date.now() + Math.floor(Math.random() * 10000),
        caseId: item.id || `VP-${Date.now().toString().slice(-4)}`,
        imageUrl: item.image_url,
        plate: item.license_plate || "Chưa xác định",
        behavior: report.traffic_behavior || "Không đội mũ bảo hiểm khi điều khiển mô tô, xe máy",
        summary: report.violation_summary || "Phát hiện đối tượng vi phạm qua camera giám sát.",
        fine: report.legal_note || "Phạt 400.000đ - 600.000đ theo NĐ 100/2019/NĐ-CP",
        tags: report.tags || []
    };

    reportItems.push(newItem);
    localStorage.setItem('trafficViolationReport', JSON.stringify(reportItems));
    renderReport();
    alert(`✅ Đã thêm trường hợp [${newItem.caseId}] vào Báo cáo vi phạm!`);
}

function addToReportFromVideoTrack(v) {
    const report = v.violation_report || {};
    const newItem = {
        id: Date.now() + Math.floor(Math.random() * 10000),
        caseId: v.case_id || `VID-T${v.track_id}`,
        imageUrl: v.evidence_image_url,
        plate: v.license_plate || "Chưa xác định",
        behavior: report.traffic_behavior || "Không đội mũ bảo hiểm khi tham gia giao thông",
        summary: `Thời điểm: ${v.timestamp}. ${report.violation_summary || ''}`,
        fine: report.legal_note || "Phạt tiền 400.000đ - 600.000đ",
        tags: report.tags || []
    };

    reportItems.push(newItem);
    localStorage.setItem('trafficViolationReport', JSON.stringify(reportItems));
    renderReport();
    alert(`✅ Đã thêm video track [${newItem.caseId}] vào Báo cáo vi phạm!`);
}

function renderReport() {
    const listContainer = document.getElementById('menuList');
    if (!listContainer) return;
    listContainer.innerHTML = '';

    if (reportItems.length === 0) {
        listContainer.innerHTML = '<p class="empty-menu-msg" style="text-align: center; color: #6b7280; padding: 40px;" data-i18n="empty-report">Chưa có trường hợp vi phạm nào được thêm vào báo cáo. Hãy chọn "Thêm vào báo cáo" từ các tab phân tích ảnh hoặc video!</p>';
        return;
    }

    reportItems.forEach(item => {
        const itemDiv = document.createElement('div');
        itemDiv.className = 'menu-item';

        const tagsHtml = (item.tags && item.tags.length > 0)
            ? `<div class="tags-row" style="margin-bottom: 8px;">${item.tags.map(t => `<span class="smart-tag" style="border-color:#ef4444; color:#ef4444;">${t}</span>`).join('')}</div>`
            : '';

        itemDiv.innerHTML = `
            <img src="${item.imageUrl}" alt="${item.caseId}" class="menu-item-img">
            <div class="menu-item-info">
                <div class="menu-item-header">
                    <h4 class="menu-item-name" contenteditable="true" onblur="updateReportItem(${item.id}, 'caseId', this.innerText)" title="Click để chỉnh sửa">${item.caseId} - ${item.behavior}</h4>
                    <span class="menu-item-price" contenteditable="true" onblur="updateReportItem(${item.id}, 'plate', this.innerText)" title="Click để chỉnh sửa biển số">BS: ${item.plate}</span>
                </div>
                ${tagsHtml}
                <p class="menu-item-desc" contenteditable="true" onblur="updateReportItem(${item.id}, 'summary', this.innerText)" title="Click để chỉnh sửa">${item.summary}</p>
                <p class="menu-item-nutri" contenteditable="true" onblur="updateReportItem(${item.id}, 'fine', this.innerText)" title="Click để chỉnh sửa">Căn cứ xử lý: ${item.fine}</p>
            </div>
            <button onclick="removeFromReport(${item.id})" class="remove-btn">✖ Xóa vụ này</button>
        `;
        listContainer.appendChild(itemDiv);
    });
}

function removeFromReport(id) {
    reportItems = reportItems.filter(item => item.id !== id);
    localStorage.setItem('trafficViolationReport', JSON.stringify(reportItems));
    renderReport();
}

function clearReport() {
    if (confirm("Bạn có chắc chắn muốn xóa tất cả các trường hợp vi phạm trong báo cáo này?")) {
        reportItems = [];
        localStorage.removeItem('trafficViolationReport');
        renderReport();
    }
}

function updateReportItem(id, field, newValue) {
    const idx = reportItems.findIndex(item => item.id === id);
    if (idx > -1) {
        reportItems[idx][field] = newValue.trim();
        localStorage.setItem('trafficViolationReport', JSON.stringify(reportItems));
    }
}

function exportToPDF() {
    if (reportItems.length === 0) {
        alert("Báo cáo vi phạm đang trống. Vui lòng thêm ít nhất một trường hợp vi phạm trước khi xuất PDF!");
        return;
    }
    window.print();
}

function changeTheme() {
    const selectBox = document.getElementById('menuTheme');
    const pdfArea = document.getElementById('pdfArea');
    const selected = selectBox.value;

    pdfArea.className = 'pdf-container';
    if (selected === 'dark') {
        pdfArea.classList.add('theme-08');
    }
}

function limitTitleLength(event) {
    if (event.key === 'Enter') {
        event.preventDefault();
        return;
    }
    const allowedKeys = ['Backspace', 'Delete', 'ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'];
    if (event.target.innerText.length >= 60 && !allowedKeys.includes(event.key)) {
        event.preventDefault();
    }
}

// ==========================================
// CHUYỂN TAB VÀ ĐA NGÔN NGỮ
// ==========================================
function switchTab(tabId) {
    document.querySelectorAll('.tab-content').forEach(tab => tab.classList.add('hidden'));
    document.querySelectorAll('.nav-btn').forEach(btn => btn.classList.remove('active'));

    const targetTab = document.getElementById(tabId);
    if (targetTab) targetTab.classList.remove('hidden');

    const targetBtn = document.getElementById('btn-' + tabId);
    if (targetBtn) targetBtn.classList.add('active');

    window.scrollTo({ top: 0, behavior: 'smooth' });
}

function updateUILanguage() {
    const selectedLang = document.getElementById('outputLanguage').value;
    localStorage.setItem('traffic_app_lang', selectedLang);

    if (typeof uiTranslations !== 'undefined' && uiTranslations[selectedLang]) {
        const dict = uiTranslations[selectedLang];
        document.querySelectorAll('[data-i18n]').forEach(el => {
            const key = el.getAttribute('data-i18n');
            if (dict[key]) {
                if (el.tagName === 'TITLE') {
                    document.title = dict[key];
                } else {
                    el.innerHTML = dict[key];
                }
            }
        });
    }
}

// Khởi chạy khi DOM sẵn sàng
document.addEventListener('DOMContentLoaded', () => {
    // Nạp ngày tháng hiện tại cho báo cáo
    const reportDateEl = document.getElementById('reportDate');
    if (reportDateEl) {
        const today = new Date();
        reportDateEl.innerHTML = `<strong>Thời điểm lập hồ sơ:</strong> ${today.toLocaleDateString('vi-VN')} ${today.toLocaleTimeString('vi-VN')}`;
    }

    // Nạp ngôn ngữ lưu trong máy
    const savedLang = localStorage.getItem('traffic_app_lang');
    if (savedLang && document.getElementById('outputLanguage')) {
        document.getElementById('outputLanguage').value = savedLang;
    }

    document.getElementById('outputLanguage').addEventListener('change', updateUILanguage);
    updateUILanguage();
    renderReport();
});

// ==========================================
// QUẢN LÝ & XÓA ẢNH BẰNG CHỨNG (VIOLATIONS)
// ==========================================
function syncReportAfterEvidenceDelete(deletedUrlOrFilename) {
    const targetName = deletedUrlOrFilename.split('/').pop();
    const beforeLen = reportItems.length;
    reportItems = reportItems.filter(item => {
        const itemName = (item.imageUrl || '').split('/').pop();
        return itemName !== targetName;
    });
    if (reportItems.length !== beforeLen) {
        localStorage.setItem('trafficViolationReport', JSON.stringify(reportItems));
        renderReport();
    }
}

async function deleteEvidenceFromCard(imageUrl, btnElement) {
    if (!confirm("Bạn có chắc chắn muốn xóa ảnh bằng chứng này khỏi hệ thống?")) return;

    try {
        const response = await fetch('/api/evidences/delete', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image_url: imageUrl })
        });
        const data = await response.json();

        if (data.success) {
            const card = btnElement.closest('.violation-entry-card');
            if (card) card.remove();
            syncReportAfterEvidenceDelete(imageUrl);
        } else {
            alert("Không thể xóa ảnh: " + (data.error || "Lỗi không xác định"));
        }
    } catch (err) {
        console.error("Lỗi xóa ảnh bằng chứng:", err);
        alert("Lỗi kết nối máy chủ khi xóa ảnh bằng chứng.");
    }
}

function openEvidenceModal() {
    const modal = document.getElementById('evidenceModal');
    if (modal) {
        modal.classList.remove('hidden');
        loadEvidences();
    }
}

function closeEvidenceModal() {
    const modal = document.getElementById('evidenceModal');
    if (modal) modal.classList.add('hidden');
}

async function loadEvidences() {
    const grid = document.getElementById('evidenceGrid');
    const countLabel = document.getElementById('evidenceCountLabel');
    if (!grid) return;

    grid.innerHTML = '<p style="grid-column: 1/-1; text-align: center; color: #94a3b8;">Đang tải danh sách ảnh bằng chứng...</p>';

    try {
        const response = await fetch('/api/evidences');
        const data = await response.json();

        if (!data.success) {
            grid.innerHTML = `<p style="grid-column: 1/-1; text-align: center; color: #ff334b;">${data.error}</p>`;
            return;
        }

        if (countLabel) {
            countLabel.innerText = `Tổng số: ${data.total} ảnh bằng chứng đang lưu`;
        }

        if (!data.evidences || data.evidences.length === 0) {
            grid.innerHTML = '<p style="grid-column: 1/-1; text-align: center; color: #94a3b8; padding: 30px;">Thư mục bằng chứng (violations/) hiện đang trống.</p>';
            return;
        }

        grid.innerHTML = '';
        data.evidences.forEach(item => {
            const card = document.createElement('div');
            card.className = 'evidence-item-card';
            card.innerHTML = `
                <img src="${item.url}" alt="${item.filename}" loading="lazy">
                <div class="evidence-item-meta">
                    <div class="evidence-item-name" title="${item.filename}">${item.filename}</div>
                    <div>🕒 ${item.created_at} • ${item.size_kb} KB</div>
                    <button onclick="deleteEvidenceByName('${item.filename}')" class="btn-trigger btn-danger" style="padding: 5px 10px; font-size: 0.78rem; margin-top: 6px; justify-content: center;">
                        🗑️ Xóa ảnh này
                    </button>
                </div>
            `;
            grid.appendChild(card);
        });
    } catch (err) {
        console.error("Lỗi tải danh sách bằng chứng:", err);
        grid.innerHTML = '<p style="grid-column: 1/-1; text-align: center; color: #ff334b;">Không thể tải danh sách ảnh từ máy chủ.</p>';
    }
}

async function deleteEvidenceByName(filename) {
    if (!confirm(`Xác nhận xóa vĩnh viễn ảnh "${filename}"?`)) return;

    try {
        const response = await fetch('/api/evidences/delete', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filename })
        });
        const data = await response.json();

        if (data.success) {
            syncReportAfterEvidenceDelete(filename);
            loadEvidences();
        } else {
            alert("Lỗi xóa ảnh: " + (data.error || "Không rõ nguyên nhân"));
        }
    } catch (err) {
        console.error("Lỗi:", err);
        alert("Lỗi kết nối máy chủ.");
    }
}

async function clearAllEvidences() {
    if (!confirm("⚠️ Bạn có chắc chắn muốn XÓA TẤT CẢ ảnh bằng chứng trong thư mục violations/? (File CSV lịch sử vẫn được giữ lại)")) return;

    try {
        const response = await fetch('/api/evidences/clear', { method: 'POST' });
        const data = await response.json();

        if (data.success) {
            reportItems = [];
            localStorage.removeItem('trafficViolationReport');
            renderReport();
            loadEvidences();
            alert(`✅ Đã xóa thành công ${data.deleted_count} ảnh bằng chứng!`);
        } else {
            alert("Lỗi khi xóa: " + (data.error || "Không xác định"));
        }
    } catch (err) {
        console.error("Lỗi:", err);
        alert("Lỗi kết nối máy chủ.");
    }
}
