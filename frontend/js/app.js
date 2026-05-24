const API_BASE = '/api';

let selectedFiles = [];
let currentSessionId = null;
let statusInterval = null;
let animationFrames = [];
let animationIndex = 0;
let animationInterval = null;
let renderDebounceTimer = null;

let materialParams = {
    ao_strength: 0.0,
    metallic: null,
    roughness: null
};

const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const previewGrid = document.getElementById('previewGrid');
const uploadBtn = document.getElementById('uploadBtn');
const trainingCard = document.getElementById('trainingCard');
const trainBtn = document.getElementById('trainBtn');
const epochsInput = document.getElementById('epochsInput');
const progressContainer = document.getElementById('progressContainer');
const progressFill = document.getElementById('progressFill');
const progressText = document.getElementById('progressText');
const lossText = document.getElementById('lossText');
const viewerPlaceholder = document.getElementById('viewerPlaceholder');
const renderedImage = document.getElementById('renderedImage');
const playerCanvas = document.getElementById('playerCanvas');
const viewerControls = document.getElementById('viewerControls');
const sessionInfo = document.getElementById('sessionInfo');
const thetaSlider = document.getElementById('thetaSlider');
const phiSlider = document.getElementById('phiSlider');
const radiusSlider = document.getElementById('radiusSlider');
const playBtn = document.getElementById('playBtn');
const renderBtn = document.getElementById('renderBtn');
const loadingOverlay = document.getElementById('loadingOverlay');

const materialCard = document.getElementById('materialCard');
const aoSlider = document.getElementById('aoSlider');
const metallicSlider = document.getElementById('metallicSlider');
const roughnessSlider = document.getElementById('roughnessSlider');
const aoValue = document.getElementById('aoValue');
const metallicValue = document.getElementById('metallicValue');
const roughnessValue = document.getElementById('roughnessValue');
const presetBtns = document.querySelectorAll('.preset-btn');

uploadArea.addEventListener('click', () => fileInput.click());

uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    handleFiles(e.dataTransfer.files);
});

fileInput.addEventListener('change', (e) => {
    handleFiles(e.target.files);
});

function handleFiles(files) {
    const imageFiles = Array.from(files).filter(f => f.type.startsWith('image/'));
    selectedFiles = [...selectedFiles, ...imageFiles];
    updatePreview();
}

function updatePreview() {
    previewGrid.innerHTML = '';
    selectedFiles.forEach((file, index) => {
        const reader = new FileReader();
        reader.onload = (e) => {
            const div = document.createElement('div');
            div.className = 'preview-item';
            div.innerHTML = `
                <img src="${e.target.result}" alt="Preview">
                <button class="remove-btn" onclick="removeFile(${index})">×</button>
            `;
            previewGrid.appendChild(div);
        };
        reader.readAsDataURL(file);
    });
    
    uploadBtn.disabled = selectedFiles.length === 0;
}

function removeFile(index) {
    selectedFiles.splice(index, 1);
    updatePreview();
}

uploadBtn.addEventListener('click', async () => {
    const formData = new FormData();
    selectedFiles.forEach(file => {
        formData.append('images', file);
    });
    
    uploadBtn.disabled = true;
    uploadBtn.textContent = '上传中...';
    
    try {
        const response = await fetch(`${API_BASE}/upload`, {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (response.ok) {
            currentSessionId = data.session_id;
            trainingCard.style.display = 'block';
            updateSessionInfo('ready', data.images_uploaded);
            uploadBtn.textContent = '上传成功 ✓';
        } else {
            alert('上传失败: ' + data.error);
            uploadBtn.disabled = false;
            uploadBtn.textContent = '开始上传';
        }
    } catch (error) {
        alert('上传错误: ' + error.message);
        uploadBtn.disabled = false;
        uploadBtn.textContent = '开始上传';
    }
});

trainBtn.addEventListener('click', async () => {
    if (!currentSessionId) return;
    
    trainBtn.disabled = true;
    trainBtn.textContent = '启动训练...';
    progressContainer.style.display = 'block';
    
    try {
        const response = await fetch(`${API_BASE}/train/${currentSessionId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ epochs: parseInt(epochsInput.value) })
        });
        
        const data = await response.json();
        
        if (response.ok) {
            updateSessionInfo('training');
            startStatusPolling();
        } else {
            alert('训练启动失败: ' + data.error);
            trainBtn.disabled = false;
            trainBtn.textContent = '开始训练';
        }
    } catch (error) {
        alert('错误: ' + error.message);
        trainBtn.disabled = false;
        trainBtn.textContent = '开始训练';
    }
});

function startStatusPolling() {
    statusInterval = setInterval(async () => {
        try {
            const response = await fetch(`${API_BASE}/status/${currentSessionId}`);
            const data = await response.json();
            
            if (response.ok) {
                progressFill.style.width = data.progress + '%';
                progressText.textContent = Math.round(data.progress) + '%';
                
                if (data.loss !== null) {
                    lossText.textContent = 'Loss: ' + data.loss.toFixed(6);
                }
                
                updateSessionInfo(data.status, null, data);
                
                if (data.status === 'completed') {
                    clearInterval(statusInterval);
                    trainBtn.textContent = '训练完成 ✓';
                    progressContainer.style.display = 'none';
                    enableViewer();
                    enableMaterialEditor();
                    updateSessionInfo('completed', null, data);
                } else if (data.status === 'error') {
                    clearInterval(statusInterval);
                    trainBtn.textContent = '训练失败';
                    trainBtn.disabled = false;
                    alert('训练错误: ' + (data.error || '未知错误'));
                }
            }
        } catch (error) {
            console.error('Status polling error:', error);
        }
    }, 500);
}

function updateSessionInfo(status, count, data = {}) {
    let html = '';
    
    if (currentSessionId) {
        const badgeClass = `status-${status}`;
        const statusText = {
            'ready': '准备就绪',
            'training': '训练中',
            'completed': '已完成'
        }[status] || status;
        
        html = `
            <p><strong>会话 ID:</strong> ${currentSessionId.substring(0, 8)}...</p>
            <p><strong>状态:</strong> <span class="status-badge ${badgeClass}">${statusText}</span></p>
        `;
        
        if (count) {
            html += `<p><strong>图片数量:</strong> ${count} 张</p>`;
        }
        
        if (data.current_epoch) {
            html += `<p><strong>训练进度:</strong> ${data.current_epoch} / ${data.total_epochs}</p>`;
        }
        
        if (data.final_loss !== undefined) {
            html += `<p><strong>最终 Loss:</strong> ${data.final_loss.toFixed(6)}</p>`;
        }
    } else {
        html = '<p class="text-muted">暂无活动会话</p>';
    }
    
    sessionInfo.innerHTML = html;
}

function enableViewer() {
    viewerPlaceholder.style.display = 'none';
    renderedImage.style.display = 'block';
    viewerControls.style.display = 'block';
    
    renderView();
}

function enableMaterialEditor() {
    materialCard.style.display = 'block';
}

function debounceRender() {
    if (renderDebounceTimer) {
        clearTimeout(renderDebounceTimer);
    }
    renderDebounceTimer = setTimeout(() => {
        renderView();
    }, 200);
}

function showLoading() {
    loadingOverlay.style.display = 'flex';
}

function hideLoading() {
    loadingOverlay.style.display = 'none';
}

async function renderView(showLoader = true) {
    if (!currentSessionId) return;
    
    if (showLoader) {
        showLoading();
    }
    
    try {
        const response = await fetch(`${API_BASE}/render/${currentSessionId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                theta: parseFloat(thetaSlider.value),
                phi: parseFloat(phiSlider.value),
                radius: parseFloat(radiusSlider.value),
                ao_strength: materialParams.ao_strength,
                metallic: materialParams.metallic,
                roughness: materialParams.roughness
            })
        });
        
        const data = await response.json();
        
        if (response.ok && data.image) {
            renderedImage.src = data.image;
        }
    } catch (error) {
        console.error('Render error:', error);
    } finally {
        if (showLoader) {
            hideLoading();
        }
    }
}

thetaSlider.addEventListener('input', debounceRender);
phiSlider.addEventListener('input', debounceRender);
radiusSlider.addEventListener('input', debounceRender);

renderBtn.addEventListener('click', () => renderView(true));

aoSlider.addEventListener('input', (e) => {
    materialParams.ao_strength = parseFloat(e.target.value);
    aoValue.textContent = materialParams.ao_strength.toFixed(2);
    debounceRender();
});

metallicSlider.addEventListener('input', (e) => {
    const val = parseFloat(e.target.value);
    if (val < 0) {
        materialParams.metallic = null;
        metallicValue.textContent = '原始';
    } else {
        materialParams.metallic = val;
        metallicValue.textContent = val.toFixed(2);
    }
    debounceRender();
});

roughnessSlider.addEventListener('input', (e) => {
    const val = parseFloat(e.target.value);
    if (val < 0) {
        materialParams.roughness = null;
        roughnessValue.textContent = '原始';
    } else {
        materialParams.roughness = val;
        roughnessValue.textContent = val.toFixed(2);
    }
    debounceRender();
});

presetBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        const preset = btn.dataset.preset;
        applyMaterialPreset(preset);
        
        presetBtns.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
    });
});

function applyMaterialPreset(preset) {
    const presets = {
        original: { ao: 0, metallic: -1, roughness: -1 },
        metal: { ao: 0.3, metallic: 1.0, roughness: 0.3 },
        plastic: { ao: 0.2, metallic: 0.0, roughness: 0.5 },
        glossy: { ao: 0.2, metallic: 0.5, roughness: 0.1 },
        matte: { ao: 0.4, metallic: 0.0, roughness: 0.9 }
    };
    
    const p = presets[preset];
    if (!p) return;
    
    aoSlider.value = p.ao;
    aoValue.textContent = p.ao.toFixed(2);
    materialParams.ao_strength = p.ao;
    
    metallicSlider.value = p.metallic;
    if (p.metallic < 0) {
        materialParams.metallic = null;
        metallicValue.textContent = '原始';
    } else {
        materialParams.metallic = p.metallic;
        metallicValue.textContent = p.metallic.toFixed(2);
    }
    
    roughnessSlider.value = p.roughness;
    if (p.roughness < 0) {
        materialParams.roughness = null;
        roughnessValue.textContent = '原始';
    } else {
        materialParams.roughness = p.roughness;
        roughnessValue.textContent = p.roughness.toFixed(2);
    }
    
    renderView();
}

playBtn.addEventListener('click', async () => {
    if (animationInterval) {
        stopAnimation();
        return;
    }
    
    playBtn.textContent = '⏹️ 停止播放';
    showLoading();
    
    try {
        const response = await fetch(`${API_BASE}/spiral/${currentSessionId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ 
                frames: 20,
                ao_strength: materialParams.ao_strength,
                metallic: materialParams.metallic,
                roughness: materialParams.roughness
            })
        });
        
        const data = await response.json();
        
        if (response.ok && data.frames) {
            animationFrames = data.frames;
            startAnimation();
        }
    } catch (error) {
        console.error('Spiral render error:', error);
        playBtn.textContent = '▶️ 播放旋转动画';
    } finally {
        hideLoading();
    }
});

function startAnimation() {
    if (animationFrames.length === 0) return;
    
    renderedImage.style.display = 'none';
    playerCanvas.style.display = 'block';
    
    const ctx = playerCanvas.getContext('2d');
    animationIndex = 0;
    
    animationInterval = setInterval(() => {
        const img = new Image();
        img.onload = () => {
            playerCanvas.width = img.width;
            playerCanvas.height = img.height;
            ctx.drawImage(img, 0, 0);
        };
        img.src = animationFrames[animationIndex];
        animationIndex = (animationIndex + 1) % animationFrames.length;
    }, 150);
}

function stopAnimation() {
    clearInterval(animationInterval);
    animationInterval = null;
    playBtn.textContent = '▶️ 播放旋转动画';
    playerCanvas.style.display = 'none';
    renderedImage.style.display = 'block';
}
