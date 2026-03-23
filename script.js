/**
 * Eye & Attention Monitor
 * Using MediaPipe Face Mesh
 */

// --- Configuration ---
const CONFIG = {
    EAR_THRESHOLD: 0.22,        // Eye Aspect Ratio threshold (below this = closed)
    EAR_TIME_LIMIT: 3000,       // Time in ms to trigger alert for eyes closed
    GAZE_TIME_LIMIT: 3000,      // Time in ms to trigger alert for looking away
    HEAD_YAW_LIMIT: 0.15,       // Max yaw deviation before considering "looking away"
    HEAD_PITCH_LIMIT: 0.1,      // Max pitch deviation
};

// --- DOM Elements ---
const videoElement = document.getElementById('input_video');
const canvasElement = document.getElementById('output_canvas');
const canvasCtx = canvasElement.getContext('2d');
const loaderElement = document.getElementById('loader');
const startBtn = document.getElementById('start-btn');
const stopBtn = document.getElementById('stop-btn');

// Status UI
const alertOverlay = document.getElementById('alert-overlay');
const alertReason = document.getElementById('alert-reason');
const statusIndicator = document.getElementById('status-indicator');
const eyeStateEl = document.getElementById('eye-state');
const eyeTimerEl = document.getElementById('eye-timer');
const gazeStateEl = document.getElementById('gaze-state');
const gazeTimerEl = document.getElementById('gaze-timer');

// --- Global State ---
let isRunning = false;
let lastProcessTime = 0;
let eyesClosedStartTime = 0;
let gazeAwayStartTime = 0;
let isAlertActive = false;
let audioCtx = null;
let oscillator = null;

// --- Initialize MediaPipe Face Mesh ---
const faceMesh = new FaceMesh({locateFile: (file) => {
  return `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`;
}});

faceMesh.setOptions({
  maxNumFaces: 1,
  refineLandmarks: true, // Important for accurate Iris/Eye landmarks
  minDetectionConfidence: 0.5,
  minTrackingConfidence: 0.5
});

faceMesh.onResults(onResults);

// --- Camera Setup ---
const camera = new Camera(videoElement, {
  onFrame: async () => {
    if (isRunning) {
        // Limit processing to ~30fps to save CPU if needed, but MP handles it well
        await faceMesh.send({image: videoElement});
    }
  },
  width: 640,
  height: 480
});

// --- Main Logic Loop ---
function onResults(results) {
    if (!results.multiFaceLandmarks || results.multiFaceLandmarks.length === 0) {
        updateStatus('NO FACE DETECTED', 'danger');
        return;
    }

    const landmarks = results.multiFaceLandmarks[0];

    // 1. Draw Mesh
    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
    canvasCtx.drawImage(results.image, 0, 0, canvasElement.width, canvasElement.height);
    
    // Draw landmarks (simplified)
    drawConnectors(canvasCtx, landmarks, FACEMESH_TESSELATION, 
                   {color: '#C0C0C070', lineWidth: 1});
    
    // Draw Eyes specifically
    drawConnectors(canvasCtx, landmarks, FACEMESH_RIGHT_EYE, {color: '#FF3030'});
    drawConnectors(canvasCtx, landmarks, FACEMESH_LEFT_EYE, {color: '#30FF30'});
    canvasCtx.restore();

    // 2. Calculations
    const leftEar = calculateEAR(landmarks, 362, 385, 387, 263, 373, 380);
    const rightEar = calculateEAR(landmarks, 33, 160, 158, 133, 153, 144);
    const avgEAR = (leftEar + rightEar) / 2;

    const headPose = estimateHeadPose(landmarks); // { yaw, pitch }

    // 3. Logic & State Machine
    const now = Date.now();
    let alertMsg = null;

    // --- Eye Closure Check ---
    const leftEyeClosed = leftEar < CONFIG.EAR_THRESHOLD;
    const rightEyeClosed = rightEar < CONFIG.EAR_THRESHOLD;

    let eyeStatusText = "Open";
    if (leftEyeClosed && rightEyeClosed) {
        eyeStatusText = "Both Closed";
    } else if (leftEyeClosed) {
        eyeStatusText = "Left Closed";
    } else if (rightEyeClosed) {
        eyeStatusText = "Right Closed";
    }

    if (leftEyeClosed || rightEyeClosed) {
        if (eyesClosedStartTime === 0) eyesClosedStartTime = now;
        const duration = now - eyesClosedStartTime;
        
        eyeStateEl.textContent = eyeStatusText;
        eyeStateEl.className = "danger-text";
        eyeTimerEl.textContent = (duration / 1000).toFixed(1) + "s";

        if (duration > CONFIG.EAR_TIME_LIMIT) {
            alertMsg = "WAKE UP!\n" + eyeStatusText.toUpperCase();
        }
    } else {
        eyesClosedStartTime = 0;
        eyeStateEl.textContent = "Open";
        eyeStateEl.className = "safe-text";
        eyeTimerEl.textContent = "0.0s";
    }

    // --- Head Pose / Gaze Check ---
    // Note: If eyes are closed, we usually don't penalize gaze/head pose to avoid double alerts,
    // but user requested "Not Looking" check. 
    // We prioritize "Eyes Closed" alert if both happen.

    const isLookingAway = Math.abs(headPose.yaw) > CONFIG.HEAD_YAW_LIMIT || 
                         Math.abs(headPose.pitch) > CONFIG.HEAD_PITCH_LIMIT;

    if (isLookingAway) {
        if (gazeAwayStartTime === 0) gazeAwayStartTime = now;
        const duration = now - gazeAwayStartTime;

        let direction = [];
        if (headPose.yaw > CONFIG.HEAD_YAW_LIMIT) direction.push("Left");
        if (headPose.yaw < -CONFIG.HEAD_YAW_LIMIT) direction.push("Right");
        if (headPose.pitch > CONFIG.HEAD_PITCH_LIMIT) direction.push("Down");
        if (headPose.pitch < -CONFIG.HEAD_PITCH_LIMIT) direction.push("Up");
        
        gazeStateEl.textContent = direction.join(" ") || "Away";
        gazeStateEl.className = "warning-text";
        gazeTimerEl.textContent = (duration / 1000).toFixed(1) + "s";

        if (duration > CONFIG.GAZE_TIME_LIMIT && !alertMsg) {
             alertMsg = "FOCUS!\nNOT LOOKING";
        }
    } else {
        gazeAwayStartTime = 0;
        gazeStateEl.textContent = "Center";
        gazeStateEl.className = "safe-text";
        gazeTimerEl.textContent = "0.0s";
    }

    // --- Trigger Alert ---
    if (alertMsg) {
        updateStatus("ALERT", "danger");
        triggerAlert(true, alertMsg);
    } else {
        updateStatus("MONITORING", "safe");
        triggerAlert(false);
    }
}

// --- Helper Functions ---

// Euclidean distance between two 3D landmarks
function distance(p1, p2) {
    return Math.sqrt(
        Math.pow(p1.x - p2.x, 2) + 
        Math.pow(p1.y - p2.y, 2) + 
        Math.pow(p1.z - p2.z, 2)
    );
}

// Calculate Eye Aspect Ratio
function calculateEAR(landmarks, p1, p2, p3, p4, p5, p6) {
    // MediaPipe landmarks are normalized (0-1). 
    // We can use them directly for ratio ratios since scale cancels out mostly,
    // but Z depth helps.
    
    const d_vertical_1 = distance(landmarks[p2], landmarks[p6]);
    const d_vertical_2 = distance(landmarks[p3], landmarks[p5]);
    const d_horizontal = distance(landmarks[p1], landmarks[p4]);

    return (d_vertical_1 + d_vertical_2) / (2.0 * d_horizontal);
}

// Estimate Head Pose (Yaw/Pitch) simply from relative landmark positions
function estimateHeadPose(landmarks) {
    // Nose tip: 1
    // Left cheek: 234
    // Right cheek: 454
    // Chin: 152
    // Top of head (approx): 10

    const nose = landmarks[1];
    const leftCheek = landmarks[234];
    const rightCheek = landmarks[454];
    const chin = landmarks[152];
    
    // Note: X increases to the LEFT of the user on screen (mirror mode)
    // but landmarks are normally 0(left)..1(right) in image coords.
    // Let's rely on relative geometry.
    
    // Yaw: Ratio of Nose-to-Left vs Nose-to-Right
    // If looking straight, dist(nose, leftCheek) ~= dist(nose, rightCheek)
    const d_nose_left = nose.x - leftCheek.x;
    const d_right_nose = rightCheek.x - nose.x;
    
    // Normalized Yaw (approx):
    // Positive = Looking Left (User's left, Screen's right)
    // Negative = Looking Right
    const yaw = (d_nose_left - d_right_nose) / (d_nose_left + d_right_nose); // Range ~ -1 to 1

    // Pitch: Nose relative to vertical center of face
    const faceHeight = chin.y - landmarks[10].y; // Approx height
    const noseYFromTop = nose.y - landmarks[10].y;
    const centerRatio = noseYFromTop / faceHeight; // Usually ~0.4 - 0.5 is center
    
    // Center is approx 0.45.
    // > 0.45 = Down
    // < 0.45 = Up
    const pitch = centerRatio - 0.45;

    return { yaw, pitch };
}


function updateStatus(text, type) {
    statusIndicator.textContent = text;
    statusIndicator.className = `status ${type}`;
}

function triggerAlert(shouldAlert, msg) {
    if (shouldAlert) {
        if (!isAlertActive) {
            isAlertActive = true;
            alertOverlay.classList.remove('hidden');
            startBeep();
        }
        alertReason.innerText = msg;
    } else {
        if (isAlertActive) {
            isAlertActive = false;
            alertOverlay.classList.add('hidden');
            stopBeep();
        }
    }
}

// --- Audio Logic ---
// We use Web Audio API to generate a beep without external files
function initAudio() {
    if (!audioCtx) {
        const AudioContext = window.AudioContext || window.webkitAudioContext;
        audioCtx = new AudioContext();
    }
    if (audioCtx.state === 'suspended') {
        audioCtx.resume();
    }
}

function startBeep() {
    if (!audioCtx) initAudio();
    if (oscillator) return; // Already playing

    oscillator = audioCtx.createOscillator();
    const gainNode = audioCtx.createGain();

    oscillator.type = 'square';
    oscillator.frequency.setValueAtTime(800, audioCtx.currentTime); // 800Hz beep
    
    // Pulsing effect handled by the loop or CSS? 
    // Let's just make a constant annoying beep for now, or pulse it via JS
    
    gainNode.gain.setValueAtTime(0.1, audioCtx.currentTime); 
    
    oscillator.connect(gainNode);
    gainNode.connect(audioCtx.destination);
    oscillator.start();
}

function stopBeep() {
    if (oscillator) {
        oscillator.stop();
        oscillator.disconnect();
        oscillator = null;
    }
}

// --- Event Listeners ---
startBtn.addEventListener('click', () => {
    if (!isRunning) {
        initAudio(); 
        loaderElement.style.display = 'flex';
        startBtn.disabled = true;
        startBtn.textContent = "Starting Camera...";
        
        camera.start()
            .then(() => {
                isRunning = true;
                loaderElement.style.display = 'none';
                startBtn.textContent = "Monitoring Active";
                startBtn.classList.remove('primary');
                stopBtn.style.display = 'block';
            })
            .catch(err => {
                console.error(err);
                alert("Camera failed to start: " + err);
                startBtn.textContent = "Start Monitoring";
                startBtn.disabled = false;
                stopBtn.style.display = 'none';
            });
    }
});

stopBtn.addEventListener('click', () => {
    if (isRunning) {
        isRunning = false;
        camera.stop(); 
        if (videoElement.srcObject) {
            videoElement.srcObject.getTracks().forEach(track => track.stop());
            videoElement.srcObject = null;
        }
        
        startBtn.textContent = "Start Monitoring";
        startBtn.disabled = false;
        startBtn.classList.add('primary');
        stopBtn.style.display = 'none';
        
        updateStatus("STOPPED", "safe");
        eyeStateEl.textContent = "Open";
        eyeStateEl.className = "safe-text";
        eyeTimerEl.textContent = "0.0s";
        gazeStateEl.textContent = "Center";
        gazeStateEl.className = "safe-text";
        gazeTimerEl.textContent = "0.0s";
        
        eyesClosedStartTime = 0;
        gazeAwayStartTime = 0;
        triggerAlert(false);
        
        canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
    }
});
