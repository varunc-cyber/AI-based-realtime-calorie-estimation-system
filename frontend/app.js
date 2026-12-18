// ============================================================
// BURN-EX AI FITNESS
// COMPLETE FRONTEND APPLICATION
// ============================================================
//
// Flow:
//
// Browser Camera
//      ↓
// app.js
//      ↓
// FastAPI /api/process-frame
//      ↓
// burnex_engine.py
//      ↓
// Exercise Recognition + Reps + MET Calories
//      ↓
// app.js updates live UI
//      ↓
// STOP WORKOUT
//      ↓
// /api/history
//      ↓
// history.html analytics
//
// ============================================================


"use strict";


// ============================================================
// API CONFIGURATION
// ============================================================

// Empty string means same server.
//
// Example:
// http://127.0.0.1:8001/workout.html
//        ↓
// /api/process-frame
//
// This is better than hardcoding the IP address.

const API_BASE = "";


// ============================================================
// DOM ELEMENTS
// ============================================================

const camera =
    document.getElementById("camera");

const canvas =
    document.getElementById("captureCanvas");

const startBtn =
    document.getElementById("startBtn");

const stopBtn =
    document.getElementById("stopBtn");

const weightInput =
    document.getElementById("weightInput");

const setWeightBtn =
    document.getElementById("setWeightBtn");


// ============================================================
// GLOBAL WORKOUT STATE
// ============================================================

let cameraStream = null;

let workoutRunning = false;

let frameTimer = null;

let processingFrame = false;

let lastResult = null;


// ============================================================
// WORKOUT TIMER
// ============================================================

let workoutTimerInterval = null;

let workoutElapsedSeconds = 0;


// ============================================================
// FORMAT TIMER
// ============================================================

function formatWorkoutTime(totalSeconds) {

    totalSeconds =
        Math.max(
            0,
            Math.floor(totalSeconds)
        );

    const minutes =
        Math.floor(
            totalSeconds / 60
        );

    const seconds =
        totalSeconds % 60;

    return (
        String(minutes).padStart(2, "0") +
        ":" +
        String(seconds).padStart(2, "0")
    );
}


// ============================================================
// UPDATE TIMER DISPLAY
// ============================================================

function updateTimerDisplay() {

    const timerValue =
        document.getElementById(
            "timerValue"
        );

    if (!timerValue) {
        return;
    }

    timerValue.textContent =
        formatWorkoutTime(
            workoutElapsedSeconds
        );
}


// ============================================================
// START WORKOUT TIMER
// ============================================================

function startWorkoutTimer() {

    // Prevent duplicate timers
    if (workoutTimerInterval) {
        return;
    }

    // Reset timer for a new workout
    workoutElapsedSeconds = 0;

    updateTimerDisplay();

    workoutTimerInterval =
        setInterval(
            () => {

                if (!workoutRunning) {
                    return;
                }

                workoutElapsedSeconds++;

                updateTimerDisplay();

            },
            1000
        );

    console.log(
        "Workout timer started."
    );
}


// ============================================================
// STOP WORKOUT TIMER
// ============================================================

function stopWorkoutTimer() {

    if (workoutTimerInterval) {

        clearInterval(
            workoutTimerInterval
        );

        workoutTimerInterval =
            null;
    }

    updateTimerDisplay();

    console.log(
        "Workout timer stopped:",
        formatWorkoutTime(
            workoutElapsedSeconds
        )
    );
}


// ============================================================
// SESSION STATE
// ============================================================

let currentWeight = 0;

let workoutStartTime = null;

let lastFrameTime = 0;


// ============================================================
// POSE CANVAS
// ============================================================

let poseCanvas =
    document.getElementById("poseCanvas");


// Create pose canvas if it does not already exist

if (!poseCanvas && camera) {

    poseCanvas =
        document.createElement("canvas");

    poseCanvas.id =
        "poseCanvas";

    const cameraContainer =
        document.querySelector(
            ".camera-container"
        );

    if (cameraContainer) {

        cameraContainer.appendChild(
            poseCanvas
        );
    }
}


// Drawing context

const poseCtx =
    poseCanvas
        ? poseCanvas.getContext("2d")
        : null;


// ============================================================
// MEDIAPIPE POSE CONNECTIONS
// ============================================================

const POSE_CONNECTIONS = [

    // Face
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 7],

    [0, 4],
    [4, 5],
    [5, 6],
    [6, 8],

    // Shoulders
    [11, 12],

    // Left arm
    [11, 13],
    [13, 15],
    [15, 17],
    [15, 19],
    [15, 21],

    // Right arm
    [12, 14],
    [14, 16],
    [16, 18],
    [16, 20],
    [16, 22],

    // Torso
    [11, 23],
    [12, 24],
    [23, 24],

    // Left leg
    [23, 25],
    [25, 27],
    [27, 29],
    [29, 31],

    // Right leg
    [24, 26],
    [26, 28],
    [28, 30],
    [30, 32],

    // Feet
    [27, 31],
    [28, 32]
];


// ============================================================
// GENERAL HELPER
// ============================================================

function setText(
    id,
    value
) {

    const element =
        document.getElementById(id);

    if (element) {

        element.textContent =
            value;
    }
}


// ============================================================
// NUMBER HELPER
// ============================================================

function safeNumber(
    value,
    fallback = 0
) {

    const number =
        Number(value);

    if (
        Number.isFinite(number)
    ) {

        return number;
    }

    return fallback;
}


// ============================================================
// RESIZE POSE CANVAS
// ============================================================

function resizePoseCanvas() {

    if (
        !camera ||
        !poseCanvas
    ) {

        return;
    }


    const rect =
        camera.getBoundingClientRect();


    if (
        !rect.width ||
        !rect.height
    ) {

        return;
    }


    const videoWidth =
        camera.videoWidth ||
        960;

    const videoHeight =
        camera.videoHeight ||
        540;


    if (
        poseCanvas.width !==
        videoWidth ||

        poseCanvas.height !==
        videoHeight
    ) {

        poseCanvas.width =
            videoWidth;

        poseCanvas.height =
            videoHeight;
    }


    poseCanvas.style.width =
        `${rect.width}px`;

    poseCanvas.style.height =
        `${rect.height}px`;


    if (poseCtx) {

        poseCtx.setTransform(
            1,
            0,
            0,
            1,
            0,
            0
        );
    }
}


// ============================================================
// CLEAR POSE
// ============================================================

function clearPose() {

    if (
        !poseCanvas ||
        !poseCtx
    ) {

        return;
    }


    poseCtx.save();


    poseCtx.setTransform(
        1,
        0,
        0,
        1,
        0,
        0
    );


    poseCtx.clearRect(
        0,
        0,
        poseCanvas.width,
        poseCanvas.height
    );


    poseCtx.restore();
}


// ============================================================
// DRAW MEDIAPIPE POSE
// ============================================================

function drawPose(
    landmarks
) {

    if (
        !poseCanvas ||
        !poseCtx
    ) {

        return;
    }


    if (
        !Array.isArray(landmarks) ||
        landmarks.length === 0
    ) {

        clearPose();

        return;
    }


    resizePoseCanvas();


    const width =
        poseCanvas.width;

    const height =
        poseCanvas.height;


    if (
        !width ||
        !height
    ) {

        return;
    }


    poseCtx.clearRect(
        0,
        0,
        width,
        height
    );


    // ========================================================
    // DRAW SKELETON CONNECTIONS
    // ========================================================

    poseCtx.beginPath();

    poseCtx.lineWidth = 4;

    poseCtx.lineCap =
        "round";

    poseCtx.lineJoin =
        "round";

    poseCtx.strokeStyle =
        "#00ff88";


    for (
        const connection
        of POSE_CONNECTIONS
    ) {

        const start =
            landmarks[
                connection[0]
            ];

        const end =
            landmarks[
                connection[1]
            ];


        if (
            !start ||
            !end
        ) {

            continue;
        }


        const startVisibility =
            start.visibility ?? 1;

        const endVisibility =
            end.visibility ?? 1;


        if (
            startVisibility < 0.35 ||
            endVisibility < 0.35
        ) {

            continue;
        }


        const x1 =
            start.x * width;

        const y1 =
            start.y * height;

        const x2 =
            end.x * width;

        const y2 =
            end.y * height;


        poseCtx.moveTo(
            x1,
            y1
        );

        poseCtx.lineTo(
            x2,
            y2
        );
    }


    poseCtx.stroke();


    // ========================================================
    // DRAW LANDMARK POINTS
    // ========================================================

    for (
        const landmark
        of landmarks
    ) {

        if (!landmark) {

            continue;
        }


        const visibility =
            landmark.visibility ?? 1;


        if (
            visibility < 0.35
        ) {

            continue;
        }


        const x =
            landmark.x * width;

        const y =
            landmark.y * height;


        // Outer circle

        poseCtx.beginPath();

        poseCtx.arc(
            x,
            y,
            6,
            0,
            Math.PI * 2
        );

        poseCtx.fillStyle =
            "#00ff88";

        poseCtx.fill();


        // Inner circle

        poseCtx.beginPath();

        poseCtx.arc(
            x,
            y,
            2.5,
            0,
            Math.PI * 2
        );

        poseCtx.fillStyle =
            "#ffffff";

        poseCtx.fill();
    }
}


// ============================================================
// UPDATE POSE FROM BACKEND
// ============================================================

function updatePoseFromResult(
    data
) {

    if (!data) {

        clearPose();

        return;
    }


    const landmarks =
        data.pose_landmarks ||
        data.landmarks ||
        data.pose ||
        [];


    if (
        Array.isArray(landmarks) &&
        landmarks.length >= 33
    ) {

        drawPose(
            landmarks
        );

        return;
    }


    clearPose();
}


// ============================================================
// SET BODY WEIGHT
// ============================================================

async function setWeight() {

    if (!weightInput) {

        console.error(
            "Weight input not found."
        );

        return false;
    }


    const weight =
        safeNumber(
            weightInput.value
        );


    if (
        weight < 20 ||
        weight > 250
    ) {

        alert(
            "Please enter a valid body weight between 20 and 250 kg."
        );

        return false;
    }


    try {

        const response =
            await fetch(
                `${API_BASE}/api/weight`,
                {
                    method: "POST",

                    headers: {
                        "Content-Type":
                            "application/json"
                    },

                    body: JSON.stringify({
                        weight: weight
                    })
                }
            );


        const result =
            await response.json();


        if (!response.ok) {

            throw new Error(
                result.detail ||
                "Could not set body weight."
            );
        }


        currentWeight =
            safeNumber(
                result.weight,
                weight
            );


        setText(
            "sessionMessage",
            `Body weight set to ${currentWeight} kg.`
        );


        console.log(
            "Body weight:",
            currentWeight
        );


        return true;

    } catch (error) {

        console.error(
            "Weight error:",
            error
        );


        alert(
            error.message ||
            "Could not set body weight."
        );


        return false;
    }
}


// ============================================================
// START CAMERA
// ============================================================

async function startCamera() {

    if (!camera) {

        console.error(
            "Camera element not found."
        );

        return false;
    }


    if (
        !navigator.mediaDevices ||
        !navigator.mediaDevices.getUserMedia
    ) {

        alert(
            "Your browser does not support camera access."
        );

        return false;
    }


    try {

        console.log(
            "Requesting camera..."
        );


        cameraStream =
            await navigator.mediaDevices.getUserMedia(
                {
                    video: {

                        width: {
                            ideal: 960
                        },

                        height: {
                            ideal: 540
                        },

                        facingMode:
                            "user"
                    },

                    audio: false
                }
            );


        camera.srcObject =
            cameraStream;


        await camera.play();


        await new Promise(
            resolve =>
                setTimeout(
                    resolve,
                    200
                )
        );


        resizePoseCanvas();


        setText(
            "cameraStatus",
            "CAMERA ON"
        );


        setText(
            "cameraMessage",
            "Position yourself in the camera"
        );


        console.log(
            "Camera started:",
            camera.videoWidth,
            "x",
            camera.videoHeight
        );


        return true;

    } catch (error) {

        console.error(
            "Camera error:",
            error
        );


        setText(
            "cameraStatus",
            "CAMERA ERROR"
        );


        setText(
            "cameraMessage",
            "Camera permission required"
        );


        alert(
            "Camera permission is required for Burn-Ex."
        );


        return false;
    }
}


// ============================================================
// STOP CAMERA
// ============================================================

function stopCamera() {

    if (cameraStream) {

        cameraStream
            .getTracks()
            .forEach(
                track =>
                    track.stop()
            );


        cameraStream =
            null;
    }


    if (camera) {

        camera.srcObject =
            null;
    }


    clearPose();


    setText(
        "cameraStatus",
        "CAMERA OFF"
    );
}


// ============================================================
// RESET BACKEND SESSION
// ============================================================

async function resetBackendSession() {

    try {

        const response =
            await fetch(
                `${API_BASE}/api/reset`,
                {
                    method: "POST"
                }
            );


        if (!response.ok) {

            const text =
                await response.text();

            throw new Error(
                text ||
                "Could not reset workout session."
            );
        }


        console.log(
            "Backend session reset."
        );


        return true;

    } catch (error) {

        console.error(
            "Reset error:",
            error
        );


        return false;
    }
}


// ============================================================
// START WORKOUT
// ============================================================

async function startWorkout() {

    console.log(
        "START WORKOUT CLICKED"
    );


    if (workoutRunning) {

        console.log(
            "Workout is already running."
        );

        return;
    }


    if (
        !startBtn ||
        !camera ||
        !weightInput
    ) {

        console.error(
            "Required workout elements are missing."
        );

        return;
    }


    // ========================================================
    // VALIDATE WEIGHT
    // ========================================================

    const weight =
        safeNumber(
            weightInput.value
        );


    if (
        weight < 20 ||
        weight > 250
    ) {

        alert(
            "Enter your body weight between 20 and 250 kg."
        );

        weightInput.focus();

        return;
    }


    // ========================================================
    // SAVE WEIGHT
    // ========================================================

    const weightSaved =
        await setWeight();


    if (!weightSaved) {

        return;
    }


    // ========================================================
    // RESET SESSION
    // ========================================================

    const resetSuccessful =
        await resetBackendSession();


    if (!resetSuccessful) {

        console.warn(
            "Backend reset failed. Workout will still attempt to start."
        );
    }


    // ========================================================
    // START CAMERA
    // ========================================================

    const cameraStarted =
        await startCamera();


    if (!cameraStarted) {

        return;
    }


    // ========================================================
    // WORKOUT STATE
    // ========================================================

    workoutRunning =
        true;


    workoutStartTime =
        Date.now();


    lastFrameTime =
        Date.now();


    processingFrame =
        false;


    lastResult =
        null;


    // ========================================================
    // START WORKOUT TIMER
    // ========================================================

    startWorkoutTimer();


    // ========================================================
    // BUTTON STATE
    // ========================================================

    startBtn.disabled =
        true;


    if (stopBtn) {

        stopBtn.disabled =
            false;
    }


    // ========================================================
    // UI STATE
    // ========================================================

    setText(
        "connectionText",
        "LIVE"
    );


    const connectionDot =
        document.getElementById(
            "connectionDot"
        );


    if (connectionDot) {

        connectionDot.classList.remove(
            "offline"
        );
    }


    setText(
        "recognitionStatus",
        "ANALYZING"
    );


    setText(
        "sessionMessage",
        "Burn-Ex is analyzing your movement..."
    );


    clearPose();


    resizePoseCanvas();


    // ========================================================
    // PROCESS FIRST FRAME
    // ========================================================

    await sendFrame();


    // ========================================================
    // CONTINUOUS PROCESSING
    // ========================================================

    frameTimer =
        setInterval(
            sendFrame,
            250
        );


    console.log(
        "WORKOUT STARTED SUCCESSFULLY"
    );
}


// ============================================================
// STOP WORKOUT
// ============================================================

async function stopWorkout() {

    console.log(
        "STOP WORKOUT CLICKED"
    );


    // ========================================================
    // STOP PROCESSING FIRST
    // ========================================================

    workoutRunning =
        false;


    // ========================================================
    // STOP WORKOUT TIMER
    // ========================================================

    stopWorkoutTimer();


    if (frameTimer) {

        clearInterval(
            frameTimer
        );

        frameTimer =
            null;
    }


    // ========================================================
    // STOP CAMERA
    // ========================================================

    stopCamera();


    // ========================================================
    // BUTTONS
    // ========================================================

    if (startBtn) {

        startBtn.disabled =
            false;
    }


    if (stopBtn) {

        stopBtn.disabled =
            true;
    }


    // ========================================================
    // UI
    // ========================================================

    setText(
        "connectionText",
        "READY"
    );


    setText(
        "cameraMessage",
        "Click START WORKOUT"
    );


    setText(
        "recognitionStatus",
        "FINISHED"
    );


    // ========================================================
    // SAVE COMPLETED WORKOUT
    // ========================================================

    try {

        const saveResponse =
    await fetch(
        `${API_BASE}/api/history`,
        {
            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                duration_sec:
                    workoutElapsedSeconds
            })
        }
    );


        if (!saveResponse.ok) {

            const errorText =
                await saveResponse.text();

            console.warn(
                "Workout history could not be saved:",
                errorText
            );

        } else {

            const saved =
                await saveResponse.json();

            console.log(
                "Workout history saved:",
                saved
            );
        }

    } catch (error) {

        console.error(
            "History save error:",
            error
        );
    }


    // ========================================================
    // GET FINAL SESSION
    // ========================================================

    try {

        const response =
            await fetch(
                `${API_BASE}/api/session`,
                {
                    method: "GET",
                    cache: "no-store"
                }
            );


        if (!response.ok) {

            throw new Error(
                "Could not retrieve final session."
            );
        }


        const session =
            await response.json();


        console.log(
            "FINAL SESSION:",
            session
        );


        const totalCalories =
            safeNumber(
                session.total_calories ??
                session.session_calories ??
                session.calories ??
                0
            );


        setText(
            "sessionMessage",
            `Workout complete — ${totalCalories.toFixed(1)} kcal burned.`
        );


        // Update final UI

        updateWorkoutUI(
            session
        );


    } catch (error) {

        console.error(
            "Final session error:",
            error
        );


        setText(
            "sessionMessage",
            "Workout completed."
        );
    }
}


// ============================================================
// CAPTURE CAMERA FRAME
// ============================================================

function captureFrame() {

    if (
        !camera ||
        !canvas
    ) {

        return null;
    }


    if (
        !camera.videoWidth ||
        !camera.videoHeight
    ) {

        return null;
    }


    canvas.width =
        camera.videoWidth;


    canvas.height =
        camera.videoHeight;


    const context =
        canvas.getContext(
            "2d"
        );


    if (!context) {

        return null;
    }


    context.drawImage(
        camera,
        0,
        0,
        canvas.width,
        canvas.height
    );


    return canvas;
}


// ============================================================
// SEND FRAME TO BACKEND
// ============================================================

async function sendFrame() {

    if (!workoutRunning) {

        return;
    }


    // Prevent overlapping requests

    if (processingFrame) {

        return;
    }


    const captured =
        captureFrame();


    if (!captured) {

        console.warn(
            "Camera frame is not ready."
        );

        return;
    }


    processingFrame =
        true;


    try {

        // ====================================================
        // CANVAS -> JPEG
        // ====================================================

        const blob =
            await new Promise(
                resolve => {

                    canvas.toBlob(
                        resolve,
                        "image/jpeg",
                        0.70
                    );
                }
            );


        if (!blob) {

            throw new Error(
                "Could not create image blob."
            );
        }


        // ====================================================
        // FORM DATA
        // ====================================================

        const formData =
            new FormData();


        formData.append(
            "file",
            blob,
            "frame.jpg"
        );


        // ====================================================
        // API REQUEST
        // ====================================================

        const response =
            await fetch(
                `${API_BASE}/api/process-frame`,
                {
                    method: "POST",

                    body:
                        formData
                }
            );


        if (!response.ok) {

            const errorText =
                await response.text();


            throw new Error(
                `Frame API ${response.status}: ${errorText}`
            );
        }


        // ====================================================
        // RESULT
        // ====================================================

        const result =
            await response.json();


        if (
            result.success === false
        ) {

            console.warn(
                "ML returned an error:",
                result.error ||
                result.message
            );


            clearPose();


            return;
        }


        // ====================================================
        // SAVE RESULT
        // ====================================================

        lastResult =
            result;


        // ====================================================
        // DRAW POSE
        // ====================================================

        updatePoseFromResult(
            result
        );


        // ====================================================
        // UPDATE LIVE UI
        // ====================================================

        updateWorkoutUI(
            result
        );


        lastFrameTime =
            Date.now();


    } catch (error) {

        console.error(
            "Frame processing error:",
            error
        );

    } finally {

        processingFrame =
            false;
    }
}


// ============================================================
// UPDATE LIVE WORKOUT UI
// ============================================================

function updateWorkoutUI(
    data
) {

    if (!data) {

        return;
    }


    // ========================================================
    // EXERCISE
    // ========================================================

    const exercise =
        formatExercise(
            data.exercise
        );


    setText(
        "exerciseValue",
        exercise
    );


    setText(
        "cameraExercise",
        exercise
    );


    // ========================================================
    // CONFIDENCE
    // ========================================================

    const confidence =
        safeNumber(
            data.confidence
        );


    setText(
        "confidenceValue",
        `${confidence.toFixed(1)}% confidence`
    );


    // ========================================================
    // REPS
    // ========================================================

    const reps =
        data.reps ??
        data.total_reps ??
        0;


    setText(
        "repsValue",
        reps
    );


    // ========================================================
    // STAGE
    // ========================================================

    setText(
        "stageValue",
        data.stage ||
        "WAIT"
    );


    // ========================================================
    // INTENSITY
    // ========================================================

    setText(
        "intensityValue",
        data.intensity ||
        "—"
    );


    // ========================================================
    // MET
    // ========================================================

    const met =
        safeNumber(
            data.met
        );


    setText(
        "metValue",
        met.toFixed(1)
    );


    // ========================================================
    // RANGE OF MOTION
    // ========================================================

    const rom =
        safeNumber(
            data.range_of_motion ??
            data.rom
        );


    setText(
        "romValue",
        `${rom.toFixed(1)}°`
    );


    // ========================================================
    // MOVEMENT SPEED
    // ========================================================

    const movementSpeed =
        safeNumber(
            data.movement_speed ??
            data.speed
        );


    setText(
        "speedValue",
        `${movementSpeed.toFixed(1)}°/s`
    );


    // ========================================================
    // REPS PER MINUTE
    // ========================================================

    const rpm =
        safeNumber(
            data.reps_per_min ??
            data.rpm
        );


    setText(
        "rpmValue",
        rpm.toFixed(1)
    );


    // ========================================================
    // CURRENT EXERCISE CALORIES
    // ========================================================

    const currentCalories =
        safeNumber(
            data.current_exercise_calories ??
            data.exercise_current_calories ??
            data.current_calories
        );


    setText(
        "currentCalories",
        `${currentCalories.toFixed(1)} kcal`
    );


    // ========================================================
    // TOTAL SESSION CALORIES
    // ========================================================

    const totalCalories =
        safeNumber(
            data.session_calories ??
            data.total_calories ??
            data.total_session_calories ??
            data.calories
        );


    setText(
        "totalCalories",
        totalCalories.toFixed(1)
    );


    // ========================================================
    // EXERCISE CALORIES
    // ========================================================

    const calories =
        data.exercise_calories ||
        {};


    setText(
        "squatCalories",
        safeNumber(
            calories.SQUAT
        ).toFixed(1)
    );


    setText(
        "absCalories",
        safeNumber(
            calories.ABS
        ).toFixed(1)
    );


    setText(
        "bicepCalories",
        safeNumber(
            calories.BICEP_CURL
        ).toFixed(1)
    );


    setText(
        "shoulderCalories",
        safeNumber(
            calories.SHOULDER
        ).toFixed(1)
    );


    setText(
        "tricepCalories",
        safeNumber(
            calories.TRICEP
        ).toFixed(1)
    );


    // ========================================================
    // STATUS
    // ========================================================

    setText(
        "recognitionStatus",
        "LIVE"
    );


    // ========================================================
    // CONNECTION
    // ========================================================

    setText(
        "connectionText",
        "LIVE"
    );
}


// ============================================================
// FORMAT EXERCISE NAME
// ============================================================

function formatExercise(
    name
) {

    if (
        !name ||
        String(name).trim() === ""
    ) {

        return "WAITING";
    }


    return String(name)
        .replaceAll(
            "_",
            " "
        )
        .toLowerCase()
        .replace(
            /\b\w/g,
            letter =>
                letter.toUpperCase()
        );
}


// ============================================================
// UPDATE DAILY GOAL
// ============================================================

function updateGoal(
    calories
) {

    const goal =
        300;


    const percentage =
        Math.min(
            100,
            Math.max(
                0,
                (
                    calories /
                    goal
                ) * 100
            )
        );


    const progress =
        document.getElementById(
            "goalProgress"
        );


    if (progress) {

        progress.style.width =
            `${percentage}%`;
    }


    setText(
        "goalText",
        `${calories.toFixed(1)} / ${goal} kcal`
    );
}


// ============================================================
// SAVE CURRENT SESSION MANUALLY
// ============================================================
//
// This function is available if you later add a
// "SAVE SESSION" button.
//
// ============================================================

async function saveWorkoutHistory() {

    try {

        const response =
            await fetch(
                `${API_BASE}/api/history`,
                {
                    method: "POST"
                }
            );


        if (!response.ok) {

            throw new Error(
                await response.text()
            );
        }


        const result =
            await response.json();


        console.log(
            "Workout saved:",
            result
        );


        return result;

    } catch (error) {

        console.error(
            "Save history error:",
            error
        );


        return null;
    }
}


// ============================================================
// GET CURRENT SESSION
// ============================================================

async function getCurrentSession() {

    try {

        const response =
            await fetch(
                `${API_BASE}/api/session`,
                {
                    method: "GET",
                    cache: "no-store"
                }
            );


        if (!response.ok) {

            throw new Error(
                await response.text()
            );
        }


        return await response.json();

    } catch (error) {

        console.error(
            "Get session error:",
            error
        );


        return null;
    }
}


// ============================================================
// WINDOW RESIZE
// ============================================================

window.addEventListener(
    "resize",
    () => {

        resizePoseCanvas();


        if (lastResult) {

            updatePoseFromResult(
                lastResult
            );
        }
    }
);


// ============================================================
// CAMERA METADATA
// ============================================================

if (camera) {

    camera.addEventListener(
        "loadedmetadata",
        () => {

            console.log(
                "Camera metadata loaded."
            );


            resizePoseCanvas();
        }
    );
}


// ============================================================
// BUTTON EVENTS
// ============================================================

if (setWeightBtn) {

    setWeightBtn.addEventListener(
        "click",
        setWeight
    );
}


if (startBtn) {

    startBtn.addEventListener(
        "click",
        startWorkout
    );
}


if (stopBtn) {

    stopBtn.addEventListener(
        "click",
        stopWorkout
    );
}


// ============================================================
// ENTER KEY ON WEIGHT INPUT
// ============================================================

if (weightInput) {

    weightInput.addEventListener(
        "keydown",
        event => {

            if (
                event.key ===
                "Enter"
            ) {

                event.preventDefault();

                setWeight();
            }
        }
    );
}


// ============================================================
// PAGE UNLOAD
// ============================================================

window.addEventListener(
    "beforeunload",
    () => {

        // Stop timer
        stopWorkoutTimer();


        if (cameraStream) {

            cameraStream
                .getTracks()
                .forEach(
                    track =>
                        track.stop()
                );
        }
    }
);


// ============================================================
// INITIAL STATE
// ============================================================

if (stopBtn) {

    stopBtn.disabled =
        true;
}


// Initialize timer
workoutElapsedSeconds = 0;

updateTimerDisplay();


setText(
    "recognitionStatus",
    "READY"
);


setText(
    "connectionText",
    "READY"
);


// ============================================================
// DEBUG INFORMATION
// ============================================================

console.log(
    "=================================================="
);

console.log(
    "        BURN-EX FRONTEND INITIALIZED"
);

console.log(
    "=================================================="
);

console.log(
    "Start button:",
    !!startBtn
);

console.log(
    "Stop button:",
    !!stopBtn
);

console.log(
    "Camera:",
    !!camera
);

console.log(
    "Capture canvas:",
    !!canvas
);

console.log(
    "Pose canvas:",
    !!poseCanvas
);

console.log(
    "Pose context:",
    !!poseCtx
);

console.log(
    "Weight input:",
    !!weightInput
);

console.log(
    "Set weight button:",
    !!setWeightBtn
);

console.log(
    "Timer:",
    !!document.getElementById("timerValue")
);

console.log(
    "API base:",
    API_BASE || "(same server)"
);

console.log(
    "=================================================="
);