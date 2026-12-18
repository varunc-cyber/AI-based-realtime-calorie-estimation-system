# ============================================================
# BURN-EX AI FITNESS
# COMPLETE FASTAPI BACKEND
# ============================================================

from pathlib import Path
from typing import Optional
import json
from datetime import datetime

import cv2
import numpy as np

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import burnex_engine


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FRONTEND_DIR = PROJECT_ROOT / "frontend"

# Frontend files
INDEX_FILE = FRONTEND_DIR / "index.html"
WORKOUT_FILE = FRONTEND_DIR / "workout.html"
HISTORY_FILE = FRONTEND_DIR / "history.html"
PROFILE_FILE = FRONTEND_DIR / "profile.html"

STYLE_FILE = FRONTEND_DIR / "style.css"
APP_JS_FILE = FRONTEND_DIR / "app.js"
HISTORY_JS_FILE = FRONTEND_DIR / "history.js"
PROFILE_JS_FILE = FRONTEND_DIR / "profile.js"


# ============================================================
# DATA FILES
# ============================================================

HISTORY_DATA_FILE = PROJECT_ROOT / "workout_history.json"
PROFILE_DATA_FILE = PROJECT_ROOT / "profile.json"


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Burn-Ex AI Fitness",
    version="1.0.0",
    description=(
        "AI-powered exercise recognition, "
        "rep counting and MET-based calorie estimation."
    )
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# DEFAULT PROFILE
# ============================================================

DEFAULT_PROFILE = {
    "name": "Burn-Ex User",
    "age": None,
    "gender": "",
    "height": None,
    "weight": 68.0,
    "activity_level": "",
    "goal": "",
    "daily_calorie_goal": 300
}


# ============================================================
# PROFILE FUNCTIONS
# ============================================================

def load_profile():
    """
    Load user profile from profile.json.
    """

    if not PROFILE_DATA_FILE.exists():

        return DEFAULT_PROFILE.copy()

    try:

        with open(
            PROFILE_DATA_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if not isinstance(data, dict):

            return DEFAULT_PROFILE.copy()

        profile = DEFAULT_PROFILE.copy()
        profile.update(data)

        return profile

    except Exception as error:

        print(
            "PROFILE LOAD ERROR:",
            error
        )

        return DEFAULT_PROFILE.copy()


def save_profile(profile):
    """
    Save user profile to profile.json.
    """

    try:

        with open(
            PROFILE_DATA_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                profile,
                file,
                indent=4
            )

        return profile

    except Exception as error:

        print(
            "PROFILE SAVE ERROR:",
            error
        )

        raise


# ============================================================
# PROFILE REQUEST MODEL
# ============================================================

class ProfileRequest(BaseModel):

    name: str

    age: int

    gender: str

    height: float

    weight: float

    activity_level: str

    goal: str = ""

    daily_calorie_goal: float = 300


# ============================================================
# WEIGHT REQUEST MODEL
# ============================================================

class WeightRequest(BaseModel):

    weight: float


# ============================================================
# FILE HELPER
# ============================================================

def send_frontend_file(
    file_path: Path,
    description: str
):

    if not file_path.exists():

        raise HTTPException(
            status_code=404,
            detail=(
                f"{description} not found: "
                f"{file_path}"
            )
        )

    return FileResponse(file_path)


# ============================================================
# HISTORY LOAD
# ============================================================

def load_workout_history():

    if not HISTORY_DATA_FILE.exists():

        return []

    try:

        with open(
            HISTORY_DATA_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if isinstance(data, list):

            return data

        return []

    except Exception as error:

        print(
            "HISTORY LOAD ERROR:",
            error
        )

        return []


# ============================================================
# HISTORY SAVE
# ============================================================

def save_workout_history(session_data):

    history = load_workout_history()

    history.insert(
        0,
        session_data
    )

    try:

        with open(
            HISTORY_DATA_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                history,
                file,
                indent=4
            )

    except Exception as error:

        print(
            "HISTORY SAVE ERROR:",
            error
        )

        raise

    return session_data


# ============================================================
# ROOT / HOME
# ============================================================

@app.get("/")
def home():

    return send_frontend_file(
        INDEX_FILE,
        "frontend/index.html"
    )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/api/health")
def health():

    return {
        "status": "ok",
        "message": "Burn-Ex backend is running",
        "frontend": FRONTEND_DIR.exists(),
        "ml_engine": True
    }


# ============================================================
# API INFORMATION
# ============================================================

@app.get("/api")
def api_info():

    return {

        "name":
            "Burn-Ex AI Fitness API",

        "version":
            "1.0.0",

        "status":
            "running",

        "endpoints": {

            "health":
                "GET /api/health",

            "profile_get":
                "GET /api/profile",

            "profile_save":
                "POST /api/profile",

            "weight":
                "POST /api/weight",

            "reset":
                "POST /api/reset",

            "session":
                "GET /api/session",

            "process_frame":
                "POST /api/process-frame",

            "history_get":
                "GET /api/history",

            "history_save":
                "POST /api/history"
        }
    }


# ============================================================
# GET PROFILE
# ============================================================

@app.get("/api/profile")
def get_profile():

    try:

        profile = load_profile()

        return {
            "success": True,
            "profile": profile
        }

    except Exception as error:

        print(
            "GET PROFILE ERROR:",
            error
        )

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ============================================================
# SAVE PROFILE
# ============================================================

@app.post("/api/profile")
def update_profile(
    data: ProfileRequest
):

    try:

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        if not data.name.strip():

            raise HTTPException(
                status_code=400,
                detail="Name cannot be empty."
            )

        if data.age < 10 or data.age > 120:

            raise HTTPException(
                status_code=400,
                detail="Age must be between 10 and 120."
            )

        if data.height < 50 or data.height > 250:

            raise HTTPException(
                status_code=400,
                detail="Height must be between 50 and 250 cm."
            )

        if data.weight < 20 or data.weight > 250:

            raise HTTPException(
                status_code=400,
                detail="Weight must be between 20 and 250 kg."
            )

        if data.daily_calorie_goal <= 0:

            raise HTTPException(
                status_code=400,
                detail="Daily calorie goal must be greater than 0."
            )

        # ----------------------------------------------------
        # CREATE PROFILE
        # ----------------------------------------------------

        profile = {

            "name":
                data.name.strip(),

            "age":
                int(data.age),

            "gender":
                data.gender,

            "height":
                float(data.height),

            "weight":
                float(data.weight),

            "activity_level":
                data.activity_level,

            "goal":
                data.goal,

            "daily_calorie_goal":
                float(data.daily_calorie_goal)
        }

        # ----------------------------------------------------
        # SAVE PROFILE
        # ----------------------------------------------------

        save_profile(profile)

        # ----------------------------------------------------
        # IMPORTANT:
        # UPDATE ML ENGINE BODY WEIGHT
        # ----------------------------------------------------

        try:

            burnex_engine.set_body_weight(
                float(data.weight)
            )

            print(
                "ML ENGINE WEIGHT UPDATED:",
                data.weight,
                "kg"
            )

        except Exception as engine_error:

            print(
                "WARNING: Could not update ML weight:",
                engine_error
            )

        return {

            "success": True,

            "message":
                "Profile saved successfully",

            "profile":
                profile
        }

    except HTTPException:

        raise

    except Exception as error:

        print(
            "PROFILE SAVE ERROR:",
            error
        )

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ============================================================
# SET BODY WEIGHT
# ============================================================

@app.post("/api/weight")
def set_weight(
    data: WeightRequest
):

    try:

        weight = float(
            data.weight
        )

        if weight < 20 or weight > 250:

            raise HTTPException(
                status_code=400,
                detail=(
                    "Weight must be between "
                    "20 and 250 kg."
                )
            )

        # Update ML engine

        result = (
            burnex_engine
            .set_body_weight(
                weight
            )
        )

        # Also update saved profile

        profile = load_profile()

        profile["weight"] = float(weight)

        save_profile(profile)

        return {

            "success": True,

            "weight":
                float(result)
        }

    except HTTPException:

        raise

    except Exception as error:

        print(
            "WEIGHT ERROR:",
            error
        )

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


# ============================================================
# RESET WORKOUT SESSION
# ============================================================

@app.post("/api/reset")
def reset_session():

    try:

        result = (
            burnex_engine
            .reset_session()
        )

        return {

            "success": True,

            "message":
                "Session reset",

            "data":
                result
        }

    except Exception as error:

        print(
            "RESET ERROR:",
            error
        )

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ============================================================
# GET CURRENT SESSION
# ============================================================

@app.get("/api/session")
def get_session():

    try:

        result = (
            burnex_engine
            .get_session_summary()
        )

        return result

    except Exception as error:

        print(
            "SESSION ERROR:",
            error
        )

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ============================================================
# PROCESS CAMERA FRAME
# ============================================================

@app.post("/api/process-frame")
async def process_frame(
    file: UploadFile = File(...)
):

    try:

        # ----------------------------------------------------
        # READ IMAGE
        # ----------------------------------------------------

        contents = await file.read()

        if not contents:

            raise HTTPException(
                status_code=400,
                detail="Empty image received."
            )

        # ----------------------------------------------------
        # BYTES → NUMPY
        # ----------------------------------------------------

        image_array = np.frombuffer(
            contents,
            dtype=np.uint8
        )

        # ----------------------------------------------------
        # NUMPY → OPENCV
        # ----------------------------------------------------

        frame = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if frame is None:

            raise HTTPException(
                status_code=400,
                detail=(
                    "Could not decode "
                    "the uploaded image."
                )
            )

        # ----------------------------------------------------
        # SEND FRAME TO ML ENGINE
        # ----------------------------------------------------

        result = (
            burnex_engine
            .process_frame(
                frame
            )
        )

        return result

    except HTTPException:

        raise

    except Exception as error:

        print()
        print(
            "=" * 55
        )
        print(
            "PROCESS FRAME ERROR:"
        )
        print(error)
        print(
            "=" * 55
        )

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ============================================================
# GET WORKOUT HISTORY
# ============================================================

@app.get("/api/history")
def get_history():

    try:

        history = (
            load_workout_history()
        )

        return {

            "success": True,

            "sessions":
                history,

            "count":
                len(history)
        }

    except Exception as error:

        print(
            "GET HISTORY ERROR:",
            error
        )

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ============================================================
# SAVE CURRENT WORKOUT TO HISTORY
# ============================================================

@app.post("/api/history")
def save_current_history():

    try:

        # ----------------------------------------------------
        # GET FINAL SESSION
        # ----------------------------------------------------

        session = (
            burnex_engine
            .get_session_summary()
        )

        if not isinstance(
            session,
            dict
        ):

            raise HTTPException(
                status_code=500,
                detail=(
                    "Invalid session data "
                    "returned by ML engine."
                )
            )

        # ----------------------------------------------------
        # COPY SESSION
        # ----------------------------------------------------

        session_data = dict(
            session
        )

        # ----------------------------------------------------
        # TIMESTAMP
        # ----------------------------------------------------

        session_data[
            "timestamp"
        ] = datetime.now().isoformat()

        # ----------------------------------------------------
        # PROFILE INFORMATION
        # ----------------------------------------------------

        profile = load_profile()

        session_data[
            "user_name"
        ] = profile.get(
            "name",
            "Burn-Ex User"
        )

        session_data[
            "body_weight"
        ] = profile.get(
            "weight",
            None
        )

        # ----------------------------------------------------
        # SAVE
        # ----------------------------------------------------

        saved = (
            save_workout_history(
                session_data
            )
        )

        print()
        print(
            "=" * 55
        )
        print(
            "WORKOUT SESSION SAVED"
        )
        print(
            "Calories:",
            session_data.get(
                "total_calories",
                session_data.get(
                    "session_calories",
                    0
                )
            )
        )
        print(
            "Reps:",
            session_data.get(
                "total_reps",
                0
            )
        )
        print(
            "=" * 55
        )

        return {

            "success": True,

            "message":
                "Workout session saved successfully",

            "session":
                saved
        }

    except HTTPException:

        raise

    except Exception as error:

        print(
            "SAVE HISTORY ERROR:",
            error
        )

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ============================================================
# HOME PAGE
# ============================================================

@app.get("/")
def home_page():

    return send_frontend_file(
        INDEX_FILE,
        "frontend/index.html"
    )


# ============================================================
# WORKOUT PAGE
# ============================================================

@app.get("/workout.html")
def workout_page():

    return send_frontend_file(
        WORKOUT_FILE,
        "frontend/workout.html"
    )


# ============================================================
# HISTORY PAGE
# ============================================================

@app.get("/history.html")
def history_page():

    return send_frontend_file(
        HISTORY_FILE,
        "frontend/history.html"
    )


# ============================================================
# PROFILE PAGE
# ============================================================

@app.get("/profile.html")
def profile_page():

    return send_frontend_file(
        PROFILE_FILE,
        "frontend/profile.html"
    )


# ============================================================
# CSS
# ============================================================

@app.get("/style.css")
def css():

    return send_frontend_file(
        STYLE_FILE,
        "frontend/style.css"
    )


# ============================================================
# MAIN JAVASCRIPT
# ============================================================

@app.get("/app.js")
def javascript():

    return FileResponse(
        APP_JS_FILE,
        media_type="application/javascript"
    )


# ============================================================
# HISTORY JAVASCRIPT
# ============================================================

@app.get("/history.js")
def history_javascript():

    return FileResponse(
        HISTORY_JS_FILE,
        media_type="application/javascript"
    )


# ============================================================
# PROFILE JAVASCRIPT
# ============================================================

@app.get("/profile.js")
def profile_javascript():

    if not PROFILE_JS_FILE.exists():

        raise HTTPException(
            status_code=404,
            detail=(
                "frontend/profile.js not found at "
                f"{PROFILE_JS_FILE}"
            )
        )

    return FileResponse(
        PROFILE_JS_FILE,
        media_type="application/javascript"
    )


# ============================================================
# STARTUP
# ============================================================

@app.on_event("startup")
def startup():

    print()

    print(
        "=" * 60
    )

    print(
        "             BURN-EX AI FITNESS"
    )

    print(
        "=" * 60
    )

    print(
        "Backend       : RUNNING"
    )

    print(
        "ML Engine     : LOADED"
    )

    print(
        "Frontend      :",
        FRONTEND_DIR
    )

    print(
        "History DB    :",
        HISTORY_DATA_FILE
    )

    print(
        "Profile DB    :",
        PROFILE_DATA_FILE
    )

    print(
        "API           : "
        "http://127.0.0.1:8001"
    )

    print(
        "=" * 60
    )

    print(
        "Available endpoints:"
    )

    print(
        "  GET  /"
    )

    print(
        "  GET  /workout.html"
    )

    print(
        "  GET  /history.html"
    )

    print(
        "  GET  /profile.html"
    )

    print(
        "  GET  /style.css"
    )

    print(
        "  GET  /app.js"
    )

    print(
        "  GET  /history.js"
    )

    print(
        "  GET  /profile.js"
    )

    print(
        "  GET  /api/health"
    )

    print(
        "  GET  /api/profile"
    )

    print(
        "  POST /api/profile"
    )

    print(
        "  POST /api/weight"
    )

    print(
        "  POST /api/reset"
    )

    print(
        "  GET  /api/session"
    )

    print(
        "  POST /api/process-frame"
    )

    print(
        "  GET  /api/history"
    )

    print(
        "  POST /api/history"
    )

    print(
        "=" * 60
    )

    print()


# ============================================================
# SHUTDOWN
# ============================================================

@app.on_event("shutdown")
def shutdown():

    print()

    print(
        "Shutting down Burn-Ex..."
    )

    try:

        burnex_engine.close_engine()

        print(
            "ML engine closed successfully."
        )

    except AttributeError:

        print(
            "No close_engine() function found."
        )

    except Exception as error:

        print(
            "Engine shutdown warning:",
            error
        )

    print(
        "Burn-Ex backend stopped."
    )

    print()