// ============================================================
// BURN-EX PROFILE
// COMPLETE PROFILE JAVASCRIPT
// ============================================================

"use strict";

const API_BASE = "";


// ============================================================
// DOM ELEMENTS
// ============================================================

const nameInput = document.getElementById("name");
const ageInput = document.getElementById("age");
const genderInput = document.getElementById("gender");
const heightInput = document.getElementById("height");
const weightInput = document.getElementById("weight");
const activityInput = document.getElementById("activityLevel");
const dailyGoalInput = document.getElementById("dailyCalorieGoal");

const saveButton = document.getElementById("saveProfile");
const resetButton = document.getElementById("resetProfile");

const profileMessage = document.getElementById("profileMessage");

const profileDisplayName =
    document.getElementById("profileDisplayName");

const profileAvatar =
    document.getElementById("profileAvatar");

const sidebarAvatar =
    document.getElementById("sidebarAvatar");

const sidebarName =
    document.getElementById("sidebarName");

const profileStatus =
    document.getElementById("profileStatus");


// ============================================================
// PAGE INITIALIZATION
// ============================================================

document.addEventListener("DOMContentLoaded", function () {

    console.log("=================================");
    console.log("BURN-EX PROFILE JS LOADED");
    console.log("=================================");

    loadProfile();

    setupGoalSelection();

    setupButtons();

});


// ============================================================
// BUTTON SETUP
// ============================================================

function setupButtons() {

    if (!saveButton) {

        console.error(
            "ERROR: Save Profile button not found."
        );

        return;
    }

    if (!resetButton) {

        console.error(
            "ERROR: Reset Profile button not found."
        );

    }


    // SAVE

    saveButton.addEventListener(
        "click",
        function (event) {

            event.preventDefault();

            console.log(
                "SAVE PROFILE BUTTON CLICKED"
            );

            saveProfile();

        }
    );


    // RESET

    if (resetButton) {

        resetButton.addEventListener(
            "click",
            function (event) {

                event.preventDefault();

                console.log(
                    "RESET PROFILE BUTTON CLICKED"
                );

                resetProfile();

            }
        );

    }

}


// ============================================================
// LOAD PROFILE
// ============================================================

async function loadProfile() {

    try {

        setStatus("LOADING");

        console.log(
            "Loading profile..."
        );


        const response = await fetch(
            "/api/profile",
            {
                method: "GET",
                cache: "no-cache"
            }
        );


        console.log(
            "Profile API status:",
            response.status
        );


        if (!response.ok) {

            throw new Error(
                "Profile API returned HTTP " +
                response.status
            );

        }


        const result =
            await response.json();


        console.log(
            "Profile received:",
            result
        );


        if (
            result &&
            result.success &&
            result.profile
        ) {

            fillProfile(
                result.profile
            );

        }


        setStatus("READY");


    } catch (error) {

        console.error(
            "PROFILE LOAD ERROR:",
            error
        );

        setStatus("READY");

    }

}


// ============================================================
// FILL PROFILE
// ============================================================

function fillProfile(profile) {

    if (!profile) {

        return;

    }


    if (nameInput) {

        nameInput.value =
            profile.name || "";

    }


    if (ageInput) {

        ageInput.value =
            profile.age ?? "";

    }


    if (genderInput) {

        genderInput.value =
            profile.gender || "";

    }


    if (heightInput) {

        heightInput.value =
            profile.height ?? "";

    }


    if (weightInput) {

        weightInput.value =
            profile.weight ?? "";

    }


    if (activityInput) {

        activityInput.value =
            profile.activity_level || "";

    }


    if (dailyGoalInput) {

        dailyGoalInput.value =
            profile.daily_calorie_goal || 300;

    }


    // Fitness goal

    const goal =
        profile.goal || "";


    const goalRadio =
        document.querySelector(
            'input[name="goal"][value="' +
            goal +
            '"]'
        );


    if (goalRadio) {

        goalRadio.checked = true;

    }


    updateGoalVisuals();

    updateProfileDisplay(
        profile.name
    );

}


// ============================================================
// SAVE PROFILE
// ============================================================

async function saveProfile() {

    console.log(
        "Starting profile save..."
    );


    // --------------------------------------------------------
    // READ VALUES
    // --------------------------------------------------------

    const name =
        nameInput
            ? nameInput.value.trim()
            : "";


    const age =
        ageInput
            ? Number(ageInput.value)
            : 0;


    const gender =
        genderInput
            ? genderInput.value
            : "";


    const height =
        heightInput
            ? Number(heightInput.value)
            : 0;


    const weight =
        weightInput
            ? Number(weightInput.value)
            : 0;


    const activityLevel =
        activityInput
            ? activityInput.value
            : "";


    const dailyGoal =
        dailyGoalInput
            ? Number(
                dailyGoalInput.value
            )
            : 300;


    const selectedGoal =
        document.querySelector(
            'input[name="goal"]:checked'
        );


    const goal =
        selectedGoal
            ? selectedGoal.value
            : "";


    // --------------------------------------------------------
    // DEBUG
    // --------------------------------------------------------

    console.log(
        "PROFILE DATA:",
        {
            name,
            age,
            gender,
            height,
            weight,
            activityLevel,
            goal,
            dailyGoal
        }
    );


    // --------------------------------------------------------
    // VALIDATION
    // --------------------------------------------------------

    if (!name) {

        showMessage(
            "Please enter your name.",
            "error"
        );

        return;

    }


    if (
        !Number.isFinite(age) ||
        age < 10 ||
        age > 120
    ) {

        showMessage(
            "Please enter a valid age.",
            "error"
        );

        return;

    }


    if (
        !gender
    ) {

        showMessage(
            "Please select your gender.",
            "error"
        );

        return;

    }


    if (
        !Number.isFinite(height) ||
        height < 50 ||
        height > 250
    ) {

        showMessage(
            "Please enter a valid height.",
            "error"
        );

        return;

    }


    if (
        !Number.isFinite(weight) ||
        weight < 20 ||
        weight > 250
    ) {

        showMessage(
            "Please enter a valid body weight.",
            "error"
        );

        return;

    }


    if (
        !activityLevel
    ) {

        showMessage(
            "Please select your activity level.",
            "error"
        );

        return;

    }


    if (
        !Number.isFinite(dailyGoal) ||
        dailyGoal <= 0
    ) {

        showMessage(
            "Please enter a valid daily calorie goal.",
            "error"
        );

        return;

    }


    // --------------------------------------------------------
    // CREATE REQUEST
    // --------------------------------------------------------

    const profileData = {

        name: name,

        age: age,

        gender: gender,

        height: height,

        weight: weight,

        activity_level:
            activityLevel,

        goal: goal,

        daily_calorie_goal:
            dailyGoal

    };


    console.log(
        "Sending profile to backend:",
        profileData
    );


    // --------------------------------------------------------
    // BUTTON STATE
    // --------------------------------------------------------

    if (saveButton) {

        saveButton.disabled = true;

        saveButton.textContent =
            "SAVING...";

    }


    try {

        // ----------------------------------------------------
        // SAVE PROFILE
        // ----------------------------------------------------

        const response =
            await fetch(
                "/api/profile",
                {

                    method: "POST",

                    headers: {

                        "Content-Type":
                            "application/json",

                        "Accept":
                            "application/json"

                    },

                    body:
                        JSON.stringify(
                            profileData
                        )

                }
            );


        console.log(
            "Save API status:",
            response.status
        );


        // ----------------------------------------------------
        // READ RESPONSE
        // ----------------------------------------------------

        const responseText =
            await response.text();


        console.log(
            "Backend response:",
            responseText
        );


        let result = null;


        try {

            result =
                JSON.parse(
                    responseText
                );

        } catch (parseError) {

            console.error(
                "JSON PARSE ERROR:",
                parseError
            );

        }


        // ----------------------------------------------------
        // CHECK HTTP STATUS
        // ----------------------------------------------------

        if (!response.ok) {

            let errorMessage =
                "Could not save profile.";


            if (
                result &&
                result.detail
            ) {

                errorMessage =
                    result.detail;

            }


            throw new Error(
                errorMessage
            );

        }


        // ----------------------------------------------------
        // SUCCESS
        // ----------------------------------------------------

        console.log(
            "PROFILE SAVED SUCCESSFULLY"
        );


        showMessage(
            "Profile saved successfully!",
            "success"
        );


        updateProfileDisplay(
            name
        );


        // ----------------------------------------------------
        // ALSO SYNC WEIGHT
        // ----------------------------------------------------

        try {

            const weightResponse =
                await fetch(
                    "/api/weight",
                    {

                        method: "POST",

                        headers: {

                            "Content-Type":
                                "application/json",

                            "Accept":
                                "application/json"

                        },

                        body:
                            JSON.stringify({
                                weight: weight
                            })

                    }
                );


            console.log(
                "Weight sync status:",
                weightResponse.status
            );


            if (!weightResponse.ok) {

                console.warn(
                    "Weight synchronization failed."
                );

            } else {

                console.log(
                    "Weight synchronized with ML engine."
                );

            }

        } catch (weightError) {

            console.warn(
                "Weight sync warning:",
                weightError
            );

        }


    } catch (error) {

        console.error(
            "================================="
        );

        console.error(
            "PROFILE SAVE ERROR"
        );

        console.error(
            error
        );

        console.error(
            "================================="
        );


        showMessage(
            error.message ||
            "Could not save profile.",
            "error"
        );


    } finally {

        if (saveButton) {

            saveButton.disabled =
                false;

            saveButton.textContent =
                "SAVE PROFILE";

        }

    }

}


// ============================================================
// RESET PROFILE
// ============================================================

async function resetProfile() {

    const confirmed =
        window.confirm(
            "Are you sure you want to reset your profile?"
        );


    if (!confirmed) {

        return;

    }


    try {

        const response =
            await fetch(
                "/api/profile",
                {
                    method: "DELETE"
                }
            );


        if (!response.ok) {

            throw new Error(
                "Could not reset profile."
            );

        }


        // Clear inputs

        if (nameInput)
            nameInput.value = "";

        if (ageInput)
            ageInput.value = "";

        if (genderInput)
            genderInput.value = "";

        if (heightInput)
            heightInput.value = "";

        if (weightInput)
            weightInput.value = "";

        if (activityInput)
            activityInput.value = "";

        if (dailyGoalInput)
            dailyGoalInput.value = 300;


        document
            .querySelectorAll(
                'input[name="goal"]'
            )
            .forEach(
                function (radio) {

                    radio.checked =
                        false;

                }
            );


        updateGoalVisuals();

        updateProfileDisplay(
            ""
        );


        showMessage(
            "Profile reset successfully.",
            "success"
        );


    } catch (error) {

        console.error(
            "PROFILE RESET ERROR:",
            error
        );


        showMessage(
            error.message ||
            "Could not reset profile.",
            "error"
        );

    }

}


// ============================================================
// GOAL SELECTION
// ============================================================

function setupGoalSelection() {

    const options =
        document.querySelectorAll(
            ".goal-option"
        );


    options.forEach(
        function (option) {

            option.addEventListener(
                "click",
                function () {

                    const radio =
                        option.querySelector(
                            'input[type="radio"]'
                        );


                    if (radio) {

                        radio.checked =
                            true;

                    }


                    updateGoalVisuals();

                }
            );

        }
    );

}


// ============================================================
// UPDATE GOAL VISUALS
// ============================================================

function updateGoalVisuals() {

    const options =
        document.querySelectorAll(
            ".goal-option"
        );


    options.forEach(
        function (option) {

            const radio =
                option.querySelector(
                    'input[type="radio"]'
                );


            if (
                radio &&
                radio.checked
            ) {

                option.classList.add(
                    "selected"
                );

            } else {

                option.classList.remove(
                    "selected"
                );

            }

        }
    );

}


// ============================================================
// UPDATE PROFILE DISPLAY
// ============================================================

function updateProfileDisplay(
    name
) {

    let displayName =
        name
            ? name.trim()
            : "";


    if (!displayName) {

        displayName =
            "Burn-Ex User";

    }


    if (profileDisplayName) {

        profileDisplayName.textContent =
            displayName;

    }


    if (sidebarName) {

        sidebarName.textContent =
            displayName;

    }


    const firstLetter =
        displayName
            .charAt(0)
            .toUpperCase();


    if (profileAvatar) {

        profileAvatar.textContent =
            firstLetter;

    }


    if (sidebarAvatar) {

        sidebarAvatar.textContent =
            firstLetter;

    }

}


// ============================================================
// STATUS
// ============================================================

function setStatus(
    status
) {

    if (!profileStatus) {

        return;

    }


    profileStatus.textContent =
        status;

}


// ============================================================
// MESSAGE
// ============================================================

function showMessage(
    message,
    type
) {

    if (!profileMessage) {

        console.warn(
            message
        );

        return;

    }


    profileMessage.textContent =
        message;


    profileMessage.className =
        "profile-message " +
        type;


    setTimeout(
        function () {

            if (profileMessage) {

                profileMessage.textContent =
                    "";

                profileMessage.className =
                    "profile-message";

            }

        },
        4000
    );

}