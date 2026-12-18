// ============================================================
// BURN-EX HISTORY + ANALYTICS
// ============================================================

const HISTORY_API = "/api/history";

let calorieTrendChart = null;
let exerciseCaloriesChart = null;
let exerciseRepsChart = null;
let durationChart = null;
let weightChart = null;


// ============================================================
// HELPER
// ============================================================

function setText(id, value) {

    const element =
        document.getElementById(id);

    if (element) {

        element.textContent = value;
    }
}


// ============================================================
// FORMAT DATE
// ============================================================

function formatDate(value) {

    if (!value) {

        return "Unknown";
    }

    const date =
        new Date(value);

    if (
        Number.isNaN(
            date.getTime()
        )
    ) {

        return String(value);
    }

    return date.toLocaleString(
        "en-IN",
        {
            day: "2-digit",
            month: "short",
            year: "numeric",
            hour: "2-digit",
            minute: "2-digit"
        }
    );
}


// ============================================================
// SHORT DATE
// ============================================================

function shortDate(value) {

    if (!value) {

        return "Session";
    }

    const date =
        new Date(value);

    if (
        Number.isNaN(
            date.getTime()
        )
    ) {

        return "Session";
    }

    return date.toLocaleDateString(
        "en-IN",
        {
            day: "2-digit",
            month: "short"
        }
    );
}


// ============================================================
// FORMAT EXERCISE
// ============================================================

function formatExercise(value) {

    if (!value) {

        return "—";
    }

    return String(value)
        .replaceAll("_", " ")
        .toLowerCase()
        .replace(
            /\b\w/g,
            letter =>
                letter.toUpperCase()
        );
}


// ============================================================
// LOAD HISTORY
// ============================================================

async function loadHistory() {

    showLoading();

    try {

        const response =
            await fetch(
                HISTORY_API,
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

        const data =
            await response.json();

        console.log(
            "Burn-Ex history:",
            data
        );

        const sessions =
            Array.isArray(data)
                ? data
                : (
                    data.sessions ||
                    data.history ||
                    []
                );

        renderHistory(
            sessions
        );

        setText(
            "historyStatus",
            "CONNECTED"
        );

    } catch (error) {

        console.error(
            "History error:",
            error
        );

        showError();

        setText(
            "historyStatus",
            "ERROR"
        );
    }
}


// ============================================================
// LOADING
// ============================================================

function showLoading() {

    setText(
        "historyStatus",
        "LOADING"
    );

    document.getElementById(
        "historyLoading"
    ).style.display = "block";

    document.getElementById(
        "historyEmpty"
    ).style.display = "none";

    document.getElementById(
        "historyError"
    ).style.display = "none";

    document.getElementById(
        "historyTableContainer"
    ).style.display = "none";
}


// ============================================================
// ERROR
// ============================================================

function showError() {

    document.getElementById(
        "historyLoading"
    ).style.display = "none";

    document.getElementById(
        "historyEmpty"
    ).style.display = "none";

    document.getElementById(
        "historyError"
    ).style.display = "block";
}


// ============================================================
// RENDER HISTORY
// ============================================================

function renderHistory(
    sessions
) {

    document.getElementById(
        "historyLoading"
    ).style.display = "none";


    if (
        sessions.length === 0
    ) {

        document.getElementById(
            "historyEmpty"
        ).style.display = "block";

        updateSummary([]);

        renderCharts([]);

        renderExerciseBreakdown([]);

        return;
    }


    document.getElementById(
        "historyEmpty"
    ).style.display = "none";


    document.getElementById(
        "historyTableContainer"
    ).style.display = "block";


    updateSummary(
        sessions
    );


    renderTable(
        sessions
    );


    renderCharts(
        sessions
    );


    renderExerciseBreakdown(
        sessions
    );
}


// ============================================================
// SUMMARY
// ============================================================

function updateSummary(
    sessions
) {

    let totalCalories = 0;

    let totalReps = 0;

    let bestSession = 0;


    sessions.forEach(
        session => {

            const calories =
                Number(
                    session.total_calories ??
                    session.session_calories ??
                    session.calories ??
                    0
                );


            const reps =
                Number(
                    session.total_reps ??
                    session.reps ??
                    0
                );


            totalCalories +=
                calories;


            totalReps +=
                reps;


            bestSession =
                Math.max(
                    bestSession,
                    calories
                );
        }
    );


    setText(
        "totalWorkouts",
        sessions.length
    );


    setText(
        "totalCalories",
        totalCalories.toFixed(1)
    );


    setText(
        "totalReps",
        totalReps
    );


    setText(
        "bestSession",
        bestSession.toFixed(1)
    );
}


// ============================================================
// RENDER TABLE
// ============================================================

function renderTable(
    sessions
) {

    const tbody =
        document.getElementById(
            "historyTableBody"
        );


    tbody.innerHTML = "";


    sessions.forEach(
        session => {

            const row =
                document.createElement(
                    "tr"
                );


            const date =
                session.date ||
                session.timestamp ||
                session.created_at ||
                session.started_at;


            let exercises = "—";


            if (
                Array.isArray(
                    session.exercises
                )
            ) {

                exercises =
                    session.exercises
                        .map(
                            formatExercise
                        )
                        .join(", ");

            } else if (
                session.exercise
            ) {

                exercises =
                    formatExercise(
                        session.exercise
                    );

            } else if (
                session.exercise_calories
            ) {

                exercises =
                    Object.keys(
                        session.exercise_calories
                    )
                        .filter(
                            key =>
                                Number(
                                    session.exercise_calories[
                                        key
                                    ] || 0
                                ) > 0
                        )
                        .map(
                            formatExercise
                        )
                        .join(", ");
            }


            const reps =
                Number(
                    session.total_reps ??
                    session.reps ??
                    0
                );


            const calories =
                Number(
                    session.total_calories ??
                    session.session_calories ??
                    session.calories ??
                    0
                );


            const weight =
                Number(
                    session.weight ??
                    session.body_weight ??
                    0
                );


            const duration =
                session.duration ??
                session.duration_minutes ??
                0;


            row.innerHTML = `

                <td>
                    ${formatDate(date)}
                </td>

                <td>
                    ${exercises || "—"}
                </td>

                <td>
                    ${reps}
                </td>

                <td class="calorie">
                    ${calories.toFixed(1)} kcal
                </td>

                <td>
                    ${
                        weight > 0
                            ? weight + " kg"
                            : "—"
                    }
                </td>

                <td>
                    ${
                        Number(duration) > 0
                            ? Number(duration).toFixed(1) + " min"
                            : "—"
                    }
                </td>
            `;


            tbody.appendChild(
                row
            );
        }
    );
}


// ============================================================
// ANALYTICS
// ============================================================

function renderCharts(
    sessions
) {

    renderCalorieTrend(
        sessions
    );

    renderExerciseCalories(
        sessions
    );

    renderExerciseReps(
        sessions
    );

    renderDuration(
        sessions
    );

    renderWeight(
        sessions
    );

    updateGoalAnalytics(
        sessions
    );
}


// ============================================================
// CALORIE TREND
// ============================================================

function renderCalorieTrend(
    sessions
) {

    const labels =
        sessions.map(
            (session, index) =>
                shortDate(
                    session.timestamp ||
                    session.date ||
                    session.created_at
                ) ||
                `#${index + 1}`
        ).reverse();


    const values =
        sessions.map(
            session =>
                Number(
                    session.total_calories ??
                    session.session_calories ??
                    session.calories ??
                    0
                )
        ).reverse();


    const canvas =
        document.getElementById(
            "calorieTrendChart"
        );


    if (!canvas) {

        return;
    }


    if (calorieTrendChart) {

        calorieTrendChart.destroy();
    }


    calorieTrendChart =
        new Chart(
            canvas,
            {
                type: "line",

                data: {

                    labels: labels,

                    datasets: [

                        {
                            label:
                                "Calories Burned",

                            data:
                                values,

                            borderWidth: 3,

                            tension: 0.35,

                            fill: false,

                            borderColor:
                                "#f5c400",

                            backgroundColor:
                                "#f5c400",

                            pointRadius: 5
                        }

                    ]
                },

                options: {

                    responsive: true,

                    maintainAspectRatio:
                        false,

                    plugins: {

                        legend: {
                            display: false
                        }
                    },

                    scales: {

                        y: {

                            beginAtZero:
                                true,

                            ticks: {
                                color: "#777"
                            },

                            grid: {
                                color:
                                    "#242424"
                            }
                        },

                        x: {

                            ticks: {
                                color: "#777"
                            },

                            grid: {
                                color:
                                    "#1b1b1b"
                            }
                        }
                    }
                }
            }
        );
}


// ============================================================
// EXERCISE CALORIES
// ============================================================

function renderExerciseCalories(
    sessions
) {

    const totals = {};


    sessions.forEach(
        session => {

            const breakdown =
                session.exercise_calories ||
                {};


            Object.keys(
                breakdown
            ).forEach(
                exercise => {

                    if (!totals[exercise]) {

                        totals[exercise] =
                            0;
                    }


                    totals[exercise] +=
                        Number(
                            breakdown[
                                exercise
                            ] || 0
                        );
                }
            );
        }
    );


    const labels =
        Object.keys(
            totals
        );


    const values =
        labels.map(
            label =>
                totals[label]
        );


    const canvas =
        document.getElementById(
            "exerciseCaloriesChart"
        );


    if (!canvas) {

        return;
    }


    if (exerciseCaloriesChart) {

        exerciseCaloriesChart.destroy();
    }


    exerciseCaloriesChart =
        new Chart(
            canvas,
            {
                type: "doughnut",

                data: {

                    labels:
                        labels.map(
                            formatExercise
                        ),

                    datasets: [

                        {
                            data:
                                values,

                            borderWidth: 2,

                            backgroundColor: [

                                "#f5c400",

                                "#00c2ff",

                                "#ff5c5c",

                                "#9b7cff",

                                "#36d98b"
                            ]
                        }
                    ]
                },

                options: {

                    responsive: true,

                    maintainAspectRatio:
                        false,

                    plugins: {

                        legend: {

                            position:
                                "bottom",

                            labels: {

                                color:
                                    "#aaa"
                            }
                        }
                    }
                }
            }
        );
}


// ============================================================
// EXERCISE REPS
// ============================================================

function renderExerciseReps(
    sessions
) {

    const totals = {};


    sessions.forEach(
        session => {

            const breakdown =
                session.exercise_reps ||
                session.reps_by_exercise ||
                {};


            Object.keys(
                breakdown
            ).forEach(
                exercise => {

                    if (!totals[exercise]) {

                        totals[exercise] =
                            0;
                    }


                    totals[exercise] +=
                        Number(
                            breakdown[
                                exercise
                            ] || 0
                        );
                }
            );
        }
    );


    const labels =
        Object.keys(
            totals
        );


    const values =
        labels.map(
            label =>
                totals[label]
        );


    const canvas =
        document.getElementById(
            "exerciseRepsChart"
        );


    if (!canvas) {

        return;
    }


    if (exerciseRepsChart) {

        exerciseRepsChart.destroy();
    }


    exerciseRepsChart =
        new Chart(
            canvas,
            {
                type: "bar",

                data: {

                    labels:
                        labels.map(
                            formatExercise
                        ),

                    datasets: [

                        {
                            label:
                                "Reps",

                            data:
                                values,

                            backgroundColor:
                                "#f5c400",

                            borderRadius:
                                5
                        }
                    ]
                },

                options: {

                    responsive: true,

                    maintainAspectRatio:
                        false,

                    plugins: {

                        legend: {
                            display: false
                        }
                    },

                    scales: {

                        y: {

                            beginAtZero:
                                true,

                            ticks: {
                                color:
                                    "#777"
                            },

                            grid: {
                                color:
                                    "#242424"
                            }
                        },

                        x: {

                            ticks: {
                                color:
                                    "#777"
                            },

                            grid: {
                                display:
                                    false
                            }
                        }
                    }
                }
            }
        );
}


// ============================================================
// DURATION
// ============================================================

function renderDuration(
    sessions
) {

    const labels =
        sessions.map(
            (session, index) =>
                shortDate(
                    session.timestamp ||
                    session.date ||
                    session.created_at
                ) ||
                `#${index + 1}`
        ).reverse();


    const values =
        sessions.map(
            session =>
                Number(
                    session.duration ??
                    session.duration_minutes ??
                    0
                )
        ).reverse();


    const canvas =
        document.getElementById(
            "durationChart"
        );


    if (!canvas) {

        return;
    }


    if (durationChart) {

        durationChart.destroy();
    }


    durationChart =
        new Chart(
            canvas,
            {
                type: "bar",

                data: {

                    labels: labels,

                    datasets: [

                        {
                            label:
                                "Minutes",

                            data:
                                values,

                            backgroundColor:
                                "#00c2ff",

                            borderRadius:
                                5
                        }
                    ]
                },

                options: {

                    responsive: true,

                    maintainAspectRatio:
                        false,

                    plugins: {

                        legend: {
                            display: false
                        }
                    },

                    scales: {

                        y: {

                            beginAtZero:
                                true,

                            ticks: {
                                color:
                                    "#777"
                            },

                            grid: {
                                color:
                                    "#242424"
                            }
                        },

                        x: {

                            ticks: {
                                color:
                                    "#777"
                            },

                            grid: {
                                display:
                                    false
                            }
                        }
                    }
                }
            }
        );
}


// ============================================================
// WEIGHT
// ============================================================

function renderWeight(
    sessions
) {

    const labels =
        sessions.map(
            (session, index) =>
                shortDate(
                    session.timestamp ||
                    session.date ||
                    session.created_at
                ) ||
                `#${index + 1}`
        ).reverse();


    const values =
        sessions.map(
            session =>
                Number(
                    session.weight ??
                    session.body_weight ??
                    0
                )
        ).reverse();


    const canvas =
        document.getElementById(
            "weightChart"
        );


    if (!canvas) {

        return;
    }


    if (weightChart) {

        weightChart.destroy();
    }


    weightChart =
        new Chart(
            canvas,
            {
                type: "line",

                data: {

                    labels: labels,

                    datasets: [

                        {
                            label:
                                "Weight (kg)",

                            data:
                                values,

                            borderColor:
                                "#9b7cff",

                            backgroundColor:
                                "#9b7cff",

                            borderWidth: 3,

                            tension: 0.3,

                            pointRadius: 5
                        }
                    ]
                },

                options: {

                    responsive: true,

                    maintainAspectRatio:
                        false,

                    plugins: {

                        legend: {
                            display: false
                        }
                    },

                    scales: {

                        y: {

                            beginAtZero:
                                false,

                            ticks: {
                                color:
                                    "#777"
                            },

                            grid: {
                                color:
                                    "#242424"
                            }
                        },

                        x: {

                            ticks: {
                                color:
                                    "#777"
                            },

                            grid: {
                                display:
                                    false
                            }
                        }
                    }
                }
            }
        );
}


// ============================================================
// GOAL ANALYTICS
// ============================================================

function updateGoalAnalytics(
    sessions
) {

    if (
        sessions.length === 0
    ) {

        setText(
            "goalPercentage",
            "0%"
        );

        setText(
            "goalCalories",
            "0 kcal"
        );

        setText(
            "goalRemaining",
            "300 kcal remaining"
        );

        return;
    }


    const latest =
        sessions[0];


    const calories =
        Number(
            latest.total_calories ??
            latest.session_calories ??
            latest.calories ??
            0
        );


    const goal =
        300;


    const percentage =
        Math.min(
            100,
            Math.round(
                (
                    calories /
                    goal
                ) * 100
            )
        );


    const remaining =
        Math.max(
            0,
            goal - calories
        );


    setText(
        "goalPercentage",
        `${percentage}%`
    );


    setText(
        "goalCalories",
        `${calories.toFixed(1)} kcal`
    );


    setText(
        "goalRemaining",
        remaining > 0
            ? `${remaining.toFixed(1)} kcal remaining`
            : "Daily goal achieved!"
    );
}


// ============================================================
// EXERCISE BREAKDOWN
// ============================================================

function renderExerciseBreakdown(
    sessions
) {

    const container =
        document.getElementById(
            "exerciseBreakdown"
        );


    container.innerHTML = "";


    const totals = {};


    sessions.forEach(
        session => {

            const breakdown =
                session.exercise_calories ||
                {};


            Object.keys(
                breakdown
            ).forEach(
                exercise => {

                    totals[exercise] =
                        (
                            totals[exercise] ||
                            0
                        ) +
                        Number(
                            breakdown[
                                exercise
                            ] || 0
                        );
                }
            );
        }
    );


    const exerciseNames = [

        "SQUAT",

        "ABS",

        "BICEP_CURL",

        "SHOULDER",

        "TRICEP"
    ];


    exerciseNames.forEach(
        exercise => {

            const calories =
                totals[
                    exercise
                ] || 0;


            const card =
                document.createElement(
                    "div"
                );


            card.className =
                "exercise-breakdown-card";


            card.innerHTML = `

                <span>
                    ${formatExercise(exercise)}
                </span>

                <strong>
                    ${calories.toFixed(1)}
                </strong>

                <small>
                    kcal burned
                </small>

            `;


            container.appendChild(
                card
            );
        }
    );
}


// ============================================================
// REFRESH
// ============================================================

const refreshButton =
    document.getElementById(
        "refreshHistory"
    );


if (refreshButton) {

    refreshButton.addEventListener(
        "click",
        loadHistory
    );
}


// ============================================================
// START
// ============================================================

document.addEventListener(
    "DOMContentLoaded",
    () => {

        console.log(
            "Burn-Ex Analytics Loaded"
        );

        loadHistory();
    }
);