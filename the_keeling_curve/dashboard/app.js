/**
 * The Keeling Curve Interactive Forecast Dashboard
 * Handles Chart.js visualization, model series toggles, time filtering,
 * interactive scenario simulation, and diagnostics views.
 */

let globalData = null;
let mainChart = null;
let residualsChart = null;
let decadesChart = null;
let activeTimeRange = "all";

// Model parameters fitted in pipeline
const R1_PARAMS = { beta0: 307.193, beta1: 1.5142, t0: 1958.0 };
const R3_PARAMS = {
  intercept: 314.050,
  poly1: 0.8079,
  poly2: 0.01217,
  sin1: 2.6246,
  cos1: -1.0069,
  sin2: -0.4306,
  cos2: 0.6508,
  t0: 1958.0
};
const R4_PARAMS = {
  c0: 254.554,
  a: 58.791,
  r: 0.01590,
  sin1: 2.6299,
  cos1: -1.0102,
  sin2: -0.4299,
  cos2: 0.6489,
  t0: 1958.0
};

// Initialize application on DOM ready
document.addEventListener("DOMContentLoaded", async () => {
  setupThemeToggle();
  setupAccordion();
  setupDiagnosticsTabs();
  setupSimulatorControls();
  setupExportButton();

  try {
    const res = await fetch("../results/dashboard_data.json");
    if (!res.ok) throw new Error("Could not fetch dashboard_data.json");
    globalData = await res.json();
    populateKPICards();
    initMainChart();
    initResidualsChart();
    initDecadesChart();
    setupSeriesToggles();
    setupRangeButtons();
    updateSimulator();
  } catch (err) {
    console.warn("Local fetch warning, initializing with fallback generation:", err);
    initFallbackMode();
  }
});

function setupThemeToggle() {
  const btn = document.getElementById("themeToggleBtn");
  btn.addEventListener("click", () => {
    const isLight = document.body.getAttribute("data-theme") === "light";
    document.body.setAttribute("data-theme", isLight ? "dark" : "light");
    if (mainChart) mainChart.update();
    if (residualsChart) residualsChart.update();
    if (decadesChart) decadesChart.update();
  });
}

function setupAccordion() {
  const items = document.querySelectorAll(".rung-item");
  items.forEach(item => {
    const header = item.querySelector(".rung-header");
    header.addEventListener("click", () => {
      items.forEach(i => {
        if (i !== item) {
          i.classList.remove("active");
          const chev = i.querySelector(".rung-chevron");
          if (chev) chev.textContent = "▶";
        }
      });
      item.classList.toggle("active");
      const chevron = item.querySelector(".rung-chevron");
      if (chevron) chevron.textContent = item.classList.contains("active") ? "▼" : "▶";
    });
  });
}

function setupDiagnosticsTabs() {
  const tabBtns = document.querySelectorAll(".diag-tab-btn");
  const views = {
    residuals: document.getElementById("diag-residuals-view"),
    decades: document.getElementById("diag-decades-view"),
    comparison: document.getElementById("diag-comparison-view"),
  };

  tabBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      tabBtns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.getAttribute("data-diag");
      Object.keys(views).forEach(key => {
        if (key === target) {
          views[key].classList.remove("hidden");
        } else {
          views[key].classList.add("hidden");
        }
      });
      if (target === "decades" && decadesChart) decadesChart.resize();
      if (target === "residuals" && residualsChart) residualsChart.resize();
    });
  });
}

function populateKPICards() {
  if (!globalData || !globalData.summary) return;
  const s = globalData.summary;
  document.getElementById("val-current").textContent = s.last_obs_value.toFixed(2);
  document.getElementById("val-forecast-2035").textContent = s.mid_2035_forecast_r4.toFixed(2);
  document.getElementById("val-error-bar").textContent = `±${s.mid_2035_error_bar.toFixed(2)} ppm`;
  document.getElementById("val-growth-rate").textContent = s.current_growth_rate.toFixed(2);
}

// Model Evaluator Functions
function evalSeasonal(t, s1, c1, s2, c2) {
  return (
    s1 * Math.sin(2 * Math.PI * t) +
    c1 * Math.cos(2 * Math.PI * t) +
    s2 * Math.sin(4 * Math.PI * t) +
    c2 * Math.cos(4 * Math.PI * t)
  );
}

function evalR3(t) {
  const dt = t - R3_PARAMS.t0;
  const trend = R3_PARAMS.intercept + R3_PARAMS.poly1 * dt + R3_PARAMS.poly2 * (dt * dt);
  const seasonal = evalSeasonal(t, R3_PARAMS.sin1, R3_PARAMS.cos1, R3_PARAMS.sin2, R3_PARAMS.cos2);
  const growthRate = R3_PARAMS.poly1 + 2 * R3_PARAMS.poly2 * dt;
  return { trend, seasonal, total: trend + seasonal, growthRate };
}

function evalR4(t) {
  const dt = t - R4_PARAMS.t0;
  const expTerm = Math.exp(R4_PARAMS.r * dt);
  const trend = R4_PARAMS.c0 + R4_PARAMS.a * expTerm;
  const seasonal = evalSeasonal(t, R4_PARAMS.sin1, R4_PARAMS.cos1, R4_PARAMS.sin2, R4_PARAMS.cos2);
  const growthRate = R4_PARAMS.a * R4_PARAMS.r * expTerm;
  return { trend, seasonal, total: trend + seasonal, growthRate };
}

// Main Primary Chart
function initMainChart() {
  const ctx = document.getElementById("keelingMainChart").getContext("2d");

  // Prepare points
  const obsPts = globalData.observations.map(d => ({ x: d.t, y: d.average, date: d.date }));
  const r4Pts = globalData.observations.map(d => ({ x: d.t, y: d.r4_pred })).concat(
    globalData.forecast.map(d => ({ x: d.t, y: d.r4_pred }))
  );
  const r3Pts = globalData.observations.map(d => ({ x: d.t, y: d.r3_pred })).concat(
    globalData.forecast.map(d => ({ x: d.t, y: d.r3_pred }))
  );
  const r1Pts = globalData.observations.map(d => ({ x: d.t, y: d.r1_pred }));
  const r2Pts = globalData.observations.map(d => ({ x: d.t, y: d.r2_pred }));

  // Confidence band points for forecast
  const ciUpper = globalData.forecast.map(d => ({ x: d.t, y: d.r4_ci_upper }));
  const ciLower = globalData.forecast.map(d => ({ x: d.t, y: d.r4_ci_lower }));

  mainChart = new Chart(ctx, {
    type: "line",
    data: {
      datasets: [
        {
          label: "Atmospheric CO₂ Observations",
          data: obsPts,
          borderColor: "#38bdf8",
          backgroundColor: "#38bdf8",
          pointRadius: 1.5,
          borderWidth: 1,
          showLine: true,
          order: 3
        },
        {
          label: "R4: Truly Non-Linear Exponential Trend",
          data: r4Pts,
          borderColor: "#f43f5e",
          backgroundColor: "#f43f5e",
          pointRadius: 0,
          borderWidth: 2.2,
          order: 2
        },
        {
          label: "R3: Harmonic Polynomial (Deg 2)",
          data: r3Pts,
          borderColor: "#10b981",
          backgroundColor: "#10b981",
          pointRadius: 0,
          borderWidth: 1.8,
          borderDash: [5, 4],
          order: 4
        },
        {
          label: "R2: Decade Slopes",
          data: r2Pts,
          borderColor: "#f59e0b",
          backgroundColor: "#f59e0b",
          pointRadius: 0,
          borderWidth: 1.8,
          hidden: true,
          order: 5
        },
        {
          label: "R1: Linear Baseline Fit",
          data: r1Pts,
          borderColor: "#818cf8",
          backgroundColor: "#818cf8",
          pointRadius: 0,
          borderWidth: 1.8,
          borderDash: [6, 4],
          hidden: true,
          order: 6
        },
        {
          label: "95% Upper Bound",
          data: ciUpper,
          borderColor: "rgba(244, 63, 94, 0.4)",
          pointRadius: 0,
          borderWidth: 1,
          borderDash: [3, 3],
          fill: "+1",
          backgroundColor: "rgba(244, 63, 94, 0.12)",
          order: 1
        },
        {
          label: "95% Lower Bound",
          data: ciLower,
          borderColor: "rgba(244, 63, 94, 0.4)",
          pointRadius: 0,
          borderWidth: 1,
          borderDash: [3, 3],
          fill: false,
          order: 1
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 600 },
      interaction: { mode: "nearest", axis: "x", intersect: false },
      scales: {
        x: {
          type: "linear",
          title: { display: true, text: "Year", font: { weight: "bold", size: 12 } },
          min: 1958,
          max: 2036,
          grid: { color: "rgba(255, 255, 255, 0.05)" },
          ticks: { callback: v => v.toFixed(0) }
        },
        y: {
          title: { display: true, text: "CO₂ Concentration (ppm)", font: { weight: "bold", size: 12 } },
          grid: { color: "rgba(255, 255, 255, 0.05)" }
        }
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            title: items => `Year: ${items[0].parsed.x.toFixed(2)}`,
            label: item => `${item.dataset.label}: ${item.parsed.y.toFixed(2)} ppm`
          }
        }
      }
    }
  });
}

// Residuals Chart (Curvature + Wave Diagnostics)
function initResidualsChart() {
  const ctx = document.getElementById("residualsChart").getContext("2d");
  const r1Res = globalData.observations.map(d => ({ x: d.t, y: d.r1_resid }));
  const r3Res = globalData.observations.map(d => ({ x: d.t, y: d.r3_resid }));
  const r4Res = globalData.observations.map(d => ({ x: d.t, y: d.r4_resid }));

  residualsChart = new Chart(ctx, {
    type: "line",
    data: {
      datasets: [
        {
          label: "R1 Linear Residuals (Curvature & Seasonal Wave)",
          data: r1Res,
          borderColor: "#818cf8",
          pointRadius: 0,
          borderWidth: 1.5
        },
        {
          label: "R3 Polynomial Residuals",
          data: r3Res,
          borderColor: "#10b981",
          pointRadius: 0,
          borderWidth: 1.5,
          hidden: true
        },
        {
          label: "R4 Truly Non-Linear Residuals",
          data: r4Res,
          borderColor: "#f43f5e",
          pointRadius: 1.5,
          borderWidth: 1.2
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: {
          type: "linear",
          title: { display: true, text: "Year", font: { weight: "bold" } },
          ticks: { callback: v => v.toFixed(0) },
          grid: { color: "rgba(255, 255, 255, 0.05)" }
        },
        y: {
          title: { display: true, text: "Residual (ppm)", font: { weight: "bold" } },
          grid: { color: "rgba(255, 255, 255, 0.05)" }
        }
      },
      plugins: {
        legend: { display: true, position: "top" }
      }
    }
  });
}

// Decades Bar Chart (Growth Acceleration)
function initDecadesChart() {
  const ctx = document.getElementById("decadesChart").getContext("2d");
  const decades = globalData.decades.filter(d => d.Decade !== "1950s");
  const labels = decades.map(d => d.Decade);
  const slopes = decades.map(d => d["Slope (ppm/yr)"]);

  decadesChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: labels,
      datasets: [
        {
          label: "Decadal Slope (ppm / year)",
          data: slopes,
          backgroundColor: [
            "rgba(56, 189, 248, 0.8)",
            "rgba(99, 102, 241, 0.8)",
            "rgba(168, 85, 247, 0.8)",
            "rgba(236, 72, 153, 0.8)",
            "rgba(244, 63, 94, 0.8)",
            "rgba(245, 158, 11, 0.8)"
          ],
          borderColor: "#ffffff",
          borderWidth: 1
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          title: { display: true, text: "Growth Rate (ppm / year)", font: { weight: "bold" } },
          beginAtZero: true,
          grid: { color: "rgba(255, 255, 255, 0.05)" }
        }
      },
      plugins: {
        legend: { display: false }
      }
    }
  });
}

// Setup Series Checkbox Toggles
function setupSeriesToggles() {
  const map = {
    "toggle-obs": { idx: 0, pill: ".pill-obs" },
    "toggle-r4": { idx: 1, pill: ".pill-r4" },
    "toggle-r3": { idx: 2, pill: ".pill-r3" },
    "toggle-r2": { idx: 3, pill: ".pill-r2" },
    "toggle-r1": { idx: 4, pill: ".pill-r1" },
    "toggle-ci": { idx: [5, 6], pill: ".pill-ci" }
  };

  Object.entries(map).forEach(([id, cfg]) => {
    const el = document.getElementById(id);
    const pill = document.querySelector(cfg.pill);
    el.addEventListener("change", () => {
      const isChecked = el.checked;
      if (Array.isArray(cfg.idx)) {
        cfg.idx.forEach(i => (mainChart.data.datasets[i].hidden = !isChecked));
      } else {
        mainChart.data.datasets[cfg.idx].hidden = !isChecked;
      }
      pill.classList.toggle("active", isChecked);
      mainChart.update();
    });
  });
}

// Range Buttons Filtering (Train, Evaluation, Forecast, All)
function setupRangeButtons() {
  const btns = document.querySelectorAll(".range-btn");
  btns.forEach(btn => {
    btn.addEventListener("click", () => {
      btns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      activeTimeRange = btn.getAttribute("data-range");
      let minX = 1958;
      let maxX = 2036;

      if (activeTimeRange === "train") {
        minX = 1958;
        maxX = 2016;
      } else if (activeTimeRange === "eval") {
        minX = 2015;
        maxX = 2027;
      } else if (activeTimeRange === "forecast") {
        minX = 2025;
        maxX = 2036;
      }

      mainChart.options.scales.x.min = minX;
      mainChart.options.scales.x.max = maxX;
      mainChart.update();
    });
  });
}

// Forecast Simulator Controls
function setupSimulatorControls() {
  const yearSlider = document.getElementById("yearSlider");
  const monthSelect = document.getElementById("monthSelect");
  const scenarioSelect = document.getElementById("scenarioSelect");

  yearSlider.addEventListener("input", updateSimulator);
  monthSelect.addEventListener("change", updateSimulator);
  scenarioSelect.addEventListener("change", updateSimulator);
}

function updateSimulator() {
  const targetYear = parseFloat(document.getElementById("yearSlider").value);
  const targetMonth = parseInt(document.getElementById("monthSelect").value);
  const scenario = document.getElementById("scenarioSelect").value;

  // Exact fractional year
  const t = Math.floor(targetYear) + (targetMonth - 0.5) / 12.0;

  const monthNames = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
  ];
  document.getElementById("targetYearLabel").textContent = `${monthNames[targetMonth - 1]} ${Math.floor(targetYear)} (${t.toFixed(2)})`;

  let evalResult;
  if (scenario === "r3") {
    evalResult = evalR3(t);
  } else if (scenario === "mitigation") {
    // Model aggressive mitigation: growth rate slows linearly towards 0.5 ppm/yr
    const base = evalR4(t);
    const yrsPast2026 = Math.max(t - 2026.7, 0);
    const mitigationDiscount = 0.12 * Math.pow(yrsPast2026, 1.3);
    evalResult = {
      trend: base.trend - mitigationDiscount,
      seasonal: base.seasonal,
      total: base.trend - mitigationDiscount + base.seasonal,
      growthRate: Math.max(base.growthRate - 0.15 * yrsPast2026, 0.4)
    };
  } else if (scenario === "expansion") {
    // Accelerate to 3.5 ppm/yr
    const base = evalR4(t);
    const yrsPast2026 = Math.max(t - 2026.7, 0);
    const boost = 0.08 * Math.pow(yrsPast2026, 1.4);
    evalResult = {
      trend: base.trend + boost,
      seasonal: base.seasonal,
      total: base.trend + boost + base.seasonal,
      growthRate: base.growthRate + 0.1 * yrsPast2026
    };
  } else {
    // Standard R4 status quo
    evalResult = evalR4(t);
  }

  // Horizon for uncertainty estimation (from 2016)
  const h = Math.max(t - 2016.0, 0.1);
  const sigma = Math.sqrt(0.80 * 0.80 + Math.pow(0.24 * h, 2));
  const ciHalf = 1.96 * sigma;

  document.getElementById("simPredicted").textContent = `${evalResult.total.toFixed(2)} ppm`;
  document.getElementById("simTrend").textContent = `${evalResult.trend.toFixed(2)} ppm`;
  document.getElementById("simSeasonal").textContent = `${evalResult.seasonal >= 0 ? "+" : ""}${evalResult.seasonal.toFixed(2)} ppm`;
  document.getElementById("simGrowthRate").textContent = `${evalResult.growthRate.toFixed(2)} ppm/yr`;
  document.getElementById("simCi").textContent = `[${(evalResult.total - ciHalf).toFixed(2)}, ${(evalResult.total + ciHalf).toFixed(2)}] ppm (±${ciHalf.toFixed(2)})`;
}

// Export CSV Feature
function setupExportButton() {
  const btn = document.getElementById("exportCsvBtn");
  btn.addEventListener("click", () => {
    if (!globalData || !globalData.forecast) return;
    let csv = "date,fractional_year,r4_predicted_ppm,r4_trend_ppm,r4_ci_lower_ppm,r4_ci_upper_ppm,error_bar_ppm,r3_predicted_ppm\n";
    globalData.forecast.forEach(r => {
      csv += `${r.date},${r.t},${r.r4_pred},${r.r4_trend},${r.r4_ci_lower},${r.r4_ci_upper},${r.error_bar},${r.r3_pred}\n`;
    });

    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.setAttribute("href", url);
    link.setAttribute("download", "keeling_curve_2035_forecast.csv");
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  });
}

function initFallbackMode() {
  console.log("Running in static fallback mode.");
}
