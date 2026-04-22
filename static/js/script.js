(function () {
  function $(id) {
    return document.getElementById(id);
  }

  function showAlert(message, type) {
    const alertBox = $("alertBox");
    if (!alertBox) {
      return;
    }

    alertBox.classList.remove("hidden", "alert-success", "alert-error");
    alertBox.textContent = message;
    alertBox.classList.add(type === "success" ? "alert-success" : "alert-error");
  }

  function hideAlert() {
    const alertBox = $("alertBox");
    if (alertBox) {
      alertBox.classList.add("hidden");
      alertBox.textContent = "";
    }
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("theme", theme);
  }

  function initThemeToggle() {
    const toggle = $("themeToggle");
    const savedTheme = localStorage.getItem("theme") || "light";
    applyTheme(savedTheme);

    if (toggle) {
      toggle.addEventListener("click", function () {
        const current = document.documentElement.getAttribute("data-theme") || "light";
        applyTheme(current === "light" ? "dark" : "light");
      });
    }
  }

  function initPredictionForm() {
    const form = $("predictForm");
    if (!form) {
      return;
    }

    const tenureSlider = $("tenureSlider");
    const tenureValue = $("tenureValue");
    const spinner = $("loadingSpinner");
    const resultCard = $("resultCard");
    const resultText = $("resultText");
    const probText = $("probText");
    const modelText = $("modelText");
    const downloadBtn = $("downloadReport");

    if (tenureSlider && tenureValue) {
      tenureSlider.addEventListener("input", function () {
        tenureValue.textContent = tenureSlider.value;
      });
    }

    let latestResult = null;

    form.addEventListener("submit", async function (event) {
      event.preventDefault();
      hideAlert();

      spinner.classList.remove("hidden");

      const formData = new FormData(form);
      const payload = Object.fromEntries(formData.entries());

      try {
        const response = await fetch("/api/predict", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify(payload),
        });

        const data = await response.json();
        if (!response.ok || !data.success) {
          throw new Error(data.error || "Prediction failed.");
        }

        latestResult = data.result;

        resultCard.classList.remove("hidden");
        resultText.textContent = data.result.prediction;
        probText.textContent = "Probability: " + data.result.probability + "%";
        modelText.textContent = "Model: " + data.result.model;

        resultText.classList.remove("result-safe", "result-risk");
        if (data.result.prediction === "Churn Risk") {
          resultText.classList.add("result-risk");
        } else {
          resultText.classList.add("result-safe");
        }

        downloadBtn.classList.remove("hidden");
        showAlert("Prediction completed successfully.", "success");
      } catch (error) {
        showAlert(error.message || "Something went wrong.", "error");
      } finally {
        spinner.classList.add("hidden");
      }
    });

    if (downloadBtn) {
      downloadBtn.addEventListener("click", function () {
        if (!latestResult) {
          return;
        }

        // Browser-friendly report export that opens as printable content.
        const reportHtml = `
          <html>
          <head><title>Churn Prediction Report</title></head>
          <body style="font-family: Arial, sans-serif; padding: 24px;">
            <h2>Customer Churn Prediction Report</h2>
            <p><strong>Prediction:</strong> ${latestResult.prediction}</p>
            <p><strong>Probability:</strong> ${latestResult.probability}%</p>
            <p><strong>Model:</strong> ${latestResult.model}</p>
            <p><strong>Generated:</strong> ${new Date().toLocaleString()}</p>
          </body>
          </html>
        `;

        const reportWindow = window.open("", "_blank");
        reportWindow.document.write(reportHtml);
        reportWindow.document.close();
        reportWindow.focus();
        reportWindow.print();
      });
    }
  }

  async function initDashboard() {
    const pieCanvas = $("churnPie");
    if (!pieCanvas || typeof Chart === "undefined") {
      return;
    }

    try {
      const response = await fetch("/api/dashboard-data");
      const payload = await response.json();
      if (!response.ok || !payload.success) {
        throw new Error(payload.error || "Failed to load dashboard data.");
      }

      const data = payload.data;

      new Chart(pieCanvas, {
        type: "pie",
        data: {
          labels: data.churn_distribution.labels,
          datasets: [
            {
              data: data.churn_distribution.values,
              backgroundColor: ["#63d9a0", "#ff8ca0"],
              borderWidth: 0,
            },
          ],
        },
      });

      new Chart($("importanceBar"), {
        type: "bar",
        data: {
          labels: data.feature_importance.map((item) => item.feature),
          datasets: [
            {
              label: "Importance",
              data: data.feature_importance.map((item) => item.importance),
              backgroundColor: "rgba(95, 123, 255, 0.75)",
              borderRadius: 8,
            },
          ],
        },
        options: {
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
          },
          scales: {
            x: {
              ticks: { maxRotation: 65, minRotation: 30 },
            },
          },
        },
      });

      new Chart($("chargesLine"), {
        type: "line",
        data: {
          labels: data.monthly_charges_vs_churn.labels,
          datasets: [
            {
              label: "Churn Rate",
              data: data.monthly_charges_vs_churn.values,
              borderColor: "#ff8da8",
              backgroundColor: "rgba(255, 141, 168, 0.2)",
              fill: true,
              tension: 0.35,
              pointRadius: 3,
            },
          ],
        },
        options: {
          maintainAspectRatio: false,
          scales: {
            y: {
              min: 0,
              max: 1,
              ticks: {
                callback: function (val) {
                  return Math.round(val * 100) + "%";
                },
              },
            },
          },
        },
      });

      const metricsPanel = $("metricsPanel");
      const bestModel = data.model_metrics.best_model;
      const metrics = data.model_metrics.all_models[bestModel];

      if (metricsPanel && metrics) {
        metricsPanel.innerHTML = `
          <h3>Best Model: ${bestModel}</h3>
          <div class="metrics-list">
            <div class="metric-pill"><strong>Accuracy</strong><br>${(metrics.accuracy * 100).toFixed(2)}%</div>
            <div class="metric-pill"><strong>Precision</strong><br>${(metrics.precision * 100).toFixed(2)}%</div>
            <div class="metric-pill"><strong>Recall</strong><br>${(metrics.recall * 100).toFixed(2)}%</div>
            <div class="metric-pill"><strong>F1-Score</strong><br>${(metrics.f1_score * 100).toFixed(2)}%</div>
            <div class="metric-pill"><strong>ROC-AUC</strong><br>${(metrics.roc_auc * 100).toFixed(2)}%</div>
          </div>
        `;
      }
    } catch (error) {
      const metricsPanel = $("metricsPanel");
      if (metricsPanel) {
        metricsPanel.innerHTML = "<p>Unable to load dashboard data right now.</p>";
      }
    }
  }

  initThemeToggle();
  initPredictionForm();
  initDashboard();
})();
