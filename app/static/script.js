// mnist-digit-recognition/app/static/script.js
class MNISTApp {
  constructor() {
    this.canvas = document.getElementById("drawingCanvas");
    this.ctx = this.canvas.getContext("2d");
    this.previewCanvas = document.getElementById("previewCanvas");
    this.previewCtx = this.previewCanvas.getContext("2d");
    this.chart = null;

    this.drawingHistory = [];
    this.historyIndex = -1;
    this.drawing = false;
    this.lastX = 0;
    this.lastY = 0;

    this.initialize();
    this.bindEvents();
    this.testConnection();
  }

  initialize() {
    console.log("🚀 MNIST Digit Recognition App Initializing...");

    // Initialize canvas
    this.initCanvas();

    // Initialize chart
    this.initChart();

    // Show initial state
    this.showInitialState();

    // Load model info
    this.loadModelInfo();

    console.log("✅ App initialized successfully");
  }

  initCanvas() {
    // Set canvas background
    this.ctx.fillStyle = "white";
    this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);

    // Set drawing properties
    this.ctx.lineWidth = 25;
    this.ctx.lineCap = "round";
    this.ctx.lineJoin = "round";
    this.ctx.strokeStyle = "#000000";
    this.ctx.globalAlpha = 1.0;
    this.ctx.globalCompositeOperation = "source-over";

    // Initialize preview canvas
    this.previewCtx.fillStyle = "#000000";
    this.previewCtx.fillRect(
      0,
      0,
      this.previewCanvas.width,
      this.previewCanvas.height
    );

    // Save initial state
    this.saveState();

    console.log("✅ Canvas initialized with 25px brush");
  }

  initChart() {
    const ctx = document.getElementById("confidenceChart").getContext("2d");

    this.chart = new Chart(ctx, {
      type: "bar",
      data: {
        labels: ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
        datasets: [
          {
            label: "Confidence %",
            data: Array(10).fill(0),
            backgroundColor: "#4361ee",
            borderColor: "#3a56d4",
            borderWidth: 1,
            borderRadius: 5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            beginAtZero: true,
            max: 100,
            ticks: {
              callback: function (value) {
                return value + "%";
              },
            },
          },
        },
        plugins: {
          legend: {
            display: false,
          },
          tooltip: {
            callbacks: {
              label: function (context) {
                return `Digit ${context.label}: ${context.parsed.y.toFixed(
                  1
                )}%`;
              },
            },
          },
        },
      },
    });
  }

  bindEvents() {
    // Canvas events
    this.canvas.addEventListener("mousedown", this.startDrawing.bind(this));
    this.canvas.addEventListener("mousemove", this.draw.bind(this));
    this.canvas.addEventListener("mouseup", this.stopDrawing.bind(this));
    this.canvas.addEventListener("mouseout", this.stopDrawing.bind(this));

    // Touch events for mobile
    this.canvas.addEventListener(
      "touchstart",
      this.handleTouchStart.bind(this)
    );
    this.canvas.addEventListener("touchmove", this.handleTouchMove.bind(this));
    this.canvas.addEventListener("touchend", this.stopDrawing.bind(this));

    // Control events
    document
      .getElementById("clearBtn")
      .addEventListener("click", this.clearCanvas.bind(this));
    document
      .getElementById("quickClearBtn")
      .addEventListener("click", this.clearCanvas.bind(this));
    document
      .getElementById("predictBtn")
      .addEventListener("click", this.predictDigit.bind(this));
    document
      .getElementById("undoBtn")
      .addEventListener("click", this.undo.bind(this));
    document
      .getElementById("redoBtn")
      .addEventListener("click", this.redo.bind(this));
    document
      .getElementById("autoDrawBtn")
      .addEventListener("click", this.autoDraw.bind(this));
    document
      .getElementById("saveImageBtn")
      .addEventListener("click", this.saveDrawing.bind(this));

    // Brush controls
    document
      .getElementById("brushSize")
      .addEventListener("input", this.updateBrushSize.bind(this));
    document
      .getElementById("brushColor")
      .addEventListener("input", this.updateBrushColor.bind(this));
    document
      .getElementById("brushOpacity")
      .addEventListener("input", this.updateBrushOpacity.bind(this));

    // Color presets
    document.querySelectorAll(".color-preset").forEach((preset) => {
      preset.addEventListener("click", (e) => {
        const color = e.target.dataset.color;
        document.getElementById("brushColor").value = color;
        document.getElementById("brushColorValue").textContent = color;
        this.ctx.strokeStyle = color;

        // Update active preset
        document
          .querySelectorAll(".color-preset")
          .forEach((p) => p.classList.remove("active"));
        e.target.classList.add("active");
      });
    });

    // Drawing mode
    document.querySelectorAll('input[name="drawingMode"]').forEach((radio) => {
      radio.addEventListener("change", (e) => {
        if (e.target.value === "erase") {
          this.ctx.globalCompositeOperation = "destination-out";
          this.ctx.lineWidth = 30;
        } else {
          this.ctx.globalCompositeOperation = "source-over";
          this.ctx.lineWidth = document.getElementById("brushSize").value;
        }
      });
    });

    // Upload events
    document
      .getElementById("uploadImageBtn")
      .addEventListener("click", this.toggleUploadSection.bind(this));
    document
      .getElementById("fileInput")
      .addEventListener("change", this.handleFileSelect.bind(this));
    document
      .getElementById("predictUploadBtn")
      .addEventListener("click", this.predictFromUpload.bind(this));
    document
      .getElementById("removePreviewBtn")
      .addEventListener("click", this.removePreview.bind(this));
    document
      .getElementById("useAsDrawingBtn")
      .addEventListener("click", this.useUploadAsDrawing.bind(this));

    // Drop area events
    const dropArea = document.getElementById("dropArea");
    dropArea.addEventListener("dragover", this.handleDragOver.bind(this));
    dropArea.addEventListener("drop", this.handleDrop.bind(this));
    dropArea.addEventListener("click", () =>
      document.getElementById("fileInput").click()
    );

    // Other buttons
    document
      .getElementById("testConnectionBtn")
      .addEventListener("click", this.testConnection.bind(this));
    document
      .getElementById("retryBtn")
      .addEventListener("click", this.retryPrediction.bind(this));
    document
      .getElementById("refreshBtn")
      .addEventListener("click", this.refreshModel.bind(this));
    document
      .getElementById("clearAllBtn")
      .addEventListener("click", this.clearAll.bind(this));
    document
      .getElementById("showTipsBtn")
      .addEventListener("click", this.showTips.bind(this));

    // Navigation links
    document.querySelectorAll(".nav-link").forEach((link) => {
      link.addEventListener("click", (e) => {
        e.preventDefault();
        const target = e.target.getAttribute("href");
        if (target.startsWith("#")) {
          document.querySelector(target).scrollIntoView({ behavior: "smooth" });
        }
      });
    });

    // Keyboard shortcuts
    document.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey) {
        if (e.key === "z" || e.key === "Z") {
          e.preventDefault();
          this.undo();
        } else if (e.key === "y" || e.key === "Y") {
          e.preventDefault();
          this.redo();
        }
      } else if (e.key === "Enter") {
        e.preventDefault();
        this.predictDigit();
      } else if (e.key === "Escape") {
        this.clearCanvas();
      } else if (e.key === " ") {
        e.preventDefault();
        this.autoDraw();
      }
    });
  }

  // Drawing Methods
  startDrawing(e) {
    this.drawing = true;
    const pos = this.getPosition(e);
    [this.lastX, this.lastY] = [pos.x, pos.y];

    this.ctx.beginPath();
    this.ctx.moveTo(this.lastX, this.lastY);

    // Save state when starting to draw
    this.saveState();
  }

  draw(e) {
    if (!this.drawing) return;

    e.preventDefault();
    const pos = this.getPosition(e);

    this.ctx.lineTo(pos.x, pos.y);
    this.ctx.stroke();

    [this.lastX, this.lastY] = [pos.x, pos.y];
  }

  stopDrawing() {
    if (this.drawing) {
      this.drawing = false;
      this.ctx.beginPath();

      // Update preview after drawing
      this.updatePreview();
    }
  }

  getPosition(e) {
    const rect = this.canvas.getBoundingClientRect();
    let x, y;

    if (e.type.includes("touch")) {
      x = e.touches[0].clientX - rect.left;
      y = e.touches[0].clientY - rect.top;
    } else {
      x = e.clientX - rect.left;
      y = e.clientY - rect.top;
    }

    return { x, y };
  }

  handleTouchStart(e) {
    e.preventDefault();
    this.startDrawing(e.touches[0]);
  }

  handleTouchMove(e) {
    e.preventDefault();
    if (this.drawing) {
      this.draw(e.touches[0]);
    }
  }

  // Canvas Controls
  updateBrushSize(e) {
    const size = e.target.value;
    this.ctx.lineWidth = size;
    document.getElementById("brushSizeValue").textContent = size + "px";

    // Update size preview
    const sizeDot = document.querySelector(".size-dot");
    sizeDot.style.width = size + "px";
    sizeDot.style.height = size + "px";
  }

  updateBrushColor(e) {
    const color = e.target.value;
    this.ctx.strokeStyle = color;
    document.getElementById("brushColorValue").textContent = color;

    // Update active preset
    document.querySelectorAll(".color-preset").forEach((p) => {
      p.classList.remove("active");
      if (p.dataset.color === color) {
        p.classList.add("active");
      }
    });
  }

  updateBrushOpacity(e) {
    const opacity = e.target.value;
    this.ctx.globalAlpha = opacity / 100;
    document.getElementById("brushOpacityValue").textContent = opacity + "%";
  }

  // History Management
  saveState() {
    // Save current canvas state to history
    const state = this.canvas.toDataURL();
    this.drawingHistory = this.drawingHistory.slice(0, this.historyIndex + 1);
    this.drawingHistory.push(state);
    this.historyIndex++;

    // Update preview
    this.updatePreview();
  }

  undo() {
    if (this.historyIndex > 0) {
      this.historyIndex--;
      this.restoreState();
      this.showToast("Undo action", "info");
    }
  }

  redo() {
    if (this.historyIndex < this.drawingHistory.length - 1) {
      this.historyIndex++;
      this.restoreState();
      this.showToast("Redo action", "info");
    }
  }

  restoreState() {
    const img = new Image();
    img.onload = () => {
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
      this.ctx.drawImage(img, 0, 0);
      this.updatePreview();
    };
    img.src = this.drawingHistory[this.historyIndex];
  }

  updatePreview() {
    // Create a 28x28 preview of what the model will see
    const tempCanvas = document.createElement("canvas");
    tempCanvas.width = 28;
    tempCanvas.height = 28;
    const tempCtx = tempCanvas.getContext("2d");

    // Draw canvas content to temp canvas
    tempCtx.drawImage(this.canvas, 0, 0, 28, 28);

    // Invert colors (MNIST format)
    const imageData = tempCtx.getImageData(0, 0, 28, 28);
    const data = imageData.data;

    for (let i = 0; i < data.length; i += 4) {
      // Invert RGB
      data[i] = 255 - data[i]; // R
      data[i + 1] = 255 - data[i + 1]; // G
      data[i + 2] = 255 - data[i + 2]; // B
      // Alpha stays the same
    }

    tempCtx.putImageData(imageData, 0, 0);

    // Scale up for preview display (56x56)
    this.previewCtx.imageSmoothingEnabled = false;
    this.previewCtx.clearRect(
      0,
      0,
      this.previewCanvas.width,
      this.previewCanvas.height
    );
    this.previewCtx.drawImage(
      tempCanvas,
      0,
      0,
      this.previewCanvas.width,
      this.previewCanvas.height
    );
  }

  clearCanvas() {
    this.initCanvas();
    this.showToast("Canvas cleared", "success");
    this.showInitialState();
  }

  autoDraw() {
    // Draw a test digit (0)
    this.clearCanvas();

    // Draw a perfect circle
    this.ctx.beginPath();
    this.ctx.arc(200, 200, 100, 0, Math.PI * 2);
    this.ctx.stroke();

    this.saveState();
    this.showToast('Test digit "0" drawn', "success");
  }

  saveDrawing() {
    const link = document.createElement("a");
    link.download = `mnist-digit-${new Date().getTime()}.png`;
    link.href = this.canvas.toDataURL("image/png");
    link.click();

    this.showToast("Drawing saved!", "success");
  }

  // Upload Methods
  toggleUploadSection() {
    const uploadSection = document.getElementById("uploadSection");
    uploadSection.classList.toggle("hidden");

    const btn = document.getElementById("uploadImageBtn");
    const icon = btn.querySelector("i");
    if (uploadSection.classList.contains("hidden")) {
      icon.className = "fas fa-cloud-upload-alt";
      btn.innerHTML = '<i class="fas fa-cloud-upload-alt"></i> Upload Image';
    } else {
      icon.className = "fas fa-times";
      btn.innerHTML = '<i class="fas fa-times"></i> Hide Upload';
    }
  }

  handleFileSelect(e) {
    const file = e.target.files[0];
    if (file) {
      this.previewFile(file);
    }
  }

  previewFile(file) {
    if (!file.type.match("image.*")) {
      this.showToast("Please select an image file", "error");
      return;
    }

    if (file.size > 5 * 1024 * 1024) {
      // 5MB limit
      this.showToast("File size too large (max 5MB)", "error");
      return;
    }

    const reader = new FileReader();

    reader.onload = (e) => {
      const previewImage = document.getElementById("previewImage");
      previewImage.src = e.target.result;

      document.getElementById("fileName").textContent = file.name;
      document.getElementById("fileSize").textContent = this.formatFileSize(
        file.size
      );
      document.getElementById("filePreview").classList.remove("hidden");

      this.showToast("Image loaded successfully", "success");
    };

    reader.onerror = () => {
      this.showToast("Error reading file", "error");
    };

    reader.readAsDataURL(file);
  }

  formatFileSize(bytes) {
    if (bytes === 0) return "0 Bytes";
    const k = 1024;
    const sizes = ["Bytes", "KB", "MB", "GB"];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + " " + sizes[i];
  }

  handleDragOver(e) {
    e.preventDefault();
    e.stopPropagation();
    e.dataTransfer.dropEffect = "copy";
    const dropArea = e.target.closest("#dropArea");
    if (dropArea) {
      dropArea.style.borderColor = "#4361ee";
      dropArea.style.backgroundColor = "#f8f9ff";
    }
  }

  handleDrop(e) {
    e.preventDefault();
    e.stopPropagation();

    const dropArea = e.target.closest("#dropArea");
    if (dropArea) {
      dropArea.style.borderColor = "#4361ee";
      dropArea.style.backgroundColor = "white";
    }

    const file = e.dataTransfer.files[0];
    if (file) {
      this.previewFile(file);
    }
  }

  removePreview() {
    document.getElementById("fileInput").value = "";
    document.getElementById("previewImage").src = "";
    document.getElementById("filePreview").classList.add("hidden");
    document.getElementById("fileName").textContent = "";
    document.getElementById("fileSize").textContent = "";
  }

  useUploadAsDrawing() {
    const previewImage = document.getElementById("previewImage");
    if (!previewImage.src) return;

    // Clear canvas and draw uploaded image
    this.clearCanvas();

    const img = new Image();
    img.onload = () => {
      // Calculate dimensions to fit canvas
      const scale = Math.min(
        this.canvas.width / img.width,
        this.canvas.height / img.height
      );
      const width = img.width * scale;
      const height = img.height * scale;
      const x = (this.canvas.width - width) / 2;
      const y = (this.canvas.height - height) / 2;

      this.ctx.drawImage(img, x, y, width, height);
      this.saveState();
      this.showToast("Uploaded image loaded to canvas", "success");
    };
    img.src = previewImage.src;
  }

  // Prediction Methods
  async predictDigit() {
    // Get canvas data
    const imageData = this.canvas.toDataURL("image/png");

    // Check if canvas has drawing
    const imageDataCheck = this.canvas.toDataURL();
    if (imageDataCheck === this.getBlankCanvasDataURL()) {
      this.showError("Please draw a digit first");
      return;
    }

    // Show loading
    this.showLoading(true);

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ image: imageData }),
      });

      const result = await response.json();

      if (result.success) {
        this.displayResults(result);
        this.showToast("Prediction successful!", "success");
      } else {
        this.showError(result.error);
      }
    } catch (error) {
      this.showError(`Connection error: ${error.message}`);
    } finally {
      this.showLoading(false);
    }
  }

  async predictFromUpload() {
    const previewImage = document.getElementById("previewImage");
    if (!previewImage.src) {
      this.showError("Please upload an image first");
      return;
    }

    // Show loading
    this.showLoading(true);

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ image: previewImage.src }),
      });

      const result = await response.json();

      if (result.success) {
        this.displayResults(result);
        this.showToast("Prediction from upload successful!", "success");
      } else {
        this.showError(result.error);
      }
    } catch (error) {
      this.showError(`Connection error: ${error.message}`);
    } finally {
      this.showLoading(false);
    }
  }

  displayResults(result) {
    // Update processing time
    document.getElementById("processingTime").textContent =
      result.processing_time;

    // Update main prediction
    document.getElementById("predictedDigit").textContent = result.prediction;
    document.getElementById(
      "confidenceValue"
    ).textContent = `${result.confidence}%`;

    // Update confidence bar
    const confidenceFill = document.getElementById("confidenceFill");
    confidenceFill.style.width = `${result.confidence}%`;

    // Update message
    const messageDiv = document.getElementById("predictionMessage");
    messageDiv.textContent = result.message;
    messageDiv.style.display = "block";

    // Update chart
    this.updateChart(result.probabilities);

    // Update top predictions
    this.updateTopPredictions(result.top_predictions);

    // Switch to results view
    this.showResultsState();
  }

  updateChart(probabilities) {
    this.chart.data.datasets[0].data = probabilities;
    this.chart.update();
  }

  updateTopPredictions(topPredictions) {
    const container = document.getElementById("topPredictionsList");
    container.innerHTML = "";

    topPredictions.forEach((pred, index) => {
      const item = document.createElement("div");
      item.className = "prediction-item";

      const medal = ["🥇", "🥈", "🥉"][index] || "🏅";

      item.innerHTML = `
                <div class="prediction-digit-small">${pred.digit}</div>
                <div class="prediction-confidence">${pred.confidence}%</div>
                <div style="font-size: 1.5rem; margin-top: 0.5rem;">${medal}</div>
            `;

      container.appendChild(item);
    });
  }

  // UI State Management
  showInitialState() {
    document.getElementById("initialState").classList.remove("hidden");
    document.getElementById("resultsState").classList.add("hidden");
    document.getElementById("errorState").classList.add("hidden");
  }

  showResultsState() {
    document.getElementById("initialState").classList.add("hidden");
    document.getElementById("resultsState").classList.remove("hidden");
    document.getElementById("errorState").classList.add("hidden");
  }

  showError(message) {
    document.getElementById("errorTitle").textContent = "Prediction Failed";
    document.getElementById("errorMessage").textContent = message;

    document.getElementById("initialState").classList.add("hidden");
    document.getElementById("resultsState").classList.add("hidden");
    document.getElementById("errorState").classList.remove("hidden");
  }

  showLoading(show) {
    const loadingIndicator = document.getElementById("loadingIndicator");
    const predictBtn = document.getElementById("predictBtn");

    if (show) {
      loadingIndicator.classList.remove("hidden");
      predictBtn.disabled = true;
      predictBtn.innerHTML =
        '<i class="fas fa-spinner fa-spin"></i> Predicting...';
    } else {
      loadingIndicator.classList.add("hidden");
      predictBtn.disabled = false;
      predictBtn.innerHTML =
        '<i class="fas fa-brain"></i> <span class="btn-text">Predict Digit</span> <span class="btn-hint">(Press Enter)</span>';
    }
  }

  // Utility Methods
  getBlankCanvasDataURL() {
    const tempCanvas = document.createElement("canvas");
    tempCanvas.width = this.canvas.width;
    tempCanvas.height = this.canvas.height;
    const tempCtx = tempCanvas.getContext("2d");
    tempCtx.fillStyle = "white";
    tempCtx.fillRect(0, 0, tempCanvas.width, tempCanvas.height);
    return tempCanvas.toDataURL();
  }

  async testConnection() {
    try {
      const response = await fetch("/test-connection");
      const data = await response.json();

      if (data.success) {
        this.showToast(
          `✅ Connected to server | Model: ${
            data.model_loaded ? "Loaded" : "Not Loaded"
          }`,
          "success"
        );
      } else {
        this.showToast("❌ Server connection failed", "error");
      }
    } catch (error) {
      this.showToast(`❌ Connection error: ${error.message}`, "error");
    }
  }

  async loadModelInfo() {
    try {
      const response = await fetch("/model-info");
      const data = await response.json();

      if (data.success) {
        document.getElementById(
          "modelAccuracy"
        ).textContent = `${data.accuracy}%`;
      }
    } catch (error) {
      console.error("Failed to load model info:", error);
    }
  }

  retryPrediction() {
    this.showInitialState();
  }

  refreshModel() {
    this.showToast("Refreshing model connection...", "success");
    this.testConnection();
    this.loadModelInfo();
  }

  clearAll() {
    this.clearCanvas();
    this.removePreview();
    this.showInitialState();
    this.showToast("All cleared!", "success");
  }

  showTips() {
    this.showToast(
      "💡 Tip: Draw THICK, DARK digits that fill most of the canvas for best results!",
      "info"
    );
  }

  showToast(message, type = "info") {
    const container = document.getElementById("toastContainer");

    const toast = document.createElement("div");
    toast.className = `toast ${type}`;

    const icon = type === "success" ? "✅" : type === "error" ? "❌" : "ℹ️";

    toast.innerHTML = `
            <span class="toast-icon">${icon}</span>
            <span class="toast-message">${message}</span>
        `;

    container.appendChild(toast);

    // Remove toast after 5 seconds
    setTimeout(() => {
      toast.style.animation = "toastSlideIn 0.3s ease reverse";
      setTimeout(() => {
        if (container.contains(toast)) {
          container.removeChild(toast);
        }
      }, 300);
    }, 5000);
  }
}

// Initialize app when DOM is loaded
document.addEventListener("DOMContentLoaded", () => {
  window.app = new MNISTApp();
  console.log('🎯 MNIST App ready! Draw a digit and click "Predict"');
});
