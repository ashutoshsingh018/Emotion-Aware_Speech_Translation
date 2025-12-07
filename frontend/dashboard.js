let socket;
let audioContext, processor, microphone;
let isStreaming = false;

// UI elements
const transcriptDiv = document.getElementById("transcript");
const translationDiv = document.getElementById("translation");
const emotionDiv = document.getElementById("emotion");
const sentimentDiv = document.getElementById("sentiment");
const summaryDiv = document.getElementById("summary");
const suggestionDiv = document.getElementById("suggestion");
const startBtn = document.getElementById("startBtn");

startBtn.onclick = toggleStreaming;

// Sentiment timeline chart
const ctx = document.getElementById("sentChart");
const chart = new Chart(ctx, {
  type: "line",
  data: {
    labels: [],
    datasets: [
      {
        label: "Sentiment Score",
        data: [],
        borderColor: "rgba(42, 79, 255, 1)",
        backgroundColor: "rgba(42, 79, 255, 0.2)",
        borderWidth: 2,
        tension: 0.4,
      },
    ],
  },
  options: {
    responsive: true,
    scales: {
      y: { 
        beginAtZero: false,
        min: -100,
        max: 100
      },
    },
  },
});

function autoScroll(el) {
  el.scrollTop = el.scrollHeight;
}

// Convert Float32 → 16-bit PCM
function floatTo16BitPCM(float32Array) {
  const buffer = new ArrayBuffer(float32Array.length * 2);
  const view = new DataView(buffer);
  let index = 0;

  for (let i = 0; i < float32Array.length; i++, index += 2) {
    let s = Math.max(-1, Math.min(1, float32Array[i]));
    view.setInt16(index, s * 0x7fff, true);
  }
  return buffer;
}

// Toggle streaming on/off
function toggleStreaming() {
  if (isStreaming) {
    stopStreaming();
  } else {
    startStreaming();
  }
}

// STOP STREAMING
function stopStreaming() {
  console.log("Stopping streaming...");
  
  if (processor) {
    processor.disconnect();
    processor = null;
  }
  
  if (microphone) {
    microphone.disconnect();
    microphone = null;
  }
  
  if (audioContext) {
    audioContext.close();
    audioContext = null;
  }
  
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.close();
  }
  
  isStreaming = false;
  startBtn.textContent = "Start Streaming";
  startBtn.style.background = "linear-gradient(135deg, #2a4fff, #1d39d8)";
}

// START STREAMING
async function startStreaming() {
  console.log("Starting streaming...");
  
  // Reset UI
  transcriptDiv.innerHTML = "";
  translationDiv.innerHTML = "";
  emotionDiv.innerHTML = "--";
  sentimentDiv.innerHTML = "--";
  summaryDiv.innerHTML = "";
  suggestionDiv.innerHTML = "";
  chart.data.labels = [];
  chart.data.datasets[0].data = [];
  chart.update();

  // 1. WebSocket connection
  socket = new WebSocket("ws://127.0.0.1:8000/stream");

  socket.onopen = () => {
    console.log("✅ WebSocket connected to backend");
    startBtn.textContent = "Stop Streaming";
    startBtn.style.background = "linear-gradient(135deg, #ff4444, #cc0000)";
    isStreaming = true;
  };

  socket.onerror = (e) => {
    console.error("❌ WebSocket error:", e);
    alert("WebSocket connection failed. Is the backend running on localhost:8000?");
    stopStreaming();
  };

  socket.onclose = () => {
    console.log("🔌 WebSocket closed");
    stopStreaming();
  };

  // Handle messages from backend
  socket.onmessage = (event) => {
    try {
      let data = JSON.parse(event.data);
      console.log("📨 Received:", data);

      if (data.transcript) {
        transcriptDiv.innerHTML += data.transcript + " ";
        autoScroll(transcriptDiv);
      }
      
      if (data.translation) {
        translationDiv.innerHTML = data.translation;
      }
      
      if (data.emotion) {
        emotionDiv.innerHTML = data.emotion;
      }
      
      if (data.sentiment !== undefined && data.sentiment !== null) {
        sentimentDiv.innerHTML = data.sentiment.toFixed(2);
        chart.data.labels.push(chart.data.labels.length + 1);
        chart.data.datasets[0].data.push(data.sentiment);
        chart.update();
      }
      
      if (data.summary) {
        summaryDiv.innerHTML = data.summary;
      }
      
      if (data.agent_suggestion) {
        suggestionDiv.innerHTML = data.agent_suggestion.replace(/\n/g, "<br>");
      }
    } catch (err) {
      console.error("Error parsing message:", err);
    }
  };

  // 2. Microphone access
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ 
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        sampleRate: 16000
      } 
    });
    
    audioContext = new (window.AudioContext || window.webkitAudioContext)({
      sampleRate: 16000
    });
    
    microphone = audioContext.createMediaStreamSource(stream);
    processor = audioContext.createScriptProcessor(4096, 1, 1);

    microphone.connect(processor);
    processor.connect(audioContext.destination);

    // 3. Capture audio chunks and send to backend
    processor.onaudioprocess = (event) => {
      if (!isStreaming || socket.readyState !== WebSocket.OPEN) {
        return;
      }
      
      const floatData = event.inputBuffer.getChannelData(0);
      const pcm16 = floatTo16BitPCM(floatData);
      socket.send(pcm16);
    };

    console.log("🎤 Microphone streaming started");
    
  } catch (error) {
    console.error("❌ Microphone error:", error);
    alert("Microphone permission denied! Please enable microphone access.");
    stopStreaming();
    return;
  }
}