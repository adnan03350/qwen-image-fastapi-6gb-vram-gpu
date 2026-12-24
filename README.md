<p align="center"><img src="docs/images/banner.png" alt="Qwen-Image FastAPI Server for 6GB VRAM GPUs"></p>

# Qwen-Image FastAPI Server for 6GB VRAM GPUs

Run Qwen-Image text-to-image locally on a 6GB VRAM GPU. FastAPI server with Nunchaku INT4 and a web dashboard.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white) ![Diffusers](https://img.shields.io/badge/Diffusers-FFD21E?style=flat&logo=huggingface&logoColor=black)


Production-ready local text-to-image generation server powered by **Qwen-Image** with **Nunchaku INT4 SVDQ acceleration**, specifically optimized for **NVIDIA GeForce RTX 4050 6GB VRAM** to achieve **10–15 seconds generation speed** with commercial-grade mobile app REST API endpoints.

---

## ⚡ Performance Benchmark (RTX 4050 Laptop GPU 6GB)

| Resolution | Steps | CFG Scale | Generation Time | Output Quality | VRAM Usage |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **512 × 512 (1:1)** | **12** | **3.5** | **~10 – 14 seconds** | **Photorealistic / Crisp** | **~4.8 GB** |
| **512 × 768 (9:16 Story)** | **12** | **3.5** | **~14 – 18 seconds** | **High Fidelity Portrait** | **~5.2 GB** |
| **768 × 512 (16:9 Landscape)**| **12** | **3.5** | **~14 – 18 seconds** | **Cinematic Banner** | **~5.2 GB** |
| 512 × 512 (1:1) | 16 | 3.5 | ~16 – 20 seconds | Ultra-Fine Detail | ~4.8 GB |

---

## 🚀 Quick Start

### 1. Verify GPU Setup
```powershell
python test_gpu.py
```

### 2. Start the FastAPI Server
```powershell
python -m app.main
```
The server will boot and pre-warm the Qwen-Image pipeline on `http://0.0.0.0:8765`.

- **Web Dashboard**: [http://127.0.0.1:8765](http://127.0.0.1:8765)
- **Interactive Swagger Docs**: [http://127.0.0.1:8765/docs](http://127.0.0.1:8765/docs)
- **ReDoc Documentation**: [http://127.0.0.1:8765/redoc](http://127.0.0.1:8765/redoc)

---

## 📱 Mobile App Integration Guide

### 1. Direct REST Endpoint (`POST /api/v1/generate`)

#### **Flutter (Dart)**
```dart
import 'dart:convert';
import 'package:http/http.dart' as http;

Future<String?> generateAiImage(String prompt) async {
  final url = Uri.parse('http://YOUR_SERVER_IP:8765/api/v1/generate');
  final response = await http.post(
    url,
    headers: {
      'Content-Type': 'application/json',
      // 'X-API-Key': 'your_secret_key', // If configured in .env
    },
    body: jsonEncode({
      'prompt': prompt,
      'style_preset': 'photorealistic', // Options: 'photorealistic', 'anime', 'cinematic', '3d_render', 'cyberpunk', 'logo_design'
      'num_inference_steps': 12,
      'width': 512,
      'height': 512,
      'response_format': 'url', // Or 'b64_json' for direct base64
    }),
  );

  if (response.statusCode == 200) {
    final data = jsonDecode(response.body);
    return data['image_url']; // Direct URL e.g. http://YOUR_SERVER_IP:8765/outputs/qwen_20260815_abc123.png
  } else {
    throw Exception('Generation failed: ${response.body}');
  }
}
```

---

#### **React Native (TypeScript / JavaScript)**
```typescript
import axios from 'axios';

export const generateImage = async (prompt: string): Promise<string> => {
  const response = await axios.post('http://YOUR_SERVER_IP:8765/api/v1/generate', {
    prompt: prompt,
    style_preset: 'photorealistic',
    num_inference_steps: 12,
    width: 512,
    height: 512,
    response_format: 'url',
  });

  return response.data.image_url;
};
```

---

#### **iOS (Swift - URLSession)**
```swift
import Foundation

struct GenerateResponse: Codable {
    let success: Bool
    let image_url: String?
    let elapsed_seconds: Double
}

func generateImage(prompt: String) async throws -> String {
    let url = URL(string: "http://YOUR_SERVER_IP:8765/api/v1/generate")!
    var request = URLRequest(url: url)
    request.httpMethod = "POST"
    request.setValue("application/json", forHTTPHeaderField: "Content-Type")

    let body: [String: Any] = [
        "prompt": prompt,
        "style_preset": "photorealistic",
        "num_inference_steps": 12,
        "width": 512,
        "height": 512,
        "response_format": "url"
    ]
    request.httpBody = try JSONSerialization.data(withJSONObject: body)

    let (data, _) = try await URLSession.shared.data(for: request)
    let result = try JSONDecoder().decode(GenerateResponse.self, from: data)
    return result.image_url ?? ""
}
```

---

#### **Android (Kotlin - OkHttp)**
```kotlin
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject

fun generateImage(prompt: String): String? {
    val client = OkHttpClient()
    val json = JSONObject().apply {
        put("prompt", prompt)
        put("style_preset", "photorealistic")
        put("num_inference_steps", 12)
        put("width", 512)
        put("height", 512)
        put("response_format", "url")
    }

    val request = Request.Builder()
        .url("http://YOUR_SERVER_IP:8765/api/v1/generate")
        .post(json.toString().toRequestBody("application/json".toMediaType()))
        .build()

    val response = client.newCall(request).execute()
    val responseBody = response.body?.string()
    return JSONObject(responseBody ?: "").optString("image_url")
}
```

---

### 2. Live SSE Progress Stream (`GET /api/v1/generate/stream`)

Your mobile app can listen to real-time denoising steps (e.g., Step 1/12, Step 2/12) and display a smooth animated progress bar (0% → 100%):

```json
data: {"event": "progress", "step": 6, "total": 12, "percent": 50, "message": "Generating image (Denoising step 6/12)"}
```

---

### 3. OpenAI DALL-E 3 Standard Compatible Endpoint

If your mobile app already uses OpenAI's official SDK or standard DALL-E format:

```bash
curl -X POST "http://127.0.0.1:8765/v1/images/generations" \
     -H "Content-Type: application/json" \
     -d '{
       "prompt": "A futuristic sports car in cyber city, 8k",
       "size": "512x512",
       "response_format": "url"
     }'
```

---

## 🌐 Public Commercial Deployment (Cloud / Mobile Access)

When deploying for production mobile users outside your local WiFi:

### Option A: Cloudflare Tunnel (Free & Secure)
```powershell
cloudflared tunnel --url http://127.0.0.1:8765
```
You will get a public HTTPS URL (e.g. `https://your-app.trycloudflare.com`) with automated SSL.

### Option B: Ngrok Tunnel
```powershell
ngrok http 8765
```

### Option C: Production VPS / Cloud GPU
Set `API_KEY=your_secure_random_key` in `.env` to enforce `X-API-Key` authentication headers.

---

## 📁 Project Architecture

```
qwen_image/
├── app/
│   ├── main.py          # FastAPI REST API + SSE + OpenAI router
│   ├── generator.py     # Qwen-Image + Nunchaku INT4 inference engine
│   ├── gpu.py           # CUDA telemetry, TF32 & cuDNN tuning
│   ├── config.py        # Settings, presets, and network config
│   ├── utils.py         # Image hashing, paths, timers
│   └── static/
│       └── index.html   # Web tester dashboard with live SSE progress
├── models/
│   └── hf_cache/        # Cached weights (Qwen-Image + Nunchaku INT4)
├── outputs/             # Output PNG images
├── .env                 # Server & Model environment config
├── requirements.txt     # Python ML stack
├── test_gpu.py          # GPU verification script
└── README.md            # Documentation & API integration guide
```

---

## 📄 License
Under Apache-2.0 license terms for Qwen-Image and Nunchaku. Fully compatible with commercial mobile applications.

