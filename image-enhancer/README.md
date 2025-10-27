This is a [Next.js](https://nextjs.org) project bootstrapped with [`create-next-app`](https://nextjs.org/docs/app/api-reference/cli/create-next-app).# 🎨 AI Image Enhancer

## Getting StartedA full-stack web application that leverages AI/ML to provide powerful image enhancement features. Built with **Next.js** (frontend) and **Python FastAPI** (backend) using state-of-the-art computer vision and deep learning models.

First, run the development server:![Tech Stack](https://img.shields.io/badge/Next.js-16.0-black)

![Python](https://img.shields.io/badge/Python-3.9+-blue)

````bash![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)

npm run dev![OpenCV](https://img.shields.io/badge/OpenCV-4.10-red)

# or![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18-orange)

yarn dev

# or## ✨ Features

pnpm dev

# or### 🖼️ Image Processing Capabilities

bun dev

```1. **✨ Image Enhancement**



Open [http://localhost:3000](http://localhost:3000) with your browser to see the result.   - Automatic brightness & contrast adjustment

   - Sharpness enhancement

You can start editing the page by modifying `app/page.tsx`. The page auto-updates as you edit the file.   - Noise reduction using advanced denoising algorithms

   - CLAHE (Contrast Limited Adaptive Histogram Equalization)

This project uses [`next/font`](https://nextjs.org/docs/app/building-your-application/optimizing/fonts) to automatically optimize and load [Geist](https://vercel.com/font), a new font family for Vercel.

2. **🎭 Background Removal**

## Learn More

   - AI-powered background removal using U2-Net model

To learn more about Next.js, take a look at the following resources:   - Clean edge detection

   - Transparent PNG output

- [Next.js Documentation](https://nextjs.org/docs) - learn about Next.js features and API.

- [Learn Next.js](https://nextjs.org/learn) - an interactive Next.js tutorial.3. **🌈 Background Change**



You can check out [the Next.js GitHub repository](https://github.com/vercel/next.js) - your feedback and contributions are welcome!   - Replace with gradient backgrounds

   - Solid color backgrounds

## Deploy on Vercel   - Blurred original background effect

   - Custom color picker

The easiest way to deploy your Next.js app is to use the [Vercel Platform](https://vercel.com/new?utm_medium=default-template&filter=next.js&utm_source=create-next-app&utm_campaign=create-next-app-readme) from the creators of Next.js.

4. **🔧 Dark Spots & Blemish Removal**

Check out our [Next.js deployment documentation](https://nextjs.org/docs/app/building-your-application/deploying) for more details.

   - Automatic dark spot detection
   - AI inpainting for seamless removal
   - Adjustable sensitivity

5. **🎨 Artistic Filters**
   - Cartoon effect
   - Pencil sketch
   - Oil painting style

## 🏗️ Architecture

````

┌─────────────────────────────┐
│ Frontend (Next.js 16) │
│ - React Components │
│ - Tailwind CSS │
│ - Image Upload UI │
│ - Real-time Preview │
└──────────┬──────────────────┘
│ REST API
│ (HTTP/JSON)
┌──────────▼──────────────────┐
│ Backend (Python FastAPI) │
│ - Image Processing API │
│ - OpenCV Operations │
│ - TensorFlow Models │
│ - rembg (U2-Net) │
└──────────┬──────────────────┘
│
┌──────────▼──────────────────┐
│ AI/ML Models & Libraries │
│ - OpenCV │
│ - TensorFlow │
│ - PyTorch │
│ - rembg │
│ - Pillow │
└─────────────────────────────┘

````

## 🚀 Getting Started

### Prerequisites

- **Node.js** 18+ and npm
- **Python** 3.9+
- pip (Python package manager)

### Installation

#### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd image-enhancer
````

#### 2. Setup Frontend (Next.js)

```bash
# Install dependencies
npm install

# Run development server
npm run dev
```

The frontend will be available at `http://localhost:3000`

#### 3. Setup Backend (Python)

```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python -m venv venv

# Activate virtual environment
source venv/bin/activate  # macOS/Linux
# OR
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Run FastAPI server
python main.py
# OR
uvicorn main:app --reload --port 8000
```

The backend API will be available at `http://localhost:8000`

**API Documentation:** `http://localhost:8000/docs`

### 🎯 Quick Start

1. Start both frontend and backend servers
2. Open `http://localhost:3000` in your browser
3. Upload an image
4. Select a feature (Enhance, Remove Background, etc.)
5. Adjust options if needed
6. Click "Apply" to process
7. Download your enhanced image!

## 📁 Project Structure

```
image-enhancer/
├── app/                          # Next.js app directory
│   ├── components/
│   │   └── ImageEnhancer.tsx    # Main UI component
│   ├── page.tsx                 # Home page
│   ├── layout.tsx               # Root layout
│   └── globals.css              # Global styles
├── backend/                      # Python FastAPI backend
│   ├── main.py                  # FastAPI app & endpoints
│   ├── utils/
│   │   └── image_processing.py  # AI/ML processing functions
│   ├── requirements.txt         # Python dependencies
│   └── README.md                # Backend documentation
├── public/                       # Static assets
├── package.json                  # Node dependencies
├── next.config.ts               # Next.js config
├── tailwind.config.ts           # Tailwind config
└── README.md                    # This file
```

## 🛠️ Technologies Used

### Frontend

- **Next.js 16** - React framework with App Router
- **React 19** - UI library
- **TypeScript** - Type safety
- **Tailwind CSS 4** - Styling

### Backend

- **FastAPI** - Modern Python web framework
- **OpenCV** - Computer vision library
- **TensorFlow** - Deep learning framework
- **PyTorch** - ML framework for models
- **rembg** - Background removal (U2-Net)
- **Pillow** - Image manipulation
- **NumPy** - Numerical computations

## 🔮 Future Enhancements

- [ ] **Super-resolution** using ESRGAN/Real-ESRGAN
- [ ] **Object detection** and manipulation
- [ ] **Face enhancement** and beauty filters
- [ ] **Batch processing** multiple images
- [ ] **Image compression** with quality preservation
- [ ] **HDR tone mapping**
- [ ] **Style transfer** (neural style transfer)
- [ ] **User accounts** and image history
- [ ] **Cloud storage** integration
- [ ] **Mobile app** (React Native)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- [U2-Net](https://github.com/xuebinqin/U-2-Net) for background removal
- [OpenCV](https://opencv.org/) for computer vision algorithms
- [FastAPI](https://fastapi.tiangolo.com/) for the backend framework
- [Next.js](https://nextjs.org/) for the frontend framework

---

**Made with ❤️ using AI/ML and modern web technologies**
