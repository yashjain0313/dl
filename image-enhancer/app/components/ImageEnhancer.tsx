"use client";

import { useState } from "react";
import Image from "next/image";

type Feature = {
  id: string;
  name: string;
  description: string;
};

const features: Feature[] = [
  {
    id: "enhance",
    name: "Enhance",
    description: "Natural iPhone-style enhancement",
  },
  {
    id: "remove-bg",
    name: "Remove Background",
    description: "Fast AI background removal",
  },
  {
    id: "change-bg",
    name: "Change Background",
    description: "Replace with color or gradient",
  },
  {
    id: "remove-spots",
    name: "Remove Spots",
    description: "Professional skin healing",
  },
  {
    id: "artistic",
    name: "Artistic Filter",
    description: "Cartoon, Sketch, Oil Painting",
  },
  {
    id: "upscale",
    name: "Upscale 2x",
    description: "AI super-resolution upscaling",
  },
  {
    id: "denoise",
    name: "Denoise",
    description: "Remove noise while preserving detail",
  },
  {
    id: "style-transfer",
    name: "Style Transfer",
    description: "Apply artistic style to image",
  },
  {
    id: "enhance-face",
    name: "Enhance Face",
    description: "AI face beautification",
  },
  {
    id: "gfpgan-enhance",
    name: "GFPGAN Restore",
    description: "Advanced face restoration (SOTA)",
  },
  {
    id: "realesrgan-upscale",
    name: "Real-ESRGAN 4x",
    description: "4x super-resolution upscaling",
  },
  {
    id: "advanced-remove-bg",
    name: "U2-Net Remove BG",
    description: "Advanced background removal",
  },
  {
    id: "color-grade",
    name: "Color Grade",
    description: "Professional color grading",
  },
];

// Color palette for background change
const bgColors = [
  { name: "Ocean Blue", color: "#0EA5E9" },
  { name: "Sunset Orange", color: "#F97316" },
  { name: "Forest Green", color: "#10B981" },
  { name: "Royal Purple", color: "#8B5CF6" },
  { name: "Hot Pink", color: "#EC4899" },
  { name: "Golden Yellow", color: "#F59E0B" },
  { name: "Cool Gray", color: "#6B7280" },
  { name: "Deep Red", color: "#EF4444" },
  { name: "Mint Green", color: "#34D399" },
  { name: "Soft Lavender", color: "#C084FC" },
];

// Artistic filter modes
const artisticFilters = [
  {
    id: "cartoon",
    name: "Cartoon",
    description: "Smooth colors with sharp edges",
    icon: "🎨",
  },
  {
    id: "pencil_sketch",
    name: "Pencil Sketch",
    description: "Classic hand-drawn look",
    icon: "✏️",
  },
  {
    id: "oil_painting",
    name: "Oil Painting",
    description: "Painterly brush strokes",
    icon: "🖌️",
  },
];

// Style transfer styles
const styleTransferStyles = [
  { id: "mosaic", name: "Mosaic", icon: "🎭" },
  { id: "candy", name: "Candy", icon: "🍬" },
  { id: "rain_princess", name: "Rain Princess", icon: "🌧️" },
  { id: "udnie", name: "Udnie", icon: "🎨" },
];

// Color grading LUTs
const colorGradingLuts = [
  { id: "cinematic", name: "Cinematic", description: "Hollywood film look" },
  { id: "vintage", name: "Vintage", description: "Classic retro tones" },
  { id: "warm", name: "Warm", description: "Cozy warm tones" },
  { id: "cool", name: "Cool", description: "Modern cool tones" },
  { id: "vibrant", name: "Vibrant", description: "Punchy saturated colors" },
];

// Upscale scales for Real-ESRGAN
const upscaleScales = [
  { id: 2, name: "2x", description: "Double resolution" },
  { id: 3, name: "3x", description: "Triple resolution" },
  { id: 4, name: "4x", description: "Quadruple resolution" },
];

export default function ImageEnhancer() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>("");
  const [resultUrl, setResultUrl] = useState<string>("");
  const [selectedFeature, setSelectedFeature] = useState<string>("enhance");
  const [loading, setLoading] = useState(false);
  const [selectedBgColor, setSelectedBgColor] = useState<string>(
    bgColors[0].color
  );
  const [selectedArtisticFilter, setSelectedArtisticFilter] = useState<string>(
    artisticFilters[0].id
  );
  const [selectedStyleTransfer, setSelectedStyleTransfer] = useState<string>(
    styleTransferStyles[0].id
  );
  const [selectedColorGrade, setSelectedColorGrade] = useState<string>(
    colorGradingLuts[0].id
  );
  const [selectedUpscaleScale, setSelectedUpscaleScale] = useState<number>(
    upscaleScales[0].id
  );
  const [gfpganWeight, setGfpganWeight] = useState<number>(0.5);

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setResultUrl("");
    }
  };

  const handleProcess = async () => {
    if (!selectedFile) return;

    setLoading(true);

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      // Add parameters based on selected feature
      if (selectedFeature === "change-bg") {
        formData.append("bg_type", "solid");
        formData.append("color1", selectedBgColor);
      } else if (selectedFeature === "artistic") {
        formData.append("filter_type", selectedArtisticFilter);
      } else if (selectedFeature === "style-transfer") {
        formData.append("style", selectedStyleTransfer);
      } else if (selectedFeature === "color-grade") {
        formData.append("lut_type", selectedColorGrade);
      } else if (selectedFeature === "realesrgan-upscale") {
        formData.append("scale", selectedUpscaleScale.toString());
      } else if (selectedFeature === "gfpgan-enhance") {
        formData.append("weight", gfpganWeight.toString());
      }

      const response = await fetch(
        `http://localhost:8000/api/${selectedFeature}`,
        {
          method: "POST",
          body: formData,
        }
      );

      if (!response.ok) {
        throw new Error(`Failed to process image: ${response.statusText}`);
      }

      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      setResultUrl(url);
    } catch (error) {
      console.error("Error processing image:", error);
      alert("Failed to process image. Make sure the backend is running.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-white dark:bg-black text-black dark:text-white">
      <div className="max-w-7xl mx-auto px-4 py-8 sm:px-6 lg:px-8">
        {/* Header */}
        <div className="border-b border-zinc-200 dark:border-zinc-800 pb-8 mb-8">
          <h1 className="text-4xl font-semibold tracking-tight mb-2">
            Image Enhancer
          </h1>
          <p className="text-zinc-600 dark:text-zinc-400">
            Upload an image and select a feature to enhance it
          </p>
        </div>

        <div className="grid lg:grid-cols-3 gap-8">
          {/* Left Column - Features */}
          <div className="lg:col-span-1">
            <div className="sticky top-8">
              <h2 className="text-lg font-medium mb-4">Features</h2>
              <div className="space-y-2">
                {features.map((feature) => (
                  <button
                    key={feature.id}
                    onClick={() => setSelectedFeature(feature.id)}
                    className={`w-full text-left p-4 rounded-lg border transition-colors ${
                      selectedFeature === feature.id
                        ? "bg-black dark:bg-white text-white dark:text-black border-black dark:border-white"
                        : "bg-white dark:bg-black border-zinc-200 dark:border-zinc-800 hover:border-zinc-400 dark:hover:border-zinc-600"
                    }`}
                  >
                    <div className="font-medium">{feature.name}</div>
                    <div
                      className={`text-sm mt-1 ${
                        selectedFeature === feature.id
                          ? "text-zinc-300 dark:text-zinc-700"
                          : "text-zinc-500 dark:text-zinc-500"
                      }`}
                    >
                      {feature.description}
                    </div>
                  </button>
                ))}
              </div>

              {/* Color Palette for Change Background */}
              {selectedFeature === "change-bg" && (
                <div className="mt-6">
                  <h3 className="text-sm font-medium mb-3">
                    Choose Background Color
                  </h3>
                  <div className="grid grid-cols-5 gap-2">
                    {bgColors.map((bg) => (
                      <button
                        key={bg.color}
                        onClick={() => setSelectedBgColor(bg.color)}
                        className={`aspect-square rounded-lg border-2 transition-all hover:scale-110 ${
                          selectedBgColor === bg.color
                            ? "border-black dark:border-white ring-2 ring-offset-2 ring-black dark:ring-white"
                            : "border-zinc-200 dark:border-zinc-800"
                        }`}
                        style={{ backgroundColor: bg.color }}
                        title={bg.name}
                      />
                    ))}
                  </div>
                  <p className="text-xs text-zinc-500 dark:text-zinc-500 mt-2 text-center">
                    {bgColors.find((bg) => bg.color === selectedBgColor)?.name}
                  </p>
                </div>
              )}

              {/* Artistic Filter Modes */}
              {selectedFeature === "artistic" && (
                <div className="mt-6">
                  <h3 className="text-sm font-medium mb-3">
                    Choose Artistic Style
                  </h3>
                  <div className="space-y-2">
                    {artisticFilters.map((filter) => (
                      <button
                        key={filter.id}
                        onClick={() => setSelectedArtisticFilter(filter.id)}
                        className={`w-full text-left p-3 rounded-lg border transition-colors ${
                          selectedArtisticFilter === filter.id
                            ? "bg-black dark:bg-white text-white dark:text-black border-black dark:border-white"
                            : "bg-white dark:bg-black border-zinc-200 dark:border-zinc-800 hover:border-zinc-400 dark:hover:border-zinc-600"
                        }`}
                      >
                        <div className="flex items-center gap-2">
                          <span className="text-xl">{filter.icon}</span>
                          <div className="flex-1">
                            <div className="font-medium text-sm">
                              {filter.name}
                            </div>
                            <div
                              className={`text-xs mt-0.5 ${
                                selectedArtisticFilter === filter.id
                                  ? "text-zinc-300 dark:text-zinc-700"
                                  : "text-zinc-500 dark:text-zinc-500"
                              }`}
                            >
                              {filter.description}
                            </div>
                          </div>
                        </div>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Style Transfer Styles */}
              {selectedFeature === "style-transfer" && (
                <div className="mt-6">
                  <h3 className="text-sm font-medium mb-3">Choose Style</h3>
                  <div className="grid grid-cols-2 gap-2">
                    {styleTransferStyles.map((style) => (
                      <button
                        key={style.id}
                        onClick={() => setSelectedStyleTransfer(style.id)}
                        className={`p-3 rounded-lg border transition-colors ${
                          selectedStyleTransfer === style.id
                            ? "bg-black dark:bg-white text-white dark:text-black border-black dark:border-white"
                            : "bg-white dark:bg-black border-zinc-200 dark:border-zinc-800 hover:border-zinc-400 dark:hover:border-zinc-600"
                        }`}
                      >
                        <div className="text-2xl mb-1 text-center">
                          {style.icon}
                        </div>
                        <div
                          className={`text-xs text-center ${
                            selectedStyleTransfer === style.id
                              ? "text-zinc-100 dark:text-zinc-900"
                              : "text-zinc-600 dark:text-zinc-400"
                          }`}
                        >
                          {style.name}
                        </div>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Color Grading LUTs */}
              {selectedFeature === "color-grade" && (
                <div className="mt-6">
                  <h3 className="text-sm font-medium mb-3">
                    Choose Color Grade
                  </h3>
                  <div className="space-y-2">
                    {colorGradingLuts.map((lut) => (
                      <button
                        key={lut.id}
                        onClick={() => setSelectedColorGrade(lut.id)}
                        className={`w-full text-left p-3 rounded-lg border transition-colors ${
                          selectedColorGrade === lut.id
                            ? "bg-black dark:bg-white text-white dark:text-black border-black dark:border-white"
                            : "bg-white dark:bg-black border-zinc-200 dark:border-zinc-800 hover:border-zinc-400 dark:hover:border-zinc-600"
                        }`}
                      >
                        <div className="font-medium text-sm">{lut.name}</div>
                        <div
                          className={`text-xs mt-0.5 ${
                            selectedColorGrade === lut.id
                              ? "text-zinc-300 dark:text-zinc-700"
                              : "text-zinc-500 dark:text-zinc-500"
                          }`}
                        >
                          {lut.description}
                        </div>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Real-ESRGAN Upscale Scale */}
              {selectedFeature === "realesrgan-upscale" && (
                <div className="mt-6">
                  <h3 className="text-sm font-medium mb-3">Upscale Factor</h3>
                  <div className="grid grid-cols-3 gap-2">
                    {upscaleScales.map((scale) => (
                      <button
                        key={scale.id}
                        onClick={() => setSelectedUpscaleScale(scale.id)}
                        className={`p-3 rounded-lg border transition-colors ${
                          selectedUpscaleScale === scale.id
                            ? "bg-black dark:bg-white text-white dark:text-black border-black dark:border-white"
                            : "bg-white dark:bg-black border-zinc-200 dark:border-zinc-800 hover:border-zinc-400 dark:hover:border-zinc-600"
                        }`}
                      >
                        <div className="font-medium text-center">
                          {scale.name}
                        </div>
                        <div
                          className={`text-xs mt-0.5 text-center ${
                            selectedUpscaleScale === scale.id
                              ? "text-zinc-300 dark:text-zinc-700"
                              : "text-zinc-500 dark:text-zinc-500"
                          }`}
                        >
                          {scale.description}
                        </div>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* GFPGAN Weight Slider */}
              {selectedFeature === "gfpgan-enhance" && (
                <div className="mt-6">
                  <h3 className="text-sm font-medium mb-3">
                    Restoration Strength
                  </h3>
                  <div className="space-y-3">
                    <input
                      type="range"
                      min="0"
                      max="1"
                      step="0.1"
                      value={gfpganWeight}
                      onChange={(e) =>
                        setGfpganWeight(parseFloat(e.target.value))
                      }
                      className="w-full"
                    />
                    <div className="flex justify-between text-xs text-zinc-500 dark:text-zinc-500">
                      <span>Natural (0)</span>
                      <span className="font-medium text-black dark:text-white">
                        {gfpganWeight.toFixed(1)}
                      </span>
                      <span>Strong (1)</span>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Right Column - Upload & Results */}
          <div className="lg:col-span-2 space-y-6">
            {/* Upload Area */}
            <div className="border-2 border-dashed border-zinc-300 dark:border-zinc-700 rounded-lg p-12">
              <label className="flex flex-col items-center justify-center cursor-pointer">
                <div className="text-center">
                  <div className="mb-4">
                    <svg
                      className="mx-auto h-12 w-12 text-zinc-400 dark:text-zinc-600"
                      stroke="currentColor"
                      fill="none"
                      viewBox="0 0 48 48"
                      aria-hidden="true"
                    >
                      <path
                        d="M28 8H12a4 4 0 00-4 4v20m32-12v8m0 0v8a4 4 0 01-4 4H12a4 4 0 01-4-4v-4m32-4l-3.172-3.172a4 4 0 00-5.656 0L28 28M8 32l9.172-9.172a4 4 0 015.656 0L28 28m0 0l4 4m4-24h8m-4-4v8m-12 4h.02"
                        strokeWidth={2}
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  </div>
                  <div className="text-sm text-zinc-600 dark:text-zinc-400">
                    <span className="font-medium text-black dark:text-white">
                      Click to upload
                    </span>{" "}
                    or drag and drop
                  </div>
                  <p className="text-xs text-zinc-500 dark:text-zinc-500 mt-1">
                    PNG, JPG, GIF up to 10MB
                  </p>
                </div>
                <input
                  type="file"
                  className="hidden"
                  accept="image/*"
                  onChange={handleFileSelect}
                />
              </label>
            </div>

            {/* Process Button */}
            {previewUrl && (
              <button
                onClick={handleProcess}
                disabled={loading}
                className="w-full py-4 px-6 bg-black dark:bg-white text-white dark:text-black rounded-lg font-medium hover:bg-zinc-800 dark:hover:bg-zinc-200 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
              >
                {loading
                  ? "Processing..."
                  : `Apply ${
                      features.find((f) => f.id === selectedFeature)?.name
                    }`}
              </button>
            )}

            {/* Image Display */}
            {previewUrl && (
              <div className="grid md:grid-cols-2 gap-6">
                {/* Original */}
                <div>
                  <div className="flex items-center justify-between mb-3">
                    <h3 className="text-sm font-medium text-zinc-600 dark:text-zinc-400">
                      Original
                    </h3>
                  </div>
                  <div className="relative aspect-square w-full bg-zinc-100 dark:bg-zinc-900 rounded-lg border border-zinc-200 dark:border-zinc-800 overflow-hidden">
                    <Image
                      src={previewUrl}
                      alt="Original"
                      fill
                      className="object-contain"
                    />
                  </div>
                </div>

                {/* Result */}
                {resultUrl && (
                  <div>
                    <div className="flex items-center justify-between mb-3">
                      <h3 className="text-sm font-medium text-zinc-600 dark:text-zinc-400">
                        Enhanced
                      </h3>
                      <button
                        onClick={() => {
                          const a = document.createElement("a");
                          a.href = resultUrl;
                          a.download = `enhanced-${Date.now()}.png`;
                          a.click();
                        }}
                        className="text-xs px-3 py-1 border border-zinc-200 dark:border-zinc-800 rounded hover:bg-zinc-100 dark:hover:bg-zinc-900 transition-colors"
                      >
                        Download
                      </button>
                    </div>
                    <div className="relative aspect-square w-full bg-zinc-100 dark:bg-zinc-900 rounded-lg border border-zinc-200 dark:border-zinc-800 overflow-hidden">
                      <Image
                        src={resultUrl}
                        alt="Result"
                        fill
                        className="object-contain"
                      />
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
