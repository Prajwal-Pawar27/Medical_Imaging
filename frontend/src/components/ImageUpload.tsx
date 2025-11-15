import { Upload, X } from "lucide-react";
import { useCallback, useState, useRef } from "react";
import { Button } from "./ui/button";
import { Input } from "./ui/input";
import { XCircle } from "lucide-react";

interface ImageUploadProps {
  onImageSelect: (file: File) => void;
  selectedImage: File | null;
  onClear: () => void;
  xrayImageUrl: string; // Add xrayImageUrl to props
}

const ImageUpload = ({
  onImageSelect,
  selectedImage,
  onClear,
  xrayImageUrl, // Destructure xrayImageUrl
}: ImageUploadProps) => {
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    if (event.target.files && event.target.files[0]) {
      onImageSelect(event.target.files[0]);
    }
  };

  const handleUploadClick = () => {
    fileInputRef.current?.click();
  };

  return (
    <div className="container px-4 mx-auto pt-16 pb-12 text-center animate-fade-in">
      <div className="flex flex-col items-center justify-center gap-6 p-8 border-2 border-dashed border-primary/50 rounded-xl bg-card shadow-lg max-w-2xl mx-auto">
        {!selectedImage ? (
          <div className="flex flex-col items-center gap-4">
            <Upload className="w-16 h-16 text-primary" />
            <p className="text-lg text-muted-foreground">Drag & drop an X-ray image or click to upload</p>
            <Input
              type="file"
              accept="image/*,.npy"
              ref={fileInputRef}
              onChange={handleFileChange}
              className="hidden"
            />
            <Button onClick={handleUploadClick} className="gap-2 px-6 shadow-md hover:shadow-lg transition-all">
              <Upload className="w-5 h-5" /> Upload Image
            </Button>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-4 w-full">
            <p className="text-lg text-primary font-semibold">Image Selected: {selectedImage.name}</p>
            {xrayImageUrl && (
              <div className="relative w-full max-w-md aspect-square rounded-lg overflow-hidden border border-border shadow-md">
                <a href={xrayImageUrl} target="_blank" rel="noopener noreferrer" className="block w-full h-full">
                  <img src={xrayImageUrl} alt="X-ray Preview" className="w-full h-full object-contain" />
                </a>
              </div>
            )}
            <Button onClick={onClear} variant="outline" className="gap-2 px-6 shadow-md hover:shadow-lg transition-all">
              <XCircle className="w-5 h-5" /> Clear Image
            </Button>
          </div>
        )}
      </div>
    </div>
  );
};

export default ImageUpload;
