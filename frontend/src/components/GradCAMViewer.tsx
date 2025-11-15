import { Download, ExternalLink, Sparkles } from "lucide-react";
import { useState } from "react";
import { Button } from "./ui/button";
import { Card } from "./ui/card";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "./ui/select";

interface GradCAMViewerProps {
  diseases: string[];
  onDiseaseSelect: (disease: string) => void;
  gradcamImage: string | null;
  isLoading: boolean;
}

const GradCAMViewer = ({ diseases, onDiseaseSelect, gradcamImage, isLoading }: GradCAMViewerProps) => {
  const [selectedDisease, setSelectedDisease] = useState("");

  const handleDiseaseChange = (disease: string) => {
    setSelectedDisease(disease);
    onDiseaseSelect(disease);
  };

  const handleDownload = () => {
    if (gradcamImage) {
      const link = document.createElement("a");
      link.href = gradcamImage;
      link.download = `gradcam_${selectedDisease}.png`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    }
  };

  const handleImageClick = () => {
    if (gradcamImage) {
      window.open(gradcamImage, "_blank");
    }
  };

  return (
    <section className="container px-4 mx-auto py-12 animate-fade-in" style={{ animationDelay: "0.2s" }}>
      <div className="max-w-4xl mx-auto">
        <Card className="p-8">
          <div className="text-center mb-8">
            <div className="inline-flex items-center gap-2 px-4 py-2 mb-4 rounded-full bg-gradient-to-r from-secondary/10 to-primary/10 border border-secondary/20">
              <Sparkles className="w-4 h-4 text-secondary" />
              <span className="text-sm font-medium text-secondary">AI Interpretability</span>
            </div>
            <h2 className="text-3xl font-bold mb-2">Grad-CAM Visualization</h2>
            <p className="text-muted-foreground">
              Select a disease to see which regions the AI model focused on for its prediction
            </p>
          </div>

          <div className="space-y-6">
            <div className="space-y-2">
              <label className="text-sm font-medium">Select Target Disease</label>
              <Select value={selectedDisease} onValueChange={handleDiseaseChange}>
                <SelectTrigger className="w-full">
                  <SelectValue placeholder="Choose a disease to visualize..." />
                </SelectTrigger>
                <SelectContent>
                  {diseases.map((disease) => (
                    <SelectItem key={disease} value={disease}>
                      {disease}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            {isLoading && (
              <div className="flex items-center justify-center py-12">
                <div className="flex flex-col items-center gap-4">
                  <div className="w-12 h-12 border-4 border-primary border-t-transparent rounded-full animate-spin" />
                  <p className="text-sm text-muted-foreground">Generating Grad-CAM visualization...</p>
                </div>
              </div>
            )}

            {gradcamImage && !isLoading && (
              <div className="space-y-4 animate-scale-in">
                <div 
                  className="relative group cursor-pointer overflow-hidden rounded-lg border border-border"
                  onClick={handleImageClick}
                >
                  <img
                    src={gradcamImage}
                    alt={`Grad-CAM for ${selectedDisease}`}
                    className="w-full h-auto object-contain transition-transform duration-300 group-hover:scale-105"
                  />
                  <div className="absolute inset-0 bg-black/0 group-hover:bg-black/10 transition-colors duration-300 flex items-center justify-center">
                    <ExternalLink className="w-8 h-8 text-white opacity-0 group-hover:opacity-100 transition-opacity duration-300" />
                  </div>
                </div>

                <div className="flex gap-4">
                  <Button onClick={handleDownload} className="flex-1 gap-2">
                    <Download className="w-4 h-4" />
                    Download Grad-CAM
                  </Button>
                  <Button onClick={handleImageClick} variant="outline" className="flex-1 gap-2">
                    <ExternalLink className="w-4 h-4" />
                    View Full Size
                  </Button>
                </div>

                <div className="p-4 bg-accent/20 rounded-lg border border-accent">
                  <p className="text-sm text-muted-foreground">
                    <strong className="text-foreground">Interpretation:</strong> Warmer colors (red/yellow) indicate regions 
                    that had the most influence on the AI's classification for {selectedDisease}. This helps understand 
                    which parts of the X-ray contributed to the prediction.
                  </p>
                </div>
              </div>
            )}
          </div>
        </Card>
      </div>
    </section>
  );
};

export default GradCAMViewer;
