import { useState, useEffect } from "react";
import { Button } from "@/components/ui/button";
import { useToast } from "@/hooks/use-toast";
import Hero from "@/components/Hero";
import ImageUpload from "@/components/ImageUpload";
import PredictionResults from "@/components/PredictionResults";
import GradCAMViewer from "@/components/GradCAMViewer";
import { Loader2 } from "lucide-react";

interface Prediction {
  disease: string;
  confidence: number;
}

const Index = () => {
  const [selectedImage, setSelectedImage] = useState<File | null>(null);
  const [predictionResult, setPredictionResult] = useState<string | null>(null); // Changed from predictions to predictionResult
  const [xrayImageUrl, setXrayImageUrl] = useState<string>("");
  const [gradcamImage, setGradcamImage] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [isGeneratingGradcam, setIsGeneratingGradcam] = useState(false);
  const [showResults, setShowResults] = useState(false);
  const { toast } = useToast();

  // --- New Logic to determine Grad-CAM diseases ---
  const getGradcamDiseases = () => {
    if (predictionResult && (predictionResult.includes("Hernia Detected") || predictionResult.includes("Possible Hernia") || predictionResult.includes("The X-ray is of Hernia"))) {
      return ["Hernia"]; // Offer Grad-CAM for Hernia if it's detected
    }
    return []; // No Grad-CAM options if no hernia detected
  };
  // --- End New Logic ---

  useEffect(() => {
    // Clean up object URLs when components unmounts or images change
    return () => {
      if (xrayImageUrl) {
        URL.revokeObjectURL(xrayImageUrl);
      }
      if (gradcamImage && gradcamImage.startsWith('blob:')) {
        URL.revokeObjectURL(gradcamImage);
      }
    };
  }, [xrayImageUrl, gradcamImage]);

  const handleImageSelect = (file: File) => {
    setSelectedImage(file);
    setShowResults(false);
    setPredictionResult(null); // Clear predictionResult
    setGradcamImage(null);
    if (xrayImageUrl) URL.revokeObjectURL(xrayImageUrl); // Clean up previous
    if (gradcamImage && gradcamImage.startsWith('blob:')) URL.revokeObjectURL(gradcamImage); // Clean up previous
    setXrayImageUrl(URL.createObjectURL(file)); // Set new preview immediately
  };

  const handleClearImage = () => {
    setSelectedImage(null);
    setShowResults(false);
    setPredictionResult(null); // Clear predictionResult
    setGradcamImage(null);
    if (xrayImageUrl) URL.revokeObjectURL(xrayImageUrl);
    if (gradcamImage && gradcamImage.startsWith('blob:')) URL.revokeObjectURL(gradcamImage);
    setXrayImageUrl("");
  };

  const handleAnalyze = async () => {
    if (!selectedImage) {
      toast({
        title: "No image selected",
        description: "Please upload an X-ray image first.",
        variant: "destructive",
      });
      return;
    }

    setIsAnalyzing(true);
    
    try {
      const formData = new FormData();
      formData.append("file", selectedImage);

      const response = await fetch("http://localhost:8000/predict", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.error || "Failed to analyze image.");
      }

      const data = await response.json();
      
      if (data?.result && typeof data.result === 'string') { // Check for 'result' field
        setPredictionResult(data.result); // Set the new prediction result string
        setShowResults(true);
        
        toast({
          title: "Analysis Complete",
          description: "X-ray has been analyzed successfully.",
        });
      } else {
        throw new Error('Invalid response format');
      }
    } catch (error) {
      console.error('Error analyzing image:', error);
      toast({
        title: "Analysis Failed",
        description: error instanceof Error ? error.message : "An error occurred during analysis. Please try again.",
        variant: "destructive",
      });
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleGradcamRequest = async (disease: string) => {
    if (!selectedImage) return;
    
    setIsGeneratingGradcam(true);
    // Clear previous Grad-CAM image when a new request is made
    if (gradcamImage && gradcamImage.startsWith('blob:')) {
      URL.revokeObjectURL(gradcamImage);
      setGradcamImage(null);
    }

    try {
      const formData = new FormData();
      formData.append("file", selectedImage);
      formData.append("target_disease", disease);

      const response = await fetch("http://localhost:8000/gradcam", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.error || "Failed to generate Grad-CAM.");
      }

      const data = await response.json();
      
      if (data?.grad_cam_image) {
        // Convert base64 to Blob URL
        const base64Response = await fetch(`data:image/jpeg;base64,${data.grad_cam_image}`);
        const blob = await base64Response.blob();
        const blobUrl = URL.createObjectURL(blob);
        setGradcamImage(blobUrl);
        toast({
          title: "Grad-CAM Generated",
          description: `Visualization for ${disease} is ready.`,
        });
      } else {
        throw new Error('No Grad-CAM image generated');
      }
    } catch (error) {
      console.error('Error generating Grad-CAM:', error);
      toast({
        title: "Generation Failed",
        description: error instanceof Error ? error.message : "Could not generate Grad-CAM visualization.",
        variant: "destructive",
      });
    } finally {
      setIsGeneratingGradcam(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-b from-background via-accent/5 to-background">
      <Hero />
      
      <ImageUpload
        onImageSelect={handleImageSelect}
        selectedImage={selectedImage}
        onClear={handleClearImage}
        xrayImageUrl={xrayImageUrl} // Pass xrayImageUrl to ImageUpload
      />

      {selectedImage && !showResults && (
        <div className="container px-4 mx-auto pb-12 flex justify-center animate-fade-in">
          <Button
            onClick={handleAnalyze}
            disabled={isAnalyzing}
            size="lg"
            className="gap-2 px-8 shadow-lg hover:shadow-xl transition-all"
          >
            {isAnalyzing ? (
              <>
                <Loader2 className="w-5 h-5 animate-spin" />
                Analyzing...
              </>
            ) : (
              "Analyze X-Ray"
            )}
          </Button>
        </div>
      )}

      {showResults && predictionResult && (
        <>
          <PredictionResults predictionResult={predictionResult} xrayImage={xrayImageUrl} />
          
          <GradCAMViewer
            diseases={getGradcamDiseases()} // Pass the array of diseases for Grad-CAM
            onDiseaseSelect={handleGradcamRequest}
            gradcamImage={gradcamImage}
            isLoading={isGeneratingGradcam}
          />
        </>
      )}

      <footer className="container px-4 mx-auto py-8 text-center text-sm text-muted-foreground border-t border-border mt-12">
        <p>
          Powered by ResNet18 with Focal Loss, MixUp, CutMix, and Label Smoothing | 
          Trained on NIH Chest X-Ray Dataset
        </p>
      </footer>
    </div>
  );
};

export default Index;
