import { Activity, ExternalLink, CheckCircle, XCircle } from "lucide-react"; // Removed AlertCircle as we're simplifying
import { Card } from "./ui/card";
// import { Progress } from "./ui/progress"; // Removing Progress import

interface PredictionResultsProps {
  predictionResult: string;
  xrayImage: string;
}

const PredictionResults = ({ predictionResult, xrayImage }: PredictionResultsProps) => {
  const handleImageClick = () => {
    window.open(xrayImage, "_blank");
  };

  // --- Simplified Logic for Parsing and Conditional Styling ---
  const isHerniaDetected = predictionResult.includes("Hernia Detected") || predictionResult.includes("Possible Hernia") || predictionResult.includes("The X-ray is of Hernia");
  const isNoHerniaDetected = predictionResult.includes("No Hernia Detected") || predictionResult.includes("No Strong Hernia Indication") || predictionResult.includes("The X-ray is not Hernia");

  let statusIcon = <XCircle className="w-8 h-8 text-red-500" />; // Default to red cross
  let statusTextStyle = "text-red-600";
  let displayMessage = "Analysis Result Unknown"; // Default message

  if (isHerniaDetected) {
    statusIcon = <CheckCircle className="w-8 h-8 text-green-500" />;
    statusTextStyle = "text-green-600";
    displayMessage = "Hernia Detected"; // Simplified message
  } else if (isNoHerniaDetected) {
    statusIcon = <XCircle className="w-8 h-8 text-green-500" />; // Green for "no hernia" is a positive outcome
    statusTextStyle = "text-green-600";
    displayMessage = "No Hernia Detected"; // Simplified message
  } else {
    // Fallback for any other messages or errors
    statusIcon = <XCircle className="w-8 h-8 text-red-500" />;
    statusTextStyle = "text-red-600";
    displayMessage = predictionResult; // Show original message if it's not a known status
  }
  // --- End Simplified Logic ---

  return (
    <section className="container px-4 mx-auto py-12 animate-fade-in">
      <div className="max-w-6xl mx-auto">
        <div className="text-center mb-8">
          <div className="inline-flex items-center gap-2 px-4 py-2 mb-4 rounded-full bg-secondary/10 border border-secondary/20">
            <Activity className="w-4 h-4 text-secondary" />
            <span className="text-sm font-medium text-secondary">Analysis Complete</span>
          </div>
          <h2 className="text-3xl font-bold mb-2">Hernia Detection Results</h2>
          <p className="text-muted-foreground">Click on the image to view in full size</p>
        </div>

        <div className="grid md:grid-cols-2 gap-8">
          {/* X-Ray Image */}
          <Card className="p-4 animate-scale-in hover:shadow-lg transition-all duration-300">
            <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
              Original X-Ray
              <ExternalLink className="w-4 h-4 text-muted-foreground" />
            </h3>
            <div 
              className="relative group cursor-pointer overflow-hidden rounded-lg"
              onClick={handleImageClick}
            >
              <img
                src={xrayImage}
                alt="X-ray scan"
                className="w-full h-auto object-contain border border-border rounded-lg transition-transform duration-300 group-hover:scale-105"
              />
              <div className="absolute inset-0 bg-black/0 group-hover:bg-black/10 transition-colors duration-300 flex items-center justify-center">
                <ExternalLink className="w-8 h-8 text-white opacity-0 group-hover:opacity-100 transition-opacity duration-300" />
              </div>
            </div>
          </Card>

          {/* Prediction Result */}
          <Card className="p-6 animate-scale-in" style={{ animationDelay: "0.1s" }}>
            <h3 className="text-lg font-semibold mb-6">Detection Status</h3>
            <div className="space-y-6 flex flex-col items-center justify-center"> {/* Center content */}
              {statusIcon}
              <p className={`text-3xl font-extrabold ${statusTextStyle} text-center mt-4`}>{displayMessage}</p>
              
              {isHerniaDetected && ( // Conditional information block
                <div className="mt-4 text-center text-muted-foreground text-base max-w-sm">
                  <p>
                    A hernia occurs when an organ pushes through an opening in the muscle or tissue that holds it in place.
                    Further medical evaluation by a specialist is often recommended for accurate diagnosis and treatment planning.
                  </p>
                </div>
              )}

              {isNoHerniaDetected && ( // Conditional information block for No Hernia Detected
                <div className="mt-4 text-center text-muted-foreground text-base max-w-sm">
                  <p>
                    Based on the X-ray analysis, no signs of hernia were detected.
                    However, this analysis is not a substitute for professional medical advice or a comprehensive diagnosis.
                  </p>
                </div>
              )}

            </div>
            
            <div className="mt-6 p-4 bg-accent/30 rounded-lg border border-accent">
              <p className="text-sm text-muted-foreground">
                <strong className="text-foreground">Note:</strong> These predictions are for research and educational purposes only. 
                Always consult with qualified healthcare professionals for medical diagnosis.
              </p>
            </div>
          </Card>
        </div>
      </div>
    </section>
  );
};

export default PredictionResults;
