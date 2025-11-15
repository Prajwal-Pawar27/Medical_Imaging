import { Activity } from "lucide-react";

const Hero = () => {
  return (
    <section className="relative min-h-[60vh] flex items-center justify-center overflow-hidden bg-gradient-to-br from-background via-accent/10 to-background">
      <div className="absolute inset-0 bg-[url('data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iNjAiIGhlaWdodD0iNjAiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyI+PGRlZnM+PHBhdHRlcm4gaWQ9ImdyaWQiIHdpZHRoPSI2MCIgaGVpZ2h0PSI2MCIgcGF0dGVyblVuaXRzPSJ1c2VyU3BhY2VPblVzZSI+PHBhdGggZD0iTSAxMCAwIEwgMCAwIDAgMTAiIGZpbGw9Im5vbmUiIHN0cm9rZT0iaHNsKDIxMyA5NCUgMzUlIC8gMC4wNSkiIHN0cm9rZS13aWR0aD0iMSIvPjwvcGF0dGVybj48L2RlZnM+PHJlY3Qgd2lkdGg9IjEwMCUiIGhlaWdodD0iMTAwJSIgZmlsbD0idXJsKCNncmlkKSIvPjwvc3ZnPg==')] opacity-40" />
      
      <div className="container relative z-10 px-4 mx-auto text-center animate-fade-in">
        <div className="inline-flex items-center gap-2 px-4 py-2 mb-6 rounded-full bg-secondary/10 border border-secondary/20">
          <Activity className="w-4 h-4 text-secondary" />
          <span className="text-sm font-medium text-secondary">Advanced Medical AI</span>
        </div>
        
        <h1 className="text-5xl md:text-7xl font-bold mb-6 bg-gradient-to-r from-primary via-secondary to-primary bg-clip-text text-transparent animate-slide-in-up">
          Chest X-Ray Disease Detection
        </h1>
        
        <p className="text-xl md:text-2xl text-muted-foreground max-w-3xl mx-auto mb-8 animate-slide-in-up" style={{ animationDelay: "0.1s" }}>
          Powered by ResNet18 with advanced training techniques including Focal Loss, MixUp, and Grad-CAM visualization
        </p>
        
        <div className="flex flex-wrap justify-center gap-4 text-sm text-muted-foreground animate-slide-in-up" style={{ animationDelay: "0.2s" }}>
          <div className="flex items-center gap-2 px-4 py-2 rounded-lg bg-card border border-border">
            <div className="w-2 h-2 rounded-full bg-secondary animate-pulse-glow" />
            <span>Deep Learning Classification</span>
          </div>
          <div className="flex items-center gap-2 px-4 py-2 rounded-lg bg-card border border-border">
            <div className="w-2 h-2 rounded-full bg-secondary animate-pulse-glow" />
            <span>Interpretable AI with Grad-CAM</span>
          </div>
          <div className="flex items-center gap-2 px-4 py-2 rounded-lg bg-card border border-border">
            <div className="w-2 h-2 rounded-full bg-secondary animate-pulse-glow" />
            <span>NIH Dataset Trained</span>
          </div>
        </div>
      </div>
    </section>
  );
};

export default Hero;
