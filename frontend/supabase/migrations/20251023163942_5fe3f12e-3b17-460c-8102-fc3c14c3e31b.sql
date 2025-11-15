-- Create storage bucket for X-ray images
INSERT INTO storage.buckets (id, name, public)
VALUES ('xray-images', 'xray-images', true)
ON CONFLICT (id) DO NOTHING;