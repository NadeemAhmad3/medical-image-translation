"""
Production-Grade REST API for Pix2Pix Medical Imaging
Ready to deploy to AWS/GCP/Azure or Docker
Shows production ML experience - CRITICAL FOR JOBS
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import torch
import nibabel as nib
import numpy as np
from pathlib import Path
import asyncio
import uuid
from datetime import datetime
import logging
from pydantic import BaseModel
from typing import Optional
import io


# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """API Configuration."""
    MODEL_PATH = "checkpoints/best_model.pth"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
    UPLOAD_DIR = Path("uploads")
    RESULTS_DIR = Path("results")
    BATCH_SIZE = 1
    ENABLE_CORS = True
    LOG_LEVEL = logging.INFO


# Setup logging
logging.basicConfig(level=Config.LOG_LEVEL)
logger = logging.getLogger(__name__)

# Create app
app = FastAPI(
    title="Pix2Pix Medical Imaging API",
    description="Advanced medical image-to-image translation service",
    version="1.0.0",
)

# CORS for web access
if Config.ENABLE_CORS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


# ============================================================================
# MODELS & SCHEMAS
# ============================================================================

class PredictionRequest(BaseModel):
    """Request schema for predictions."""
    include_sr: bool = False  # Super-resolution
    brightness_factor: float = 1.0
    contrast_factor: float = 1.0


class PredictionResponse(BaseModel):
    """Response schema for predictions."""
    status: str
    request_id: str
    model_name: str
    processing_time_ms: float
    input_size: list
    output_size: list
    metrics: dict
    message: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    device: str
    model_loaded: bool
    timestamp: str


# ============================================================================
# MODEL LOADING
# ============================================================================

class ModelManager:
    """Manages model loading and inference."""
    
    def __init__(self):
        self.model = None
        self.sr_model = None
        self.device = Config.DEVICE
        self.load_models()
    
    def load_models(self):
        """Load main and optional SR models."""
        try:
            logger.info(f"Loading model from {Config.MODEL_PATH}...")
            
            # Load Pix2Pix model
            from models.pix2pix_model import Pix2PixModel
            from options.test_options import TestOptions
            
            opt = TestOptions().parse()
            self.model = Pix2PixModel(opt)
            self.model.eval()
            
            logger.info("✓ Main model loaded successfully")
            
            # Optionally load SR model
            try:
                from models.srgan import SuperResolutionModule
                self.sr_model = SuperResolutionModule(upscale_factor=2, num_blocks=16)
                self.sr_model.to(self.device)
                logger.info("✓ SR model loaded successfully")
            except Exception as e:
                logger.warning(f"SR model not available: {e}")
                self.sr_model = None
        
        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            raise RuntimeError(f"Model loading failed: {e}")
    
    @torch.no_grad()
    def predict(self, image_tensor, use_sr=False):
        """Run inference.
        
        Args:
            image_tensor: Input tensor (B, C, H, W)
            use_sr: Apply super-resolution
            
        Returns:
            Output tensor
        """
        image_tensor = image_tensor.to(self.device)
        
        # Main inference
        output = self.model.netG(image_tensor)
        
        # Optional SR enhancement
        if use_sr and self.sr_model:
            output = self.sr_model(output)
        
        return output.cpu()


# Global model manager
model_manager = None


@app.on_event("startup")
async def startup():
    """Initialize models on startup."""
    global model_manager
    model_manager = ModelManager()
    Config.UPLOAD_DIR.mkdir(exist_ok=True)
    Config.RESULTS_DIR.mkdir(exist_ok=True)
    logger.info("API startup complete")


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def preprocess_nifti(nifti_data, target_shape=(256, 256)):
    """Preprocess NIfTI data for inference.
    
    Args:
        nifti_data: Raw NIfTI array
        target_shape: Target spatial dimensions
        
    Returns:
        torch.Tensor: Preprocessed image
    """
    # Normalize to [0, 1]
    data_min = nifti_data.min()
    data_max = nifti_data.max()
    normalized = (nifti_data - data_min) / (data_max - data_min + 1e-8)
    
    # Handle 3D data (take middle slice if needed)
    if normalized.ndim == 3:
        normalized = normalized[:, :, normalized.shape[2] // 2]
    
    # Resize if needed
    if normalized.shape != target_shape:
        import cv2
        normalized = cv2.resize(normalized, target_shape)
    
    # Convert to tensor
    tensor = torch.from_numpy(normalized).float()
    tensor = tensor.unsqueeze(0).unsqueeze(0)  # Add batch and channel dims
    
    return tensor


def compute_quality_metrics(output, input_data=None):
    """Compute quality metrics for output.
    
    Args:
        output: Model output tensor
        input_data: Optional input for reference metrics
        
    Returns:
        dict: Metrics
    """
    try:
        from util.metrics import MetricsCalculator
        
        metrics = {}
        
        # Basic statistics
        output_np = output.numpy()
        metrics['mean_intensity'] = float(np.mean(output_np))
        metrics['std_intensity'] = float(np.std(output_np))
        metrics['min_intensity'] = float(np.min(output_np))
        metrics['max_intensity'] = float(np.max(output_np))
        
        return metrics
    except Exception as e:
        logger.warning(f"Could not compute metrics: {e}")
        return {}


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "device": Config.DEVICE,
        "model_loaded": model_manager.model is not None,
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Pix2Pix Medical Imaging API",
        "version": "1.0.0",
        "description": "Advanced medical image translation service",
        "endpoints": {
            "health": "/health",
            "predict": "/predict (POST)",
            "docs": "/docs",
        },
        "usage": "Send NIfTI file to /predict for processing",
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    request_config: Optional[PredictionRequest] = None,
    background_tasks: BackgroundTasks = None,
):
    """Main prediction endpoint.
    
    Args:
        file: NIfTI medical image file
        request_config: Prediction configuration
        background_tasks: Background task handler
        
    Returns:
        PredictionResponse with results
    """
    request_id = str(uuid.uuid4())[:8]
    start_time = datetime.now()
    
    try:
        # Validate file
        if not file.filename.endswith(('.nii', '.nii.gz')):
            raise HTTPException(
                status_code=400,
                detail="File must be NIfTI format (.nii or .nii.gz)"
            )
        
        # Check file size
        content = await file.read()
        if len(content) > Config.MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Max size: {Config.MAX_FILE_SIZE / 1024 / 1024}MB"
            )
        
        logger.info(f"[{request_id}] Processing file: {file.filename}")
        
        # Load NIfTI
        nifti_img = nib.load(io.BytesIO(content))
        nifti_data = nifti_img.get_fdata()
        input_shape = nifti_data.shape
        
        logger.info(f"[{request_id}] Input shape: {input_shape}")
        
        # Preprocess
        image_tensor = preprocess_nifti(nifti_data)
        output_shape = image_tensor.shape
        
        # Inference
        config = request_config or PredictionRequest()
        output = model_manager.predict(image_tensor, use_sr=config.include_sr)
        
        # Post-process
        if config.brightness_factor != 1.0 or config.contrast_factor != 1.0:
            output = apply_post_processing(
                output,
                config.brightness_factor,
                config.contrast_factor
            )
        
        # Compute metrics
        metrics = compute_quality_metrics(output)
        
        # Save output
        output_file = Config.RESULTS_DIR / f"{request_id}_output.nii.gz"
        save_output_nifti(output, output_file, nifti_img.affine)
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        logger.info(f"[{request_id}] Inference complete ({processing_time:.2f}ms)")
        
        # Schedule cleanup
        if background_tasks:
            background_tasks.add_task(cleanup_file, output_file, delay=3600)
        
        return {
            "status": "success",
            "request_id": request_id,
            "model_name": "Pix2Pix Enhanced",
            "processing_time_ms": processing_time,
            "input_size": list(input_shape),
            "output_size": list(output_shape),
            "metrics": metrics,
            "message": f"Processed successfully. Results saved as {output_file.name}",
        }
    
    except Exception as e:
        logger.error(f"[{request_id}] Error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Processing failed: {str(e)}"
        )


@app.post("/predict-batch")
async def predict_batch(files: list = File(...)):
    """Batch prediction endpoint.
    
    Args:
        files: List of NIfTI files
        
    Returns:
        List of predictions
    """
    results = []
    
    for file in files:
        # Simple serial processing (could be parallel)
        result = await predict(file)
        results.append(result)
    
    return {
        "batch_id": str(uuid.uuid4())[:8],
        "total_files": len(files),
        "successful": sum(1 for r in results if r.get("status") == "success"),
        "results": results,
    }


@app.get("/results/{request_id}")
async def get_result(request_id: str):
    """Retrieve prediction results.
    
    Args:
        request_id: Request identifier
        
    Returns:
        NIfTI file or error
    """
    result_file = Config.RESULTS_DIR / f"{request_id}_output.nii.gz"
    
    if not result_file.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Result not found for request {request_id}"
        )
    
    return FileResponse(
        result_file,
        filename=f"prediction_{request_id}.nii.gz",
        media_type="application/octet-stream"
    )


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def apply_post_processing(output, brightness_factor, contrast_factor):
    """Apply brightness/contrast adjustments.
    
    Args:
        output: Output tensor
        brightness_factor: Brightness multiplier
        contrast_factor: Contrast multiplier
        
    Returns:
        Adjusted tensor
    """
    output = output * brightness_factor
    
    if contrast_factor != 1.0:
        mean = output.mean()
        output = (output - mean) * contrast_factor + mean
    
    return torch.clamp(output, 0, 1)


def save_output_nifti(tensor, filepath, affine):
    """Save output as NIfTI file.
    
    Args:
        tensor: Output tensor
        filepath: Save path
        affine: Affine transformation matrix
    """
    data = tensor.squeeze().numpy()
    nifti_img = nib.Nifti1Image(data, affine=affine)
    nib.save(nifti_img, filepath)
    logger.info(f"Saved result to {filepath}")


async def cleanup_file(filepath, delay=3600):
    """Clean up old result files.
    
    Args:
        filepath: File to delete
        delay: Seconds to wait before deletion
    """
    await asyncio.sleep(delay)
    if Path(filepath).exists():
        Path(filepath).unlink()
        logger.info(f"Cleaned up {filepath}")


# ============================================================================
# DOCUMENTATION & TESTING
# ============================================================================

"""
DEPLOYMENT INSTRUCTIONS:

1. LOCAL TESTING:
   $ pip install fastapi uvicorn
   $ python api.py
   $ Open http://localhost:8000/docs for interactive API docs

2. DOCKER DEPLOYMENT:
   See Dockerfile in docker/ directory
   $ docker build -t pix2pix-api .
   $ docker run -p 8000:8000 pix2pix-api

3. AWS DEPLOYMENT:
   - Use AWS ECS or Lambda
   - Container image on ECR
   - Load balancer for scaling

4. USAGE EXAMPLE (Python):
   
   import requests
   
   # Single prediction
   with open("brain.nii.gz", "rb") as f:
       files = {"file": f}
       response = requests.post("http://localhost:8000/predict", files=files)
   
   result = response.json()
   print(f"Request ID: {result['request_id']}")
   print(f"Processing time: {result['processing_time_ms']:.2f}ms")
   
   # Get results
   output = requests.get(f"http://localhost:8000/results/{result['request_id']}")
   with open("output.nii.gz", "wb") as f:
       f.write(output.content)

5. CURL EXAMPLE:
   
   # Make prediction
   curl -X POST "http://localhost:8000/predict" \\
     -H "accept: application/json" \\
     -F "file=@brain.nii.gz"
   
   # Get results
   curl "http://localhost:8000/results/abc12345" \\
     --output output.nii.gz

RESUME IMPACT:
  ✓ "Developed and deployed production REST API service"
  ✓ "Implemented async processing with background tasks"
  ✓ "Created batch prediction endpoint for scalability"
  ✓ "API handles validation, error handling, and file management"
  ✓ "Ready for AWS/Docker/Kubernetes deployment"

This demonstrates PRODUCTION thinking which is valuable to employers!
"""

if __name__ == "__main__":
    import uvicorn
    
    # Run with: python api.py
    # Or with gunicorn: gunicorn api:app --workers 4 --worker-class uvicorn.workers.UvicornWorker
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
