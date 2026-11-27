import asyncio
import logging
import os
import time

from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.meme_pipeline import generate_complete_meme


# =====================================================
# CONFIGURATION
# =====================================================

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Directory: app/temp/memes
APP_DIR = Path(__file__).resolve().parent
TEMP_IMAGE_DIR = APP_DIR / "temp" / "memes"

# Set this on Render, for example:
# PUBLIC_BASE_URL=https://your-service.onrender.com
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "").rstrip("/")

# Keep images for at least 24 hours, then check once every 24 hours.
# Since checks are periodic, an image can remain for almost 48 hours.
IMAGE_RETENTION_SECONDS = 24 * 60 * 60
CLEANUP_INTERVAL_SECONDS = 24 * 60 * 60


# =====================================================
# AUTOMATIC IMAGE CLEANUP
# =====================================================

def cleanup_expired_images() -> int:
    """Delete PNG images at least IMAGE_RETENTION_SECONDS old."""

    TEMP_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    current_time = time.time()
    deleted_count = 0

    for image_path in TEMP_IMAGE_DIR.iterdir():
        try:
            if not image_path.is_file():
                continue

            if image_path.suffix.lower() != ".png":
                continue

            image_age = current_time - image_path.stat().st_mtime

            if image_age >= IMAGE_RETENTION_SECONDS:
                image_path.unlink()
                deleted_count += 1
                logger.info("Deleted expired image: %s", image_path.name)

        except FileNotFoundError:
            # The file may have been removed by another process.
            continue
        except OSError as error:
            logger.warning(
                "Could not delete image %s: %s",
                image_path.name,
                error,
            )

    return deleted_count


async def automatic_cleanup_worker() -> None:
    """Run cleanup immediately at startup, then once every 24 hours."""

    logger.info("Automatic image cleanup worker started.")

    while True:
        try:
            deleted_count = await asyncio.to_thread(cleanup_expired_images)

            if deleted_count:
                logger.info(
                    "Cleanup completed. Deleted %s image(s).",
                    deleted_count,
                )
            else:
                logger.info("Cleanup completed. No expired images found.")

        except Exception:
            logger.exception("An error occurred during automatic image cleanup.")

        await asyncio.sleep(CLEANUP_INTERVAL_SECONDS)


# =====================================================
# FASTAPI LIFESPAN
# =====================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create the image directory and manage the cleanup worker."""

    TEMP_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    cleanup_task = asyncio.create_task(automatic_cleanup_worker())
    logger.info("365 Days of Cramming API started.")

    try:
        yield
    finally:
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass

        logger.info("Automatic image cleanup worker stopped.")


# =====================================================
# FASTAPI APPLICATION
# =====================================================

app = FastAPI(
    title="365 Days of Cramming API",
    lifespan=lifespan,
)


# =====================================================
# REQUEST MODEL
# =====================================================

class MemeRequest(BaseModel):
    # New general-audience interactive content direction.
    # Keep these defaults aligned with generate_complete_meme().
    target_audience: str = "General Audience"
    platform: str = "Instagram"
    meme_format: str = "Interactive Single Image Post"
    language: str = "Conversational English"
    max_attempts: int = 5
    cooldown_seconds: int = 5


# =====================================================
# IMAGE PATH VALIDATION
# =====================================================

def get_image_path(image_id: str) -> Path:
    """Return a safe path for a generated PNG image."""

    if Path(image_id).name != image_id or image_id in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid image ID.")

    if not image_id.lower().endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid image format.")

    image_path = (TEMP_IMAGE_DIR / image_id).resolve()

    try:
        image_path.relative_to(TEMP_IMAGE_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid image location.")

    return image_path


# =====================================================
# 1. HEALTH CHECK
# =====================================================

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "365 Days of Cramming API is running",
    }


# =====================================================
# 2. GENERATE INTERACTIVE INSTAGRAM CONTENT
# =====================================================

# Keep the existing endpoint path so the current Make.com scenario
# does not need a URL change.
@app.post("/api/v1/generate-meme", response_model=dict)
def generate_meme(request_data: MemeRequest, request: Request):
    try:
        result = generate_complete_meme(
            target_audience=request_data.target_audience,
            platform=request_data.platform,
            meme_format=request_data.meme_format,
            language=request_data.language,
            max_attempts=request_data.max_attempts,
            cooldown_seconds=request_data.cooldown_seconds,
        )

        if result.get("status") != "success":
            raise HTTPException(
                status_code=500,
                detail=(
                    result.get("error")
                    or f"Content generation failed: {result.get('status')}"
                ),
            )

        image_path_value = result.get("image_path")
        if not image_path_value:
            raise HTTPException(
                status_code=500,
                detail="Generated image path is missing.",
            )

        image_path = Path(image_path_value).resolve()

        try:
            image_path.relative_to(TEMP_IMAGE_DIR.resolve())
        except ValueError:
            raise HTTPException(
                status_code=500,
                detail="Generated image is outside the temporary image folder.",
            )

        if not image_path.is_file():
            raise HTTPException(
                status_code=500,
                detail="Generated image file was not found.",
            )

        instagram_caption = result.get("instagram_caption")
        if not instagram_caption:
            raise HTTPException(
                status_code=500,
                detail="Instagram caption is missing.",
            )

        image_id = image_path.name

        if PUBLIC_BASE_URL:
            image_url = f"{PUBLIC_BASE_URL}/media/{quote(image_id)}"
        else:
            image_url = str(
                request.url_for("get_meme_image", image_id=image_id)
            )

        # Preserve the response fields expected by Make.com.
        return {
            "image_url": image_url,
            "instagram_caption": instagram_caption,
        }

    except HTTPException:
        raise
    except Exception as error:
        logger.exception("Interactive content generation failed.")
        raise HTTPException(
            status_code=500,
            detail=f"Content generation failed: {str(error)}",
        )


# =====================================================
# 3. SERVE GENERATED IMAGE TO INSTAGRAM
# =====================================================

@app.get("/media/{image_id}", name="get_meme_image")
def get_meme_image(image_id: str):
    image_path = get_image_path(image_id)

    if not image_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Image not found or already deleted.",
        )

    return FileResponse(
        path=image_path,
        media_type="image/png",
        filename=image_path.name,
    )
