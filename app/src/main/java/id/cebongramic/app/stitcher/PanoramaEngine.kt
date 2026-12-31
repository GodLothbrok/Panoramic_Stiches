package id.cebongramic.app.stitcher

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import androidx.exifinterface.media.ExifInterface
import androidx.heifwriter.HeifWriter
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.calib3d.Calib3d
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDMatch
import org.opencv.core.MatOfKeyPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.features2d.DescriptorMatcher
import org.opencv.features2d.ORB
import org.opencv.imgproc.Imgproc
import org.opencv.stitching.Stitcher
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.ArrayDeque
import java.util.Date
import java.util.Locale
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

enum class StitchMode(val label: String) {
    PANORAMA("Panorama (Silindris Anti-Distorsi)"),
    SCANS("Scan Datar (Homografi Planar)")
}

enum class ResolutionTier(val label: String, val maxLongEdgePx: Int) {
    BALANCED("Seimbang (2400 px / foto)", 2400),
    ULTRA_HD("Ultra HD (3840 px / foto)", 3840)
}

enum class ExportFormat(
    val label: String,
    val shortLabel: String,
    val extension: String,
    val mimeType: String
) {
    HEIC("HEIC (Hemat ~50% • HeifWriter 92%)", "HEIC", "heic", "image/heic"),
    JPEG("JPEG (Kompatibilitas Universal • 96%)", "JPEG", "jpg", "image/jpeg")
}

data class SaveResult(
    val savedPath: String,
    val actualFormat: ExportFormat,
    val fallbackNote: String? = null
)

data class StitchConfig(
    val mode: StitchMode = StitchMode.PANORAMA,
    val resolutionTier: ResolutionTier = ResolutionTier.BALANCED,
    val waveCorrection: Boolean = true,
    val autoCropBorders: Boolean = true,
    val confidenceThreshold: Double = 0.60
)

data class StitchOutcome(
    val success: Boolean,
    val bitmap: Bitmap? = null,
    val width: Int = 0,
    val height: Int = 0,
    val elapsedMs: Long = 0L,
    val message: String = "",
    val diagnosticLog: String = ""
)

object PanoramaEngine {

    private const val TAG = "CebongRamicEngine"
    private const val ENGINE_VERSION = "2.1.0-HybridLog"
    private var isOpenCvReady = false

    // Batas aman tekstur GPU Android (Mali-G77 / Adreno GL_MAX_TEXTURE_SIZE = 8192 px)
    private const val SAFE_MAX_TEXTURE_EDGE = 7680
    private const val SAFE_MAX_CANVAS_PIXELS = 24_000_000.0

    private class RenderLogger(private val startTimeMs: Long) {
        private val sb = StringBuilder()
        fun log(msg: String) {
            val sec = (System.currentTimeMillis() - startTimeMs) / 1000.0
            val line = String.format(Locale.US, "[+%06.2fs] %s", sec, msg)
            sb.appendLine(line)
            Log.d(TAG, line)
        }
        fun dump(): String = sb.toString().trimEnd()
    }

    private data class RawFrameData(
        val index: Int,
        var bgr: Mat,
        var validMask: Mat,
        val keypoints: MatOfKeyPoint,
        val descriptors: Mat
    ) {
        fun release() {
            bgr.release()
            validMask.release()
            keypoints.release()
            descriptors.release()
        }
    }

    private data class RawMatchPair(
        val idxI: Int,
        val idxJ: Int,
        val ptsJ: List<Point>,
        val ptsI: List<Point>
    )

    private data class PairEdge(
        val fromIdx: Int,
        val toIdx: Int,
        val hFromToTarget: DoubleArray,
        val inliers: Int,
        val dx: Double,
        val dy: Double,
        val rotDeg: Double
    )

    fun ensureInitialized(): Boolean {
        if (!isOpenCvReady) {
            isOpenCvReady = OpenCVLoader.initLocal()
        }
        return isOpenCvReady
    }

    suspend fun stitchUris(
        context: Context,
        uris: List<Uri>,
        config: StitchConfig,
        onProgress: (String) -> Unit
    ): StitchOutcome = withContext(Dispatchers.Default) {
        val startTime = System.currentTimeMillis()
        val logger = RenderLogger(startTime)

        logger.log("=== CEBONGRAMIC DIAGNOSTIC RENDER LOG ===")
        logger.log("Engine: $ENGINE_VERSION \vert{} OpenCV:${Core.VERSION}")
        logger.log("Device: ${Build.MANUFACTURER} ${Build.MODEL} (SDK${Build.VERSION.SDK_INT})")
        logger.log("Config: mode=${config.mode.name}, res=${config.resolutionTier.maxLongEdgePx}px, wave=${config.waveCorrection}, autoCrop=${config.autoCropBorders}, conf=${config.confidenceThreshold}")

        if (!ensureInitialized()) {
            logger.log("FATAL: OpenCVLoader.initLocal() returned false.")
            return@withContext StitchOutcome(
                success = false,
                message = "Gagal memuat pustaka native OpenCV (libopencv_java4.so).",
                diagnosticLog = logger.dump()
            )
        }

        if (uris.size < 2) {
            logger.log("ABORT: Jumlah foto kurang dari 2 (${uris.size}).")
            return@withContext StitchOutcome(
                success = false,
                message = "Pilih minimal 2 foto yang memiliki area overlap (tumpang-tindih).",
                diagnosticLog = logger.dump()
            )
        }

        val limitedUris = uris.take(10)
        logger.log("Input queue: ${limitedUris.size} foto dipilih.")
        val decodedBgrList = ArrayList<Mat>(limitedUris.size)

        try {
            limitedUris.forEachIndexed { index, uri ->
                onProgress("Memuat & mengoreksi orientasi foto ${index + 1}/${limitedUris.size}...")
                val bmp = decodeOrientedBitmap(context, uri, config.resolutionTier.maxLongEdgePx)
                if (bmp == null) {
                    logger.log("ERROR: Gagal decode URI[$index] =$uri")
                    return@withContext StitchOutcome(
                        success = false,
                        message = "Gagal membaca berkas gambar ke-${index + 1}.",
                        diagnosticLog = logger.dump()
                    )
                }

                val orientLabel = if (bmp.height >= bmp.width) "Portrait" else "Landscape"
                logger.log("Frame[$index]: decoded=${bmp.width}x${bmp.height} ($orientLabel) \vert{} uri=${uri.lastPathSegment ?: "unknown"}")

                val rgbaMat = Mat()
                val rawBgr = Mat()
                Utils.bitmapToMat(bmp, rgbaMat)
                bmp.recycle()
                Imgproc.cvtColor(rgbaMat, rawBgr, Imgproc.COLOR_RGBA2BGR)
                rgbaMat.release()
                decodedBgrList.add(rawBgr)
            }

            // TAHAP 1: OPENCV 4.10.0 NATIVE C++ STITCHER (BUNDLE ADJUSTMENT + SEAM CUT)
            onProgress("Tahap 1: Menjalankan OpenCV Native Bundle Adjustment & Seam Finder...")
            val stage1Start = System.currentTimeMillis()
            var stage1Pano: Mat? = null

            try {
                val nativeMode = if (config.mode == StitchMode.PANORAMA) Stitcher.PANORAMA else Stitch
