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
        logger.log("Engine: $ENGINE_VERSION | OpenCV:${Core.VERSION}")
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
                    logger.log("ERROR: Gagal decode URI[$index]=$uri")
                    return@withContext StitchOutcome(
                        success = false,
                        message = "Gagal membaca berkas gambar ke-${index + 1}.",
                        diagnosticLog = logger.dump()
                    )
                }

                val orientLabel = if (bmp.height >= bmp.width) "Portrait" else "Landscape"
                logger.log("Frame[$index]: decoded=${bmp.width}x${bmp.height} ($orientLabel) | uri=${uri.lastPathSegment ?: "unknown"}")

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
            var usedStageLabel = "Tahap 1 (OpenCV Native C++ Stitcher)"

            try {
                val nativeMode = if (config.mode == StitchMode.PANORAMA) Stitcher.PANORAMA else Stitcher.SCANS
                val stitcher = Stitcher.create(nativeMode)
                stitcher.setPanoConfidenceThresh(config.confidenceThreshold)
                stitcher.setWaveCorrection(config.waveCorrection)

                val panoCandidate = Mat()
                val status = stitcher.stitch(decodedBgrList, panoCandidate)
                val stage1Ms = System.currentTimeMillis() - stage1Start

                if (status == Stitcher.OK && !panoCandidate.empty()) {
                    logger.log("Stage 1 SUCCESS in ${stage1Ms}ms -> raw=${panoCandidate.cols()}x${panoCandidate.rows()}")
                    stage1Pano = panoCandidate
                } else {
                    panoCandidate.release()
                    logger.log("Stage 1 FALLBACK (status=$status, elapsed=${stage1Ms}ms) -> Beralih ke Tahap 2 Silindris ORB...")
                }
            } catch (t: Throwable) {
                logger.log("Stage 1 EXCEPTION (${t.javaClass.simpleName}: ${t.message}) -> Beralih ke Tahap 2 Silindris ORB...")
            }

            // TAHAP 2: CADANGAN OTOMATIS SILINDRIS ORB + FEATHER BLENDING + EXPOSURE COMPENSATION
            var workingMat: Mat? = stage1Pano
            if (workingMat == null) {
                usedStageLabel = "Tahap 2 (Silindris ORB + Exposure & Feather Blend)"
                workingMat = runCylindricalOrbFallback(decodedBgrList, config, logger, onProgress)
            }

            if (workingMat == null || workingMat.empty()) {
                logger.log("FATAL: Tahap 1 dan Tahap 2 gagal menyusun panorama.")
                return@withContext StitchOutcome(
                    success = false,
                    elapsedMs = System.currentTimeMillis() - startTime,
                    message = "Gagal menyatukan foto. Pastikan area tumpang-tindih (overlap) minimal 25–35% dan tidak terlalu blur.",
                    diagnosticLog = logger.dump()
                )
            }

            // POST-PROCESSING: HORIZON LEVELING, AUTO-CROP & SAFE GPU TEXTURE CLAMP
            if (config.waveCorrection && config.mode == StitchMode.PANORAMA) {
                onProgress("Meluruskan garis horizon panorama...")
                val leveled = applyHorizonLeveling(workingMat, logger)
                if (leveled !== workingMat) {
                    workingMat.release()
                    workingMat = leveled
                }
            }

            if (config.autoCropBorders) {
                onProgress("Memangkas tepian hitam luar kanvas...")
                val cropped = cropPanoramaBorders(workingMat, logger)
                if (cropped !== workingMat) {
                    workingMat.release()
                    workingMat = cropped
                }
            }

            onProgress("Menyesuaikan batas aman tekstur GPU...")
            val safeMat = enforceSafeGpuBounds(workingMat, logger)
            if (safeMat !== workingMat) {
                workingMat.release()
                workingMat = safeMat
            }

            val rgbaOut = Mat()
            Imgproc.cvtColor(workingMat, rgbaOut, Imgproc.COLOR_BGR2RGBA)
            val outBitmap = Bitmap.createBitmap(rgbaOut.cols(), rgbaOut.rows(), Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(rgbaOut, outBitmap)
            rgbaOut.release()

            val totalMs = System.currentTimeMillis() - startTime
            logger.log("DONE: final=${outBitmap.width}x${outBitmap.height} | pipeline=$usedStageLabel | total=${totalMs}ms")

            return@withContext StitchOutcome(
                success = true,
                bitmap = outBitmap,
                width = outBitmap.width,
                height = outBitmap.height,
                elapsedMs = totalMs,
                message = "Berhasil disusun via $usedStageLabel.",
                diagnosticLog = logger.dump()
            )
        } catch (e: OutOfMemoryError) {
            logger.log("OOM ERROR: ${e.message}")
            return@withContext StitchOutcome(
                success = false,
                elapsedMs = System.currentTimeMillis() - startTime,
                message = "Memori tidak mencukupi. Coba gunakan mode Seimbang (2400 px / foto).",
                diagnosticLog = logger.dump()
            )
        } catch (e: Exception) {
            logger.log("UNEXPECTED ERROR: ${e.javaClass.simpleName} - ${e.message}")
            return@withContext StitchOutcome(
                success = false,
                elapsedMs = System.currentTimeMillis() - startTime,
                message = "Terjadi kesalahan saat memproses: ${e.message ?: "Unknown error"}",
                diagnosticLog = logger.dump()
            )
        } finally {
            decodedBgrList.forEach { it.release() }
        }
    }

    // =========================================================================
    // TAHAP 2: SILINDRIS ORB + RIGID/PLANAR ESTIMATION + EXPOSURE & FEATHER BLEND
    // =========================================================================
    private fun runCylindricalOrbFallback(
        sourceBgrs: List<Mat>,
        config: StitchConfig,
        logger: RenderLogger,
        onProgress: (String) -> Unit
    ): Mat? {
        val n = sourceBgrs.size
        val focalCandidates = if (config.mode == StitchMode.PANORAMA) {
            extractFocalCandidates(sourceBgrs[0])
        } else {
            listOf(0.0)
        }

        for (focal in focalCandidates) {
            val frames = ArrayList<RawFrameData>(n)
            try {
                val orb = ORB.create(2400)
                for (i in 0 until n) {
                    onProgress("Tahap 2: Ekstraksi fitur ORB frame ${i + 1}/$n...")
                    val projectedBgr: Mat
                    val validMask: Mat
                    if (config.mode == StitchMode.PANORAMA && focal > 0.0) {
                        val proj = cylindricalProject(sourceBgrs[i], focal)
                        projectedBgr = proj.first
                        validMask = proj.second
                    } else {
                        projectedBgr = sourceBgrs[i].clone()
                        validMask = Mat(projectedBgr.rows(), projectedBgr.cols(), CvType.CV_8UC1, Scalar(255.0))
                    }

                    val gray = Mat()
                    Imgproc.cvtColor(projectedBgr, gray, Imgproc.COLOR_BGR2GRAY)
                    val kps = MatOfKeyPoint()
                    val desc = Mat()
                    orb.detectAndCompute(gray, validMask, kps, desc)
                    gray.release()

                    logger.log("Stage2[f=${focal.roundToInt()}] Frame[$i]: kps=${kps.rows()}")
                    frames.add(RawFrameData(i, projectedBgr, validMask, kps, desc))
                }

                val matcher = DescriptorMatcher.create(DescriptorMatcher.BRUTEFORCE_HAMMING)
                val allMatches = ArrayList<RawMatchPair>()

                for (i in 0 until n) {
                    for (j in i + 1 until n) {
                        if (frames[i].descriptors.empty() || frames[j].descriptors.empty()) continue
                        val knnMatches = ArrayList<MatOfDMatch>()
                        matcher.knnMatch(frames[j].descriptors, frames[i].descriptors, knnMatches, 2)

                        val kpJ = frames[j].keypoints.toArray()
                        val kpI = frames[i].keypoints.toArray()
                        val goodPtsJ = ArrayList<Point>()
                        val goodPtsI = ArrayList<Point>()

                        for (m in knnMatches) {
                            val arr = m.toArray()
                            if (arr.size >= 2 && arr[0].distance < 0.72f * arr[1].distance) {
                                goodPtsJ.add(kpJ[arr[0].queryIdx].pt)
                                goodPtsI.add(kpI[arr[0].trainIdx].pt)
                            }
                            m.release()
                        }

                        if (goodPtsJ.size >= 14) {
                            allMatches.add(RawMatchPair(i, j, goodPtsJ, goodPtsI))
                        }
                    }
                }

                val edges = ArrayList<PairEdge>()
                for (pair in allMatches) {
                    val matJ = MatOfPoint2f(*pair.ptsJ.toTypedArray())
                    val matI = MatOfPoint2f(*pair.ptsI.toTypedArray())
                    val inlierMask = Mat()

                    val hMat = if (config.mode == StitchMode.PANORAMA) {
                        // Model kaku terkendali (rotasi + translasi + skala seragam) anti-bowtie
                        val aff = Calib3d.estimateAffinePartial2D(matJ, matI, inlierMask, Calib3d.RANSAC, 3.5)
                        if (aff != null && !aff.empty()) {
                            val h3x3 = Mat.eye(3, 3, CvType.CV_64F)
                            val aData = DoubleArray(6)
                            aff.get(0, 0, aData)
                            aff.release()
                            h3x3.put(0, 0, aData[0], aData[1], aData[2], aData[3], aData[4], aData[5])
                            h3x3
                        } else null
                    } else {
                        Calib3d.findHomography(matJ, matI, Calib3d.RANSAC, 3.5, inlierMask)
                    }

                    matJ.release()
                    matI.release()

                    if (hMat != null && !hMat.empty()) {
                        val inlierCount = Core.countNonZero(inlierMask)
                        inlierMask.release()
                        val hArr = DoubleArray(9)
                        hMat.get(0, 0, hArr)
                        hMat.release()

                        val rotRad = atan2(hArr[3], hArr[0])
                        val rotDeg = Math.toDegrees(rotRad)
                        val clampedH = clampRotationIfNeeded(hArr, config.mode)

                        if (inlierCount >= 12) {
                            logger.log("Match(${pair.idxJ}->${pair.idxI}): inliers=$inlierCount/${pair.ptsJ.size}, dx=${clampedH[2].roundToInt()}, dy=${clampedH[5].roundToInt()}, rot=${String.format(Locale.US, "%.2f", rotDeg)}°")
                            edges.add(PairEdge(pair.idxJ, pair.idxI, clampedH, inlierCount, clampedH[2], clampedH[5], rotDeg))
                            edges.add(PairEdge(pair.idxI, pair.idxJ, invert3x3(clampedH), inlierCount, -clampedH[2], -clampedH[5], -rotDeg))
                        }
                    } else {
                        inlierMask.release()
                    }
                }

                val anchorIdx = selectCentralAnchor(n, edges)
                logger.log("Anchor frame terpilih: Frame[$anchorIdx]")

                // BFS traversal dari anchor untuk merangkai transformasi global tiap frame
                val globalTransforms = arrayOfNulls<DoubleArray>(n)
                globalTransforms[anchorIdx] = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
                val queue = ArrayDeque<Int>()
                queue.add(anchorIdx)

                while (queue.isNotEmpty()) {
                    val curr = queue.removeFirst()
                    val currH = globalTransforms[curr] ?: continue
                    val neighbors = edges.filter { it.toIdx == curr }.sortedByDescending { it.inliers }
                    for (edge in neighbors) {
                        if (globalTransforms[edge.fromIdx] == null) {
                            globalTransforms[edge.fromIdx] = multiply3x3(currH, edge.hFromToTarget)
                            queue.add(edge.fromIdx)
                        }
                    }
                }

                val connectedCount = globalTransforms.count { it != null }
                if (connectedCount < 2) {
                    logger.log("Stage2[f=${focal.roundToInt()}] gagal merangkai graf ($connectedCount/$n terhubung).")
                    continue
                }

                onProgress("Tahap 2: Menghitung batas kanvas & kompensasi eksposur...")
                val canvasResult = warpAndFeatherBlend(frames, globalTransforms, logger)
                if (canvasResult != null && !canvasResult.empty()) {
                    return canvasResult
                }
            } finally {
                frames.forEach { it.release() }
            }
        }
        return null
    }

    private fun extractFocalCandidates(sampleFrame: Mat): List<Double> {
        val longEdge = max(sampleFrame.cols(), sampleFrame.rows()).toDouble()
        // Estimasi fokal umum kamera smartphone (24mm - 28mm eq -> ~0.85x hingga 1.15x sisi terpanjang)
        return listOf(longEdge * 0.95, longEdge * 0.80, longEdge * 1.15)
    }

    private fun cylindricalProject(src: Mat, focal: Double): Pair<Mat, Mat> {
        val w = src.cols()
        val h = src.rows()
        val cx = w / 2.0
        val cy = h / 2.0

        val mapX = Mat(h, w, CvType.CV_32FC1)
        val mapY = Mat(h, w, CvType.CV_32FC1)
        val xBuf = FloatArray(w * h)
        val yBuf = FloatArray(w * h)

        for (y in 0 until h) {
            val thetaY = (y - cy) / focal
            for (x in 0 until w) {
                val thetaX = (x - cx) / focal
                val sinX = sin(thetaX)
                val cosX = cos(thetaX)
                val srcX = (focal * (sinX / cosX) + cx).toFloat()
                val srcY = (focal * (thetaY / cosX) + cy).toFloat()
                val idx = y * w + x
                xBuf[idx] = srcX
                yBuf[idx] = srcY
            }
        }
        mapX.put(0, 0, xBuf)
        mapY.put(0, 0, yBuf)

        val dst = Mat()
        Imgproc.remap(src, dst, mapX, mapY, Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(0.0, 0.0, 0.0))

        val onesMask = Mat(h, w, CvType.CV_8UC1, Scalar(255.0))
        val validMask = Mat()
        Imgproc.remap(onesMask, validMask, mapX, mapY, Imgproc.INTER_NEAREST, Core.BORDER_CONSTANT, Scalar(0.0))

        mapX.release()
        mapY.release()
        onesMask.release()
        return Pair(dst, validMask)
    }

    private fun clampRotationIfNeeded(h: DoubleArray, mode: StitchMode): DoubleArray {
        if (mode != StitchMode.PANORAMA) return h
        val scaleX = hypot(h[0], h[3]).coerceIn(0.92, 1.08)
        val rawRot = atan2(h[3], h[0])
        // Redam rotasi ekstrem (> 0.035 rad ~ 2 derajat) untuk mencegah kemiringan kanvas berantai
        val clampedRot = rawRot.coerceIn(-0.035, 0.035)
        val c = scaleX * cos(clampedRot)
        val s = scaleX * sin(clampedRot)
        return doubleArrayOf(c, -s, h[2], s, c, h[5], 0.0, 0.0, 1.0)
    }

    private fun selectCentralAnchor(numFrames: Int, edges: List<PairEdge>): Int {
        if (edges.isEmpty()) return numFrames / 2
        val mid = (numFrames - 1) / 2.0
        return (0 until numFrames).maxByOrNull { idx ->
            val degree = edges.count { it.fromIdx == idx }
            val totalInliers = edges.filter { it.fromIdx == idx }.sumOf { it.inliers }
            val centerBonus = (numFrames - abs(idx - mid)) * 20.0
            degree * 100.0 + totalInliers + centerBonus
        } ?: (numFrames / 2)
    }

    private fun warpAndFeatherBlend(
        frames: List<RawFrameData>,
        transforms: Array<DoubleArray?>,
        logger: RenderLogger
    ): Mat? {
        var minX = Double.POSITIVE_INFINITY
        var minY = Double.POSITIVE_INFINITY
        var maxX = Double.NEGATIVE_INFINITY
        var maxY = Double.NEGATIVE_INFINITY

        for (i in frames.indices) {
            val h = transforms[i] ?: continue
            val w = frames[i].bgr.cols().toDouble()
            val ht = frames[i].bgr.rows().toDouble()
            val corners = arrayOf(
                doubleArrayOf(0.0, 0.0),
                doubleArrayOf(w, 0.0),
                doubleArrayOf(w, ht),
                doubleArrayOf(0.0, ht)
            )
            for (pt in corners) {
                val denom = h[6] * pt[0] + h[7] * pt[1] + h[8]
                if (abs(denom) < 1e-6) continue
                val wx = (h[0] * pt[0] + h[1] * pt[1] + h[2]) / denom
                val wy = (h[3] * pt[0] + h[4] * pt[1] + h[5]) / denom
                minX = min(minX, wx)
                minY = min(minY, wy)
                maxX = max(maxX, wx)
                maxY = max(maxY, wy)
            }
        }

        if (!minX.isFinite() || !minY.isFinite() || !maxX.isFinite() || !maxY.isFinite()) return null

        var canvasW = ceil(maxX - minX).toInt()
        var canvasH = ceil(maxY - minY).toInt()
        if (canvasW <= 0 || canvasH <= 0) return null

        // Skala kanvas bila melebihi batas aman tekstur GPU sebelum alokasi buffer float
        var preScale = 1.0
        val longest = max(canvasW, canvasH).toDouble()
        if (longest > SAFE_MAX_TEXTURE_EDGE) {
            preScale = min(preScale, SAFE_MAX_TEXTURE_EDGE / longest)
        }
        val area = canvasW.toDouble() * canvasH.toDouble()
        if (area * preScale * preScale > SAFE_MAX_CANVAS_PIXELS) {
            preScale = min(preScale, sqrt(SAFE_MAX_CANVAS_PIXELS / area))
        }

        canvasW = max(1, (canvasW * preScale).roundToInt())
        canvasH = max(1, (canvasH * preScale).roundToInt())
        logger.log("Stage2 Canvas: ${canvasW}x${canvasH} (preScale=${String.format(Locale.US, "%.3f", preScale)})")

        val accumColor = Mat.zeros(canvasH, canvasW, CvType.CV_32FC3)
        val accumWeight = Mat.zeros(canvasH, canvasW, CvType.CV_32FC1)
        val canvasSize = Size(canvasW.toDouble(), canvasH.toDouble())

        try {
            for (i in frames.indices) {
                val baseH = transforms[i] ?: continue
                val shiftScaleH = doubleArrayOf(
                    preScale, 0.0, -minX * preScale,
                    0.0, preScale, -minY * preScale,
                    0.0, 0.0, 1.0
                )
                val finalH = multiply3x3(shiftScaleH, baseH)
                val hMat = Mat(3, 3, CvType.CV_64F).apply { put(0, 0, *finalH) }

                val warpedBgr = Mat()
                val warpedMask = Mat()
                Imgproc.warpPerspective(frames[i].bgr, warpedBgr, hMat, canvasSize, Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(0.0, 0.0, 0.0))
                Imgproc.warpPerspective(frames[i].validMask, warpedMask, hMat, canvasSize, Imgproc.INTER_NEAREST, Core.BORDER_CONSTANT, Scalar(0.0))
                hMat.release()

                // Kompensasi kecerahan/eksposur terhadap area yang sudah terisi di kanvas
                compensateExposureInOverlap(warpedBgr, warpedMask, accumColor, accumWeight)

                // Bobot jarak (distance transform) untuk feather blending halus di batas overlap
                val distWeight = Mat()
                Imgproc.distanceTransform(warpedMask, distWeight, Imgproc.DIST_L2, 3)
                Core.add(distWeight, Scalar(1.0), distWeight)
                val zeroOutMask = Mat()
                Core.compare(warpedMask, Scalar(0.0), zeroOutMask, Core.CMP_EQ)
                distWeight.setTo(Scalar(0.0), zeroOutMask)
                zeroOutMask.release()

                val warpedFloat = Mat()
                warpedBgr.convertTo(warpedFloat, CvType.CV_32FC3)

                val weight3C = Mat()
                Imgproc.cvtColor(distWeight, weight3C, Imgproc.COLOR_GRAY2BGR)
                val weightedBgr = Mat()
                Core.multiply(warpedFloat, weight3C, weightedBgr)

                Core.add(accumColor, weightedBgr, accumColor)
                Core.add(accumWeight, distWeight, accumWeight)

                warpedBgr.release()
                warpedMask.release()
                distWeight.release()
                warpedFloat.release()
                weight3C.release()
                weightedBgr.release()
            }

            val safeWeight = Mat()
            Core.max(accumWeight, Scalar(1e-5), safeWeight)
            val safeWeight3C = Mat()
            Imgproc.cvtColor(safeWeight, safeWeight3C, Imgproc.COLOR_GRAY2BGR)

            val normalizedFloat = Mat()
            Core.divide(accumColor, safeWeight3C, normalizedFloat)
            val result8U = Mat()
            normalizedFloat.convertTo(result8U, CvType.CV_8UC3)

            safeWeight.release()
            safeWeight3C.release()
            normalizedFloat.release()
            return result8U
        } finally {
            accumColor.release()
            accumWeight.release()
        }
    }

    private fun compensateExposureInOverlap(
        warpedBgr: Mat,
        warpedMask: Mat,
        accumColor: Mat,
        accumWeight: Mat
    ) {
        val existingMask = Mat()
        Core.compare(accumWeight, Scalar(0.5), existingMask, Core.CMP_GT)
        val overlapMask = Mat()
        Core.bitwise_and(warpedMask, existingMask, overlapMask)
        existingMask.release()

        val overlapPixels = Core.countNonZero(overlapMask)
        if (overlapPixels < 500) {
            overlapMask.release()
            return
        }

        val currentRefFloat = Mat()
        val safeW = Mat()
        Core.max(accumWeight, Scalar(1e-5), safeW)
        val safeW3 = Mat()
        Imgproc.cvtColor(safeW, safeW3, Imgproc.COLOR_GRAY2BGR)
        Core.divide(accumColor, safeW3, currentRefFloat)
        val currentRef8U = Mat()
        currentRefFloat.convertTo(currentRef8U, CvType.CV_8UC3)

        val refMean = Core.mean(currentRef8U, overlapMask)
        val newMean = Core.mean(warpedBgr, overlapMask)

        val gainB = if (newMean.`val`[0] > 5.0) (refMean.`val`[0] / newMean.`val`[0]).coerceIn(0.75, 1.30) else 1.0
        val gainG = if (newMean.`val`[1] > 5.0) (refMean.`val`[1] / newMean.`val`[1]).coerceIn(0.75, 1.30) else 1.0
        val gainR = if (newMean.`val`[2] > 5.0) (refMean.`val`[2] / newMean.`val`[2]).coerceIn(0.75, 1.30) else 1.0

        val channels = ArrayList<Mat>(3)
        Core.split(warpedBgr, channels)
        Core.multiply(channels[0], Scalar(gainB), channels[0])
        Core.multiply(channels[1], Scalar(gainG), channels[1])
        Core.multiply(channels[2], Scalar(gainR), channels[2])
        Core.merge(channels, warpedBgr)
        channels.forEach { it.release() }

        overlapMask.release()
        currentRefFloat.release()
        safeW.release()
        safeW3.release()
        currentRef8U.release()
    }

    // =========================================================================
    // PELURUSAN HORIZON, AUTO-CROP FLOOD-FILL & PENJAGA BATAS TEKSTUR GPU
    // =========================================================================
    private fun applyHorizonLeveling(src: Mat, logger: RenderLogger): Mat {
        val w = src.cols()
        val h = src.rows()
        if (w < 200 || h < 100) return src

        val mask = buildExteriorValidMask(src)
        val topYs = ArrayList<Pair<Double, Double>>()
        val botYs = ArrayList<Pair<Double, Double>>()

        val step = max(1, w / 64)
        for (x in (w * 0.15).toInt() until (w * 0.85).toInt() step step) {
            var top = -1
            var bot = -1
            for (y in 0 until h) {
                if (mask.get(y, x)[0] > 0.0) {
                    if (top == -1) top = y
                    bot = y
                }
            }
            if (top != -1 && bot - top > h * 0.3) {
                topYs.add(Pair(x.toDouble(), top.toDouble()))
                botYs.add(Pair(x.toDouble(), bot.toDouble()))
            }
        }
        mask.release()

        if (topYs.size < 10
