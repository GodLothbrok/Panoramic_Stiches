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
        logger.log(
            "Config: mode=${config.mode.name}, res=${config.resolutionTier.maxLongEdgePx}px, " +
                "wave=${config.waveCorrection}, autoCrop=${config.autoCropBorders}, " +
                "conf=${config.confidenceThreshold}"
        )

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
                val nameSeg = uri.lastPathSegment ?: "unknown"
                logger.log("Frame[$index]: decoded=${bmp.width}x${bmp.height} ($orientLabel) | uri=$nameSeg")

                val rgbaMat = Mat()
                val rawBgr = Mat()
                Utils.bitmapToMat(bmp, rgbaMat)
                bmp.recycle()
                Imgproc.cvtColor(rgbaMat, rawBgr, Imgproc.COLOR_RGBA2BGR)
                rgbaMat.release()
                decodedBgrList.add(rawBgr)
            }

            // TAHAP 1: OPENCV NATIVE C++ STITCHER VIA REFLECTION (AMAN DARI MISSING AAR CLASS)
            onProgress("Tahap 1: Memeriksa OpenCV Native Stitcher...")
            val stage1Start = System.currentTimeMillis()
            var stage1Pano: Mat? = tryNativeStitcherViaReflection(
                images = decodedBgrList,
                config = config,
                stage1StartMs = stage1Start,
                logger = logger
            )
            var usedStageLabel = "Tahap 1 (OpenCV Native C++ Stitcher)"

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
                    message = "Gagal menyatukan foto. Pastikan area tumpang-tindih (overlap) " +
                        "minimal 25–35% dan tidak terlalu blur.",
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
            val outBitmap = Bitmap.createBitmap(
                rgbaOut.cols(),
                rgbaOut.rows(),
                Bitmap.Config.ARGB_8888
            )
            Utils.matToBitmap(rgbaOut, outBitmap)
            rgbaOut.release()
            workingMat.release()

            val totalMs = System.currentTimeMillis() - startTime
            logger.log(
                "DONE: final=${outBitmap.width}x${outBitmap.height} | " +
                    "pipeline=$usedStageLabel | total=${totalMs}ms"
            )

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

    private fun tryNativeStitcherViaReflection(
        images: List<Mat>,
        config: StitchConfig,
        stage1StartMs: Long,
        logger: RenderLogger
    ): Mat? {
        return try {
            val stitcherCls = Class.forName("org.opencv.stitching.Stitcher")
            val modeVal = if (config.mode == StitchMode.PANORAMA) 0 else 1
            val createMethod = stitcherCls.getMethod("create", Int::class.javaPrimitiveType)
            val stitcherObj = createMethod.invoke(null, modeVal) ?: return null

            runCatching {
                val confMethod = stitcherCls.getMethod(
                    "setPanoConfidenceThresh",
                    Double::class.javaPrimitiveType
                )
                confMethod.invoke(stitcherObj, config.confidenceThreshold)
            }
            runCatching {
                val waveMethod = stitcherCls.getMethod(
                    "setWaveCorrection",
                    Boolean::class.javaPrimitiveType
                )
                waveMethod.invoke(stitcherObj, config.waveCorrection)
            }

            val panoCandidate = Mat()
            val stitchMethod = stitcherCls.getMethod(
                "stitch",
                List::class.java,
                Mat::class.java
            )
            val status = stitchMethod.invoke(stitcherObj, images, panoCandidate) as? Int ?: -1
            val elapsed = System.currentTimeMillis() - stage1StartMs

            if (status == 0 && !panoCandidate.empty()) {
                logger.log(
                    "Stage 1 SUCCESS in ${elapsed}ms -> " +
                        "raw=${panoCandidate.cols()}x${panoCandidate.rows()}"
                )
                panoCandidate
            } else {
                panoCandidate.release()
                logger.log("Stage 1 FALLBACK (status=$status, elapsed=${elapsed}ms) -> Tahap 2...")
                null
            }
        } catch (t: Throwable) {
            logger.log("Stage 1 SKIP (${t.javaClass.simpleName}) -> Langsung ke Tahap 2 Silindris ORB...")
            null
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
                        validMask = Mat(
                            projectedBgr.rows(),
                            projectedBgr.cols(),
                            CvType.CV_8UC1,
                            Scalar(255.0)
                        )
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
                        val aff = Calib3d.estimateAffinePartial2D(
                            matJ,
                            matI,
                            inlierMask,
                            Calib3d.RANSAC,
                            3.5
                        )
                        if (aff != null && !aff.empty()) {
                            val h3x3 = Mat.eye(3, 3, CvType.CV_64F)
                            val aData = DoubleArray(6)
                            aff.get(0, 0, aData)
                            aff.release()
                            h3x3.put(0, 0, aData[0], aData[1], aData[2], aData[3], aData[4], aData[5])
                            h3x3
                        } else {
                            null
                        }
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
                            val rotStr = String.format(Locale.US, "%.2f", rotDeg)
                            logger.log(
                                "Match(${pair.idxJ}->${pair.idxI}): inliers=$inlierCount/${pair.ptsJ.size}, " +
                                    "dx=${clampedH[2].roundToInt()}, dy=${clampedH[5].roundToInt()}, rot=$rotStr°"
                            )
                            edges.add(
                                PairEdge(
                                    pair.idxJ,
                                    pair.idxI,
                                    clampedH,
                                    inlierCount,
                                    clampedH[2],
                                    clampedH[5],
                                    rotDeg
                                )
                            )
                            edges.add(
                                PairEdge(
                                    pair.idxI,
                                    pair.idxJ,
                                    invert3x3(clampedH),
                                    inlierCount,
                                    -clampedH[2],
                                    -clampedH[5],
                                    -rotDeg
                                )
                            )
                        }
                    } else {
                        inlierMask.release()
                    }
                }

                val anchorIdx = selectCentralAnchor(n, edges)
                logger.log("Anchor frame terpilih: Frame[$anchorIdx]")

                val globalTransforms = arrayOfNulls<DoubleArray>(n)
                globalTransforms[anchorIdx] = doubleArrayOf(
                    1.0, 0.0, 0.0,
                    0.0, 1.0, 0.0,
                    0.0, 0.0, 1.0
                )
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
                    logger.log("Stage2[f=${focal.roundToInt()}] gagal merangkai graf ($connectedCount/$n).")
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
        Imgproc.remap(
            src,
            dst,
            mapX,
            mapY,
            Imgproc.INTER_LINEAR,
            Core.BORDER_CONSTANT,
            Scalar(0.0, 0.0, 0.0)
        )

        val onesMask = Mat(h, w, CvType.CV_8UC1, Scalar(255.0))
        val validMask = Mat()
        Imgproc.remap(
            onesMask,
            validMask,
            mapX,
            mapY,
            Imgproc.INTER_NEAREST,
            Core.BORDER_CONSTANT,
            Scalar(0.0)
        )

        mapX.release()
        mapY.release()
        onesMask.release()
        return Pair(dst, validMask)
    }

    private fun clampRotationIfNeeded(h: DoubleArray, mode: StitchMode): DoubleArray {
        if (mode != StitchMode.PANORAMA) return h
        val scaleX = hypot(h[0], h[3]).coerceIn(0.92, 1.08)
        val rawRot = atan2(h[3], h[0])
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
        val scaleStr = String.format(Locale.US, "%.3f", preScale)
        logger.log("Stage2 Canvas: ${canvasW}x${canvasH} (preScale=$scaleStr)")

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
                Imgproc.warpPerspective(
                    frames[i].bgr,
                    warpedBgr,
                    hMat,
                    canvasSize,
                    Imgproc.INTER_LINEAR,
                    Core.BORDER_CONSTANT,
                    Scalar(0.0, 0.0, 0.0)
                )
                Imgproc.warpPerspective(
                    frames[i].validMask,
                    warpedMask,
                    hMat,
                    canvasSize,
                    Imgproc.INTER_NEAREST,
                    Core.BORDER_CONSTANT,
                    Scalar(0.0)
                )
                hMat.release()

                compensateExposureInOverlap(warpedBgr, warpedMask, accumColor, accumWeight)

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

        val gainB = if (newMean.`val`[0] > 5.0) {
            (refMean.`val`[0] / newMean.`val`[0]).coerceIn(0.75, 1.30)
        } else {
            1.0
        }
        val gainG = if (newMean.`val`[1] > 5.0) {
            (refMean.`val`[1] / newMean.`val`[1]).coerceIn(0.75, 1.30)
        } else {
            1.0
        }
        val gainR = if (newMean.`val`[2] > 5.0) {
            (refMean.`val`[2] / newMean.`val`[2]).coerceIn(0.75, 1.30)
        } else {
            1.0
        }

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

        if (topYs.size < 10) return src
        val slopeTop = fitLineSlope(topYs)
        val slopeBot = fitLineSlope(botYs)
        val avgSlope = (slopeTop + slopeBot) / 2.0
        val angleDeg = Math.toDegrees(atan2(avgSlope, 1.0)).coerceIn(-4.0, 4.0)

        if (abs(angleDeg) < 0.25) return src

        val angleStr = String.format(Locale.US, "%.2f", angleDeg)
        logger.log("Horizon Leveling: koreksi kemiringan $angleStr°")
        val rotMat = Imgproc.getRotationMatrix2D(Point(w / 2.0, h / 2.0), angleDeg, 1.0)
        val dst = Mat()
        Imgproc.warpAffine(
            src,
            dst,
            rotMat,
            Size(w.toDouble(), h.toDouble()),
            Imgproc.INTER_LINEAR,
            Core.BORDER_CONSTANT,
            Scalar(0.0, 0.0, 0.0)
        )
        rotMat.release()
        return dst
    }

    private fun fitLineSlope(pts: List<Pair<Double, Double>>): Double {
        val meanX = pts.map { it.first }.average()
        val meanY = pts.map { it.second }.average()
        var num = 0.0
        var den = 0.0
        for ((x, y) in pts) {
            num += (x - meanX) * (y - meanY)
            den += (x - meanX) * (x - meanX)
        }
        return if (abs(den) < 1e-6) 0.0 else num / den
    }

    private fun buildExteriorValidMask(bgr: Mat): Mat {
        val h = bgr.rows()
        val w = bgr.cols()
        val gray = Mat()
        Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)

        val grayData = ByteArray(w * h)
        gray.get(0, 0, grayData)
        gray.release()

        val state = ByteArray(w * h)
        val queue = IntArray(w * h)
        var head = 0
        var tail = 0

        fun tryEnqueue(x: Int, y: Int) {
            if (x < 0 || x >= w || y < 0 || y >= h) return
            val idx = y * w + x
            if (state[idx].toInt() != 0) return
            val lum = grayData[idx].toInt() and 0xFF
            if (lum <= 4) {
                state[idx] = 1
                queue[tail++] = idx
            }
        }

        for (x in 0 until w) {
            tryEnqueue(x, 0)
            tryEnqueue(x, h - 1)
        }
        for (y in 0 until h) {
            tryEnqueue(0, y)
            tryEnqueue(w - 1, y)
        }

        while (head < tail) {
            val curr = queue[head++]
            val cx = curr % w
            val cy = curr / w
            tryEnqueue(cx - 1, cy)
            tryEnqueue(cx + 1, cy)
            tryEnqueue(cx, cy - 1)
            tryEnqueue(cx, cy + 1)
        }

        val validBytes = ByteArray(w * h) { idx ->
            if (state[idx].toInt() == 1) 0.toByte() else 255.toByte()
        }
        val mask = Mat(h, w, CvType.CV_8UC1)
        mask.put(0, 0, validBytes)
        return mask
    }

    private fun cropPanoramaBorders(src: Mat, logger: RenderLogger): Mat {
        val w = src.cols()
        val h = src.rows()
        val validMask = buildExteriorValidMask(src)
        val maskBytes = ByteArray(w * h)
        validMask.get(0, 0, maskBytes)
        validMask.release()

        var top = 0
        var bottom = h - 1
        var left = 0
        var right = w - 1

        fun rowCoverage(y: Int, l: Int, r: Int): Double {
            var count = 0
            val span = max(1, r - l + 1)
            for (x in l..r) {
                if (maskBytes[y * w + x] != 0.toByte()) count++
            }
            return count.toDouble() / span
        }

        fun colCoverage(x: Int, t: Int, b: Int): Double {
            var count = 0
            val span = max(1, b - t + 1)
            for (y in t..b) {
                if (maskBytes[y * w + x] != 0.toByte()) count++
            }
            return count.toDouble() / span
        }

        var changed = true
        while (changed && bottom - top > 40 && right - left > 40) {
            changed = false
            if (rowCoverage(top, left, right) < 0.985) { top++; changed = true }
            if (rowCoverage(bottom, left, right) < 0.985) { bottom--; changed = true }
            if (colCoverage(left, top, bottom) < 0.985) { left++; changed = true }
            if (colCoverage(right, top, bottom) < 0.985) { right--; changed = true }
        }

        val cropW = right - left + 1
        val cropH = bottom - top + 1
        if (cropW <= 40 || cropH <= 40 || (cropW == w && cropH == h)) return src

        logger.log("Auto-Crop: ${w}x${h} -> ${cropW}x${cropH} (offset=$left,$top)")
        val roi = Mat(src, Rect(left, top, cropW, cropH))
        val cloned = roi.clone()
        roi.release()
        return cloned
    }

    private fun enforceSafeGpuBounds(src: Mat, logger: RenderLogger): Mat {
        val w = src.cols()
        val h = src.rows()
        val longest = max(w, h).toDouble()
        val area = w.toDouble() * h.toDouble()

        var scale = 1.0
        if (longest > SAFE_MAX_TEXTURE_EDGE) {
            scale = min(scale, SAFE_MAX_TEXTURE_EDGE / longest)
        }
        if (area * scale * scale > SAFE_MAX_CANVAS_PIXELS) {
            scale = min(scale, sqrt(SAFE_MAX_CANVAS_PIXELS / area))
        }

        if (scale >= 0.999) return src

        val targetW = max(1, (w * scale).roundToInt())
        val targetH = max(1, (h * scale).roundToInt())
        logger.log("GPU Texture Clamp: ${w}x${h} -> ${targetW}x${targetH} (INTER_AREA)")

        val resized = Mat()
        Imgproc.resize(
            src,
            resized,
            Size(targetW.toDouble(), targetH.toDouble()),
            0.0,
            0.0,
            Imgproc.INTER_AREA
        )
        return resized
    }

    // =========================================================================
    // DECODE ORIENTASI EXIF & EKSPOR HEIC (HEIFWRITER) / JPEG KE GALERI
    // =========================================================================
    private fun decodeOrientedBitmap(
        context: Context,
        uri: Uri,
        maxLongEdgePx: Int
    ): Bitmap? {
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                val source = ImageDecoder.createSource(context.contentResolver, uri)
                ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                    decoder.isMutableRequired = false
                    val srcW = info.size.width
                    val srcH = info.size.height
                    val longest = max(srcW, srcH)
                    if (longest > maxLongEdgePx) {
                        val ratio = maxLongEdgePx.toDouble() / longest.toDouble()
                        decoder.setTargetSize(
                            max(1, (srcW * ratio).roundToInt()),
                            max(1, (srcH * ratio).roundToInt())
                        )
                    }
                }
            } else {
                val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                context.contentResolver.openInputStream(uri)?.use {
                    BitmapFactory.decodeStream(it, null, boundsOpts)
                }
                val longest = max(boundsOpts.outWidth, boundsOpts.outHeight)
                var sampleSize = 1
                while (longest / sampleSize > maxLongEdgePx * 2) {
                    sampleSize *= 2
                }

                val decodeOpts = BitmapFactory.Options().apply {
                    inSampleSize = sampleSize
                    inPreferredConfig = Bitmap.Config.ARGB_8888
                }
                val rawBmp = context.contentResolver.openInputStream(uri)?.use {
                    BitmapFactory.decodeStream(it, null, decodeOpts)
                } ?: return null

                val orientation = context.contentResolver.openInputStream(uri)?.use {
                    ExifInterface(it).getAttributeInt(
                        ExifInterface.TAG_ORIENTATION,
                        ExifInterface.ORIENTATION_NORMAL
                    )
                } ?: ExifInterface.ORIENTATION_NORMAL

                val matrix = Matrix()
                when (orientation) {
                    ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
                    ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
                    ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
                    ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.preScale(-1f, 1f)
                    ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.preScale(1f, -1f)
                }

                val currentLong = max(rawBmp.width, rawBmp.height)
                if (currentLong > maxLongEdgePx) {
                    val scale = maxLongEdgePx.toFloat() / currentLong.toFloat()
                    matrix.postScale(scale, scale)
                }

                if (!matrix.isIdentity) {
                    val rotated = Bitmap.createBitmap(
                        rawBmp,
                        0,
                        0,
                        rawBmp.width,
                        rawBmp.height,
                        matrix,
                        true
                    )
                    if (rotated !== rawBmp) rawBmp.recycle()
                    rotated
                } else {
                    rawBmp
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "decodeOrientedBitmap failed: ${e.message}")
            null
        }
    }

    suspend fun savePanoramaToGallery(
        context: Context,
        bitmap: Bitmap,
        preferredFormat: ExportFormat
    ): SaveResult = withContext(Dispatchers.IO) {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

        if (preferredFormat == ExportFormat.HEIC && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val tempHeic = File(context.cacheDir, "cebongramic_$stamp.heic")
            try {
                val evenW = bitmap.width - (bitmap.width % 2)
                val evenH = bitmap.height - (bitmap.height % 2)
                val encBitmap = if (evenW != bitmap.width || evenH != bitmap.height) {
                    Bitmap.createBitmap(bitmap, 0, 0, evenW, evenH)
                } else {
                    bitmap
                }

                val writer = HeifWriter.Builder(
                    tempHeic.absolutePath,
                    encBitmap.width,
                    encBitmap.height,
                    HeifWriter.INPUT_MODE_BITMAP
                )
                    .setQuality(92)
                    .setMaxImages(1)
                    .build()
                writer.start()
                writer.addBitmap(encBitmap)
                writer.stop(5000)
                writer.close()

                if (encBitmap !== bitmap) encBitmap.recycle()

                if (tempHeic.exists() && tempHeic.length() > 0L) {
                    val savedPath = writeFileToPictures(
                        context,
                        tempHeic,
                        "CebongRamic_$stamp.heic",
                        ExportFormat.HEIC.mimeType
                    )
                    tempHeic.delete()
                    return@withContext SaveResult(
                        savedPath = savedPath,
                        actualFormat = ExportFormat.HEIC
                    )
                }
            } catch (e: Exception) {
                Log.w(TAG, "HeifWriter fallback to JPEG: ${e.message}")
                tempHeic.delete()
            }

            val jpegPath = saveBitmapAsJpeg(context, bitmap, "CebongRamic_$stamp.jpg")
            return@withContext SaveResult(
                savedPath = jpegPath,
                actualFormat = ExportFormat.JPEG,
                fallbackNote = "Encoder HEIC perangkat menolak dimensi " +
                    "${bitmap.width}x${bitmap.height}; dialihkan otomatis ke JPEG 96%."
            )
        }

        val jpegPath = saveBitmapAsJpeg(context, bitmap, "CebongRamic_$stamp.jpg")
        SaveResult(savedPath = jpegPath, actualFormat = ExportFormat.JPEG)
    }

    private fun saveBitmapAsJpeg(
        context: Context,
        bitmap: Bitmap,
        fileName: String
    ): String {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
                put(MediaStore.Images.Media.MIME_TYPE, ExportFormat.JPEG.mimeType)
                put(
                    MediaStore.Images.Media.RELATIVE_PATH,
                    "${Environment.DIRECTORY_PICTURES}/CebongRamic"
                )
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val uri = context.contentResolver.insert(
                MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
                values
            )
            if (uri != null) {
                context.contentResolver.openOutputStream(uri)?.use { out ->
                    bitmap.compress(Bitmap.CompressFormat.JPEG, 96, out)
                }
                values.clear()
                values.put(MediaStore.Images.Media.IS_PENDING, 0)
                context.contentResolver.update(uri, values, null, null)
                return "Pictures/CebongRamic/$fileName"
            }
        }

        val dir = File(
            Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES),
            "CebongRamic"
        )
        if (!dir.exists()) dir.mkdirs()
        val outFile = File(dir, fileName)
        FileOutputStream(outFile).use { bitmap.compress(Bitmap.CompressFormat.JPEG, 96, it) }
        return outFile.absolutePath
    }

    private fun writeFileToPictures(
        context: Context,
        srcFile: File,
        displayName: String,
        mimeType: String
    ): String {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, displayName)
                put(MediaStore.Images.Media.MIME_TYPE, mimeType)
                put(
                    MediaStore.Images.Media.RELATIVE_PATH,
                    "${Environment.DIRECTORY_PICTURES}/CebongRamic"
                )
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val uri = context.contentResolver.insert(
                MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
                values
            )
            if (uri != null) {
                context.contentResolver.openOutputStream(uri)?.use { out ->
                    srcFile.inputStream().use { input -> input.copyTo(out) }
                }
                values.clear()
                values.put(MediaStore.Images.Media.IS_PENDING, 0)
                context.contentResolver.update(uri, values, null, null)
                return "Pictures/CebongRamic/$displayName"
            }
        }

        val dir = File(
            Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES),
            "CebongRamic"
        )
        if (!dir.exists()) dir.mkdirs()
        val destFile = File(dir, displayName)
        srcFile.copyTo(destFile, overwrite = true)
        return destFile.absolutePath
    }

    // =========================================================================
    // UTILITAS MATRIKS 3x3
    // =========================================================================
    private fun multiply3x3(a: DoubleArray, b: DoubleArray): DoubleArray {
        val out = DoubleArray(9)
        for (r in 0 until 3) {
            for (c in 0 until 3) {
                out[r * 3 + c] = a[r * 3] * b[c] +
                    a[r * 3 + 1] * b[3 + c] +
                    a[r * 3 + 2] * b[6 + c]
            }
        }
        return out
    }

    private fun invert3x3(m: DoubleArray): DoubleArray {
        val a = m[0]
        val b = m[1]
        val c = m[2]
        val d = m[3]
        val e = m[4]
        val f = m[5]
        val g = m[6]
        val h = m[7]
        val i = m[8]

        val c00 = e * i - f * h
        val c01 = -(d * i - f * g)
        val c02 = d * h - e * g
        val c10 = -(b * i - c * h)
        val c11 = a * i - c * g
        val c12 = -(a * h - b * g)
        val c20 = b * f - c * e
        val c21 = -(a * f - c * d)
        val c22 = a * e - b * d

        val det = a * c00 + b * c01 + c * c02
        if (abs(det) < 1e-12) {
            return doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        }
        val invDet = 1.0 / det

        return doubleArrayOf(
            c00 * invDet, c10 * invDet, c20 * invDet,
            c01 * invDet, c11 * invDet, c21 * invDet,
            c02 * invDet, c12 * invDet, c22 * invDet
        )
    }
}
