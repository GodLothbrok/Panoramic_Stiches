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
import org.opencv.core.MatOfPoint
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
    val confidenceThreshold: Double = 0.85
)

data class StitchOutcome(
    val success: Boolean,
    val bitmap: Bitmap? = null,
    val width: Int = 0,
    val height: Int = 0,
    val elapsedMs: Long = 0L,
    val message: String = ""
)

object PanoramaEngine {

    private var isOpenCvReady = false

    // Batas aman tekstur GPU Android (Mali-G77 / Adreno GL_MAX_TEXTURE_SIZE = 8192 px)
    private const val SAFE_MAX_TEXTURE_EDGE = 7680
    private const val SAFE_MAX_CANVAS_PIXELS = 24_000_000.0

    private data class RawFrameData(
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
        val inliers: Int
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

        if (!ensureInitialized()) {
            return@withContext StitchOutcome(
                success = false,
                message = "Gagal memuat pustaka native OpenCV (libopencv_java4.so)."
            )
        }

        if (uris.size < 2) {
            return@withContext StitchOutcome(
                success = false,
                message = "Pilih minimal 2 foto yang memiliki area overlap (tumpang-tindih)."
            )
        }

        val limitedUris = uris.take(10)
        val frames = ArrayList<RawFrameData>(limitedUris.size)

        try {
            val orb = ORB.create(4500)

            limitedUris.forEachIndexed { index, uri ->
                onProgress("Memuat & mengekstrak fitur foto ${index + 1}/${limitedUris.size}...")
                val bmp = decodeOrientedBitmap(
                    context = context,
                    uri = uri,
                    maxLongEdge = config.resolutionTier.maxLongEdgePx
                ) ?: return@withContext StitchOutcome(
                    success = false,
                    message = "Gagal membaca berkas gambar ke-${index + 1}."
                )

                val rgbaMat = Mat()
                val rawBgr = Mat()
                Utils.bitmapToMat(bmp, rgbaMat)
                bmp.recycle()

                Imgproc.cvtColor(rgbaMat, rawBgr, Imgproc.COLOR_RGBA2BGR)
                rgbaMat.release()

                val gray = Mat()
                val eqGray = Mat()
                Imgproc.cvtColor(rawBgr, gray, Imgproc.COLOR_BGR2GRAY)
                Imgproc.equalizeHist(gray, eqGray)
                gray.release()

                val keypoints = MatOfKeyPoint()
                val descriptors = Mat()
                orb.detectAndCompute(eqGray, Mat(), keypoints, descriptors)
                eqGray.release()

                val fullMask = Mat(rawBgr.rows(), rawBgr.cols(), CvType.CV_8UC1, Scalar(255.0))
                frames.add(
                    RawFrameData(
                        bgr = rawBgr,
                        validMask = fullMask,
                        keypoints = keypoints,
                        descriptors = descriptors
                    )
                )
            }

            onProgress("Mencocokkan fitur & mengkalibrasi panjang fokus lensa...")
            val n = frames.size
            val matcher = DescriptorMatcher.create(DescriptorMatcher.BRUTEFORCE_HAMMING)
            val rawMatches = ArrayList<RawMatchPair>()

            for (i in 0 until n) {
                if (frames[i].descriptors.empty()) continue
                val kpI = frames[i].keypoints.toArray()

                for (j in (i + 1) until n) {
                    if (frames[j].descriptors.empty()) continue
                    val kpJ = frames[j].keypoints.toArray()

                    val knnMatches = ArrayList<MatOfDMatch>()
                    matcher.knnMatch(frames[j].descriptors, frames[i].descriptors, knnMatches, 2)

                    val ptsSrcList = ArrayList<Point>()
                    val ptsDstList = ArrayList<Point>()

                    for (matMatch in knnMatches) {
                        val arr = matMatch.toArray()
                        if (arr.size >= 2 && arr[0].distance < 0.72f * arr[1].distance) {
                            ptsSrcList.add(kpJ[arr[0].queryIdx].pt)
                            ptsDstList.add(kpI[arr[0].trainIdx].pt)
                        }
                        matMatch.release()
                    }

                    if (ptsSrcList.size >= 12) {
                        rawMatches.add(RawMatchPair(idxI = i, idxJ = j, ptsJ = ptsSrcList, ptsI = ptsDstList))
                    }
                }
            }

            // Estimasi panjang fokus kamera dari homografi planar sebelum proyeksi silindris
            val estimatedFocalByFrame = DoubleArray(n) { idx ->
                0.95 * max(frames[idx].bgr.cols(), frames[idx].bgr.rows()).toDouble()
            }

            if (config.mode == StitchMode.PANORAMA) {
                val focalSamples = ArrayList<Double>()
                for (pair in rawMatches) {
                    val srcMat = MatOfPoint2f(*pair.ptsJ.toTypedArray())
                    val dstMat = MatOfPoint2f(*pair.ptsI.toTypedArray())
                    val mask = Mat()
                    val hMat = Calib3d.findHomography(srcMat, dstMat, Calib3d.RANSAC, 4.0, mask)
                    if (!hMat.empty() && hMat.rows() == 3 && hMat.cols() == 3) {
                        val inliers = countInliers(mask)
                        if (inliers >= 16) {
                            val hArr = DoubleArray(9)
                            hMat.get(0, 0, hArr)
                            val w = frames[pair.idxJ].bgr.cols().toDouble()
                            val h = frames[pair.idxJ].bgr.rows().toDouble()
                            extractFocalCandidates(hArr, w, h, focalSamples)
                        }
                    }
                    hMat.release()
                    mask.release()
                    srcMat.release()
                    dstMat.release()
                }

                if (focalSamples.isNotEmpty()) {
                    focalSamples.sort()
                    val medianFocal = focalSamples[focalSamples.size / 2]
                    for (idx in 0 until n) {
                        val maxDim = max(frames[idx].bgr.cols(), frames[idx].bgr.rows()).toDouble()
                        estimatedFocalByFrame[idx] = medianFocal.coerceIn(0.70 * maxDim, 1.40 * maxDim)
                    }
                }

                // Proyeksikan seluruh frame ke bidang silindris menggunakan panjang fokus terkalibrasi
                onProgress("Memproyeksikan ${frames.size} foto ke koordinat silindris...")
                for (idx in 0 until n) {
                    val (cylBgr, cylMask) = cylindricalProject(frames[idx].bgr, estimatedFocalByFrame[idx])
                    frames[idx].bgr.release()
                    frames[idx].validMask.release()
                    frames[idx].bgr = cylBgr
                    frames[idx].validMask = cylMask
                }
            }

            onProgress("Menyelaraskan geometri antar foto dengan model kaku anti-kemiringan...")
            val adjacency = Array(n) { ArrayList<PairEdge>() }

            for (pair in rawMatches) {
                val i = pair.idxI
                val j = pair.idxJ

                if (config.mode == StitchMode.PANORAMA) {
                    val fJ = estimatedFocalByFrame[j]
                    val fI = estimatedFocalByFrame[i]
                    val wJ = frames[j].bgr.cols().toDouble()
                    val hJ = frames[j].bgr.rows().toDouble()
                    val wI = frames[i].bgr.cols().toDouble()
                    val hI = frames[i].bgr.rows().toDouble()

                    val cylSrc = Array(pair.ptsJ.size) { k ->
                        projectPointToCylinder(pair.ptsJ[k], wJ, hJ, fJ)
                    }
                    val cylDst = Array(pair.ptsI.size) { k ->
                        projectPointToCylinder(pair.ptsI[k], wI, hI, fI)
                    }

                    val srcMat = MatOfPoint2f(*cylSrc)
                    val dstMat = MatOfPoint2f(*cylDst)
                    val inlierMask = Mat()

                    try {
                        val affMat = Calib3d.estimateAffinePartial2D(
                            srcMat,
                            dstMat,
                            inlierMask,
                            Calib3d.RANSAC,
                            4.0
                        )

                        if (!affMat.empty() && affMat.rows() == 2 && affMat.cols() == 3) {
                            val aArr = DoubleArray(6)
                            affMat.get(0, 0, aArr)

                            val maskBytes = ByteArray(inlierMask.rows())
                            if (maskBytes.isNotEmpty()) {
                                inlierMask.get(0, 0, maskBytes)
                            }
                            var inlierCount = 0
                            var sumSrcX = 0.0
                            var sumSrcY = 0.0
                            var sumDstX = 0.0
                            var sumDstY = 0.0

                            for (k in maskBytes.indices) {
                                if (maskBytes[k].toInt() != 0) {
                                    inlierCount++
                                    sumSrcX += cylSrc[k].x
                                    sumSrcY += cylSrc[k].y
                                    sumDstX += cylDst[k].x
                                    sumDstY += cylDst[k].y
                                }
                            }

                            val inlierRatio = inlierCount.toDouble() / cylSrc.size.toDouble()
                            val scale = hypot(aArr[0], aArr[3])
                            val rawAngle = atan2(aArr[3], aArr[0])

                            // Kunci skala = 1.000 (isometri silinder) dan redam rotasi berlebih
                            // agar tidak terjadi akumulasi kemiringan diagonal across 6–10 foto
                            val isValidRigid =
                                inlierCount >= 12 &&
                                    inlierRatio >= 0.16 &&
                                    scale in 0.86..1.16 &&
                                    abs(rawAngle) < 0.18

                            if (isValidRigid) {
                                val dampedAngle = (rawAngle * 0.40).coerceIn(-0.055, 0.055)
                                val cosT = cos(dampedAngle)
                                val sinT = sin(dampedAngle)

                                val meanSrcX = sumSrcX / inlierCount.toDouble()
                                val meanSrcY = sumSrcY / inlierCount.toDouble()
                                val meanDstX = sumDstX / inlierCount.toDouble()
                                val meanDstY = sumDstY / inlierCount.toDouble()

                                val tx = meanDstX - (cosT * meanSrcX - sinT * meanSrcY)
                                val ty = meanDstY - (sinT * meanSrcX + cosT * meanSrcY)

                                val hArr = doubleArrayOf(
                                    cosT, -sinT, tx,
                                    sinT, cosT, ty,
                                    0.0, 0.0, 1.0
                                )
                                val invH = invert3x3(hArr)
                                if (invH != null) {
                                    adjacency[i].add(PairEdge(fromIdx = j, toIdx = i, hFromToTarget = hArr, inliers = inlierCount))
                                    adjacency[j].add(PairEdge(fromIdx = i, toIdx = j, hFromToTarget = invH, inliers = inlierCount))
                                }
                            }
                        }
                        affMat.release()
                    } finally {
                        srcMat.release()
                        dstMat.release()
                        inlierMask.release()
                    }
                } else {
                    // Mode Scan Datar: Homografi Planar terbatasi
                    val srcMat = MatOfPoint2f(*pair.ptsJ.toTypedArray())
                    val dstMat = MatOfPoint2f(*pair.ptsI.toTypedArray())
                    val inlierMask = Mat()

                    try {
                        val hMat = Calib3d.findHomography(
                            srcMat,
                            dstMat,
                            Calib3d.RANSAC,
                            4.0,
                            inlierMask
                        )

                        if (!hMat.empty() && hMat.rows() == 3 && hMat.cols() == 3) {
                            val hArr = DoubleArray(9)
                            hMat.get(0, 0, hArr)

                            val inlierCount = countInliers(inlierMask)
                            val inlierRatio = inlierCount.toDouble() / pair.ptsJ.size.toDouble()
                            val det2x2 = hArr[0] * hArr[4] - hArr[1] * hArr[3]
                            val fw = frames[j].bgr.cols().toDouble()
                            val fh = frames[j].bgr.rows().toDouble()

                            val isValidPlanar =
                                inlierCount >= 14 &&
                                    inlierRatio >= 0.20 &&
                                    det2x2 in 0.45..2.2 &&
                                    abs(hArr[6]) < 0.0008 &&
                                    abs(hArr[7]) < 0.0008 &&
                                    areAllCornersPositiveW(hArr, fw, fh)

                            if (isValidPlanar) {
                                val invH = invert3x3(hArr)
                                if (invH != null) {
                                    adjacency[i].add(PairEdge(fromIdx = j, toIdx = i, hFromToTarget = hArr, inliers = inlierCount))
                                    adjacency[j].add(PairEdge(fromIdx = i, toIdx = j, hFromToTarget = invH, inliers = inlierCount))
                                }
                            }
                        }
                        hMat.release()
                    } finally {
                        srcMat.release()
                        dstMat.release()
                        inlierMask.release()
                    }
                }
            }

            // Temukan komponen graf terbesar yang saling terhubung
            val visitedComp = BooleanArray(n)
            var bestComponent = emptyList<Int>()
            for (start in 0 until n) {
                if (visitedComp[start]) continue
                val comp = ArrayList<Int>()
                val q = ArrayDeque<Int>()
                visitedComp[start] = true
                q.add(start)
                while (q.isNotEmpty()) {
                    val u = q.removeFirst()
                    comp.add(u)
                    for (edge in adjacency[u]) {
                        if (!visitedComp[edge.fromIdx]) {
                            visitedComp[edge.fromIdx] = true
                            q.add(edge.fromIdx)
                        }
                    }
                }
                if (comp.size > bestComponent.size) {
                    bestComponent = comp
                }
            }

            if (bestComponent.size < 2) {
                return@withContext StitchOutcome(
                    success = false,
                    elapsedMs = System.currentTimeMillis() - startTime,
                    message = "Area overlap antar foto tidak cukup terdeteksi. Pastikan setiap foto bertumpuk minimal 25–35% dengan arah orientasi yang sama."
                )
            }

            // Pilih foto tengah sebagai Anchor agar akumulasi kesalahan minimal
            val anchorIdx = selectCentralAnchor(bestComponent, adjacency)
            val globalH = arrayOfNulls<DoubleArray>(n)
            val treeOrder = ArrayList<Int>(bestComponent.size)
            val inTree = BooleanArray(n)

            globalH[anchorIdx] = identity3x3()
            inTree[anchorIdx] = true
            treeOrder.add(anchorIdx)

            while (treeOrder.size < bestComponent.size) {
                var bestEdge: PairEdge? = null
                for (u in treeOrder) {
                    for (edge in adjacency[u]) {
                        if (!inTree[edge.fromIdx]) {
                            if (bestEdge == null || edge.inliers > bestEdge.inliers) {
                                bestEdge = edge
                            }
                        }
                    }
                }
                val chosen = bestEdge ?: break
                val parentH = globalH[chosen.toIdx]!!
                globalH[chosen.fromIdx] = multiply3x3(parentH, chosen.hFromToTarget)
                inTree[chosen.fromIdx] = true
                treeOrder.add(chosen.fromIdx)
            }

            if (config.waveCorrection && config.mode == StitchMode.PANORAMA && treeOrder.size >= 2) {
                applyHorizonLeveling(frames, treeOrder, globalH)
            }

            onProgress("Menghitung kanvas panorama, kompensasi eksposur & feather blending...")

            var minX = Double.POSITIVE_INFINITY
            var minY = Double.POSITIVE_INFINITY
            var maxX = Double.NEGATIVE_INFINITY
            var maxY = Double.NEGATIVE_INFINITY

            for (idx in treeOrder) {
                val h = globalH[idx] ?: continue
                val fw = frames[idx].bgr.cols().toDouble()
                val fh = frames[idx].bgr.rows().toDouble()
                val corners = listOf(
                    Point(0.0, 0.0),
                    Point(fw, 0.0),
                    Point(fw, fh),
                    Point(0.0, fh)
                )
                for (pt in corners) {
                    val mapped = transformPoint(h, pt.x, pt.y)
                    if (mapped.x < minX) minX = mapped.x
                    if (mapped.y < minY) minY = mapped.y
                    if (mapped.x > maxX) maxX = mapped.x
                    if (mapped.y > maxY) maxY = mapped.y
                }
            }

            val rawCanvasW = ceil(maxX - minX).toInt().coerceAtLeast(1)
            val rawCanvasH = ceil(maxY - minY).toInt().coerceAtLeast(1)

            val maxEdgeLimit = SAFE_MAX_TEXTURE_EDGE.toDouble()
            val maxAreaLimit = SAFE_MAX_CANVAS_PIXELS
            var canvasScale = 1.0
            if (max(rawCanvasW, rawCanvasH) > maxEdgeLimit) {
                canvasScale = min(canvasScale, maxEdgeLimit / max(rawCanvasW, rawCanvasH).toDouble())
            }
            if (rawCanvasW.toDouble() * rawCanvasH.toDouble() * canvasScale * canvasScale > maxAreaLimit) {
                canvasScale = min(
                    canvasScale,
                    sqrt(maxAreaLimit / (rawCanvasW.toDouble() * rawCanvasH.toDouble()))
                )
            }

            val canvasW = max(1, (rawCanvasW * canvasScale).roundToInt())
            val canvasH = max(1, (rawCanvasH * canvasScale).roundToInt())

            val normTransform = doubleArrayOf(
                canvasScale, 0.0, -minX * canvasScale,
                0.0, canvasScale, -minY * canvasScale,
                0.0, 0.0, 1.0
            )

            val accumBgr = Mat.zeros(canvasH, canvasW, CvType.CV_32FC3)
            val accumWeight = Mat.zeros(canvasH, canvasW, CvType.CV_32FC1)
            val canvasSize = Size(canvasW.toDouble(), canvasH.toDouble())
            var accumReleased = false
            var weightReleased = false

            try {
                treeOrder.forEachIndexed { stepIdx, frameIdx ->
                    onProgress("Menyatukan frame ${stepIdx + 1}/${treeOrder.size} (Exposure & Seam Blending)...")
                    val finalH = multiply3x3(normTransform, globalH[frameIdx]!!)
                    val hCv = Mat(3, 3, CvType.CV_64FC1)
                    hCv.put(0, 0, *finalH)

                    val warpedFrame = Mat()
                    val warpedMask = Mat()
                    Imgproc.warpPerspective(
                        frames[frameIdx].bgr,
                        warpedFrame,
                        hCv,
                        canvasSize,
                        Imgproc.INTER_LINEAR,
                        Core.BORDER_CONSTANT,
                        Scalar(0.0, 0.0, 0.0)
                    )
                    Imgproc.warpPerspective(
                        frames[frameIdx].validMask,
                        warpedMask,
                        hCv,
                        canvasSize,
                        Imgproc.INTER_NEAREST,
                        Core.BORDER_CONSTANT,
                        Scalar(0.0)
                    )
                    hCv.release()

                    val frameFloat = Mat()
                    warpedFrame.convertTo(frameFloat, CvType.CV_32FC3)
                    warpedFrame.release()

                    if (stepIdx > 0) {
                        compensateExposureInOverlap(accumBgr, accumWeight, frameFloat, warpedMask)
                    }

                    val distWeight = Mat()
                    Imgproc.distanceTransform(warpedMask, distWeight, Imgproc.DIST_L2, 5)
                    warpedMask.release()

                    Core.multiply(distWeight, distWeight, distWeight)
                    Core.add(distWeight, Scalar(1e-4), distWeight)

                    val weight3C = Mat()
                    Imgproc.cvtColor(distWeight, weight3C, Imgproc.COLOR_GRAY2BGR)

                    val weightedFrame = Mat()
                    Core.multiply(frameFloat, weight3C, weightedFrame)
                    Core.add(accumBgr, weightedFrame, accumBgr)
                    Core.add(accumWeight, distWeight, accumWeight)

                    frameFloat.release()
                    distWeight.release()
                    weight3C.release()
                    weightedFrame.release()
                }

                // Bebaskan seluruh frame sumber sebelum render akhir
                frames.forEach { it.release() }
                frames.clear()

                onProgress("Merender hasil akhir resolusi penuh...")

                val validRegionMask = Mat()
                Core.compare(accumWeight, Scalar(0.01), validRegionMask, Core.CMP_GT)

                Core.max(accumWeight, Scalar(1e-5), accumWeight)
                val floatChannels = ArrayList<Mat>(3)
                Core.split(accumBgr, floatChannels)
                accumBgr.release()
                accumReleased = true

                val byteChannels = ArrayList<Mat>(3)
                for (ch in floatChannels) {
                    Core.divide(ch, accumWeight, ch)
                    val ch8u = Mat()
                    ch.convertTo(ch8u, CvType.CV_8UC1)
                    ch.release()
                    byteChannels.add(ch8u)
                }
                accumWeight.release()
                weightReleased = true

                val blendedBgr = Mat()
                Core.merge(byteChannels, blendedBgr)
                byteChannels.forEach { it.release() }

                val croppedBgr = if (config.autoCropBorders) {
                    val cropped = cropPanoramaBorders(blendedBgr, validRegionMask)
                    blendedBgr.release()
                    cropped
                } else {
                    blendedBgr
                }
                validRegionMask.release()

                val finalW = croppedBgr.cols()
                val finalH = croppedBgr.rows()
                val maxDim = max(finalW, finalH)
                val safeBgr = if (maxDim > SAFE_MAX_TEXTURE_EDGE) {
                    val scale = SAFE_MAX_TEXTURE_EDGE.toDouble() / maxDim.toDouble()
                    val resized = Mat()
                    Imgproc.resize(
                        croppedBgr,
                        resized,
                        Size(
                            max(1.0, (finalW * scale).roundToInt().toDouble()),
                            max(1.0, (finalH * scale).roundToInt().toDouble())
                        ),
                        0.0,
                        0.0,
                        Imgproc.INTER_AREA
                    )
                    croppedBgr.release()
                    resized
                } else {
                    croppedBgr
                }

                val outRgba = Mat()
                Imgproc.cvtColor(safeBgr, outRgba, Imgproc.COLOR_BGR2RGBA)
                safeBgr.release()

                val resultBitmap = Bitmap.createBitmap(
                    outRgba.cols(),
                    outRgba.rows(),
                    Bitmap.Config.ARGB_8888
                )
                Utils.matToBitmap(outRgba, resultBitmap)
                outRgba.release()

                val elapsed = System.currentTimeMillis() - startTime
                val skippedNote = if (treeOrder.size < limitedUris.size) {
                    " (${limitedUris.size - treeOrder.size} foto tanpa overlap dilewati)"
                } else {
                    ""
                }

                StitchOutcome(
                    success = true,
                    bitmap = resultBitmap,
                    width = resultBitmap.width,
                    height = resultBitmap.height,
                    elapsedMs = elapsed,
                    message = "CebongRamic berhasil menggabungkan ${treeOrder.size} foto$skippedNote menjadi ${resultBitmap.width} × ${resultBitmap.height} px dalam ${String.format(Locale.US, "%.2f", elapsed / 1000.0)} dtk."
                )
            } finally {
                if (!accumReleased) accumBgr.release()
                if (!weightReleased) accumWeight.release()
            }
        } catch (oom: OutOfMemoryError) {
            StitchOutcome(
                success = false,
                elapsedMs = System.currentTimeMillis() - startTime,
                message = "Memori penuh saat memproses resolusi tinggi. Coba ubah mode resolusi ke 'Seimbang (2400 px)'."
            )
        } catch (e: Exception) {
            StitchOutcome(
                success = false,
                elapsedMs = System.currentTimeMillis() - startTime,
                message = "Terjadi kesalahan: ${e.localizedMessage ?: "Unknown error"}"
            )
        } finally {
            frames.forEach { it.release() }
        }
    }

    private fun countInliers(inlierMask: Mat): Int {
        var count = 0
        val rows = inlierMask.rows()
        if (rows > 0) {
            val maskBytes = ByteArray(rows)
            inlierMask.get(0, 0, maskBytes)
            for (b in maskBytes) {
                if (b.toInt() != 0) count++
            }
        }
        return count
    }

    private fun extractFocalCandidates(
        h: DoubleArray,
        w: Double,
        fh: Double,
        outFocals: MutableList<Double>
    ) {
        val cx = w / 2.0
        val cy = fh / 2.0
        val t = doubleArrayOf(1.0, 0.0, cx, 0.0, 1.0, cy, 0.0, 0.0, 1.0)
        val tInv = doubleArrayOf(1.0, 0.0, -cx, 0.0, 1.0, -cy, 0.0, 0.0, 1.0)
        val hc = multiply3x3(tInv, multiply3x3(h, t))
        if (abs(hc[8]) < 1e-9) return
        for (k in 0..8) hc[k] /= hc[8]

        val h0 = hc[0]
        val h1 = hc[1]
        val h3 = hc[3]
        val h4 = hc[4]
        val h6 = hc[6]
        val h7 = hc[7]

        val maxDim = max(w, fh)

        val d1 = h6 * h7
        val n1 = -(h0 * h1 + h3 * h4)
        if (abs(d1) > 1e-9 && n1 / d1 > 0.0) {
            val f1 = sqrt(n1 / d1)
            if (f1 in (0.45 * maxDim)..(2.2 * maxDim)) {
                outFocals.add(f1)
            }
        }

        val d2 = h6 * h6 - h7 * h7
        val n2 = -(h0 * h0 + h3 * h3 - h1 * h1 - h4 * h4)
        if (abs(d2) > 1e-9 && n2 / d2 > 0.0) {
            val f2 = sqrt(n2 / d2)
            if (f2 in (0.45 * maxDim)..(2.2 * maxDim)) {
                outFocals.add(f2)
            }
        }
    }

    private fun projectPointToCylinder(pt: Point, w: Double, h: Double, focal: Double): Point {
        val cx = w / 2.0
        val cy = h / 2.0
        val theta = atan2(pt.x - cx, focal)
        val cylX = focal * theta + cx
        val cylY = (pt.y - cy) * cos(theta) + cy
        return Point(cylX, cylY)
    }

    private fun areAllCornersPositiveW(h: DoubleArray, w: Double, fh: Double): Boolean {
        val corners = arrayOf(
            doubleArrayOf(0.0, 0.0),
            doubleArrayOf(w, 0.0),
            doubleArrayOf(w, fh),
            doubleArrayOf(0.0, fh)
        )
        for (c in corners) {
            val depth = h[6] * c[0] + h[7] * c[1] + h[8]
            if (depth <= 0.35) return false
        }
        return true
    }

    private fun cylindricalProject(srcBgr: Mat, focal: Double): Pair<Mat, Mat> {
        val w = srcBgr.cols()
        val h = srcBgr.rows()
        val cx = w / 2.0
        val cy = h / 2.0

        val mapXArr = FloatArray(w * h)
        val mapYArr = FloatArray(w * h)

        var idx = 0
        for (y in 0 until h) {
            val dy = y - cy
            for (x in 0 until w) {
                val theta = (x - cx) / focal
                val cosT = cos(theta)
                if (cosT > 0.15) {
                    mapXArr[idx] = (focal * tan(theta) + cx).toFloat()
                    mapYArr[idx] = (dy / cosT + cy).toFloat()
                } else {
                    mapXArr[idx] = -1f
                    mapYArr[idx] = -1f
                }
                idx++
            }
        }

        val mapX = Mat(h, w, CvType.CV_32FC1)
        val mapY = Mat(h, w, CvType.CV_32FC1)
        mapX.put(0, 0, mapXArr)
        mapY.put(0, 0, mapYArr)

        val dstBgr = Mat()
        Imgproc.remap(
            srcBgr,
            dstBgr,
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

        onesMask.release()
        mapX.release()
        mapY.release()

        return Pair(dstBgr, validMask)
    }

    private fun selectCentralAnchor(
        component: List<Int>,
        adjacency: Array<ArrayList<PairEdge>>
    ): Int {
        var bestNode = component.first()
        var bestEccentricity = Int.MAX_VALUE
        var bestInlierSum = -1

        for (candidate in component) {
            val dist = HashMap<Int, Int>()
            val q = ArrayDeque<Int>()
            dist[candidate] = 0
            q.add(candidate)

            while (q.isNotEmpty()) {
                val u = q.removeFirst()
                val d = dist[u]!!
                for (edge in adjacency[u]) {
                    if (!dist.containsKey(edge.fromIdx)) {
                        dist[edge.fromIdx] = d + 1
                        q.add(edge.fromIdx)
                    }
                }
            }

            val ecc = dist.values.maxOrNull() ?: Int.MAX_VALUE
            val inlierSum = adjacency[candidate].sumOf { it.inliers }

            if (ecc < bestEccentricity || (ecc == bestEccentricity && inlierSum > bestInlierSum)) {
                bestEccentricity = ecc
                bestInlierSum = inlierSum
                bestNode = candidate
            }
        }
        return bestNode
    }

    private fun applyHorizonLeveling(
        frames: List<RawFrameData>,
        treeOrder: List<Int>,
        globalH: Array<DoubleArray?>
    ) {
        val centers = ArrayList<Point>(treeOrder.size)
        for (idx in treeOrder) {
            val h = globalH[idx] ?: continue
            centers.add(
                transformPoint(
                    h,
                    frames[idx].bgr.cols() / 2.0,
                    frames[idx].bgr.rows() / 2.0
                )
            )
        }
        if (centers.size < 2) return

        var sumX = 0.0
        var sumY = 0.0
        for (c in centers) {
            sumX += c.x
            sumY += c.y
        }
        val meanX = sumX / centers.size.toDouble()
        val meanY = sumY / centers.size.toDouble()

        var sXX = 0.0
        var sXY = 0.0
        var minX = Double.POSITIVE_INFINITY
        var maxX = Double.NEGATIVE_INFINITY
        var minY = Double.POSITIVE_INFINITY
        var maxY = Double.NEGATIVE_INFINITY

        for (c in centers) {
            val dx = c.x - meanX
            val dy = c.y - meanY
            sXX += dx * dx
            sXY += dx * dy
            minX = min(minX, c.x)
            maxX = max(maxX, c.x)
            minY = min(minY, c.y)
            maxY = max(maxY, c.y)
        }

        if ((maxX - minX) > (maxY - minY) * 1.15 && sXX > 1.0) {
            val angle = -atan2(sXY, sXX).coerceIn(-0.45, 0.45)
            val cosA = cos(angle)
            val sinA = sin(angle)

            val rotAroundCenter = doubleArrayOf(
                cosA, -sinA, meanX - cosA * meanX + sinA * meanY,
                sinA, cosA, meanY - sinA * meanX - cosA * meanY,
                0.0, 0.0, 1.0
            )

            for (idx in treeOrder) {
                val h = globalH[idx] ?: continue
                globalH[idx] = multiply3x3(rotAroundCenter, h)
            }
        }
    }

    private fun compensateExposureInOverlap(
        accumBgr: Mat,
        accumWeight: Mat,
        frameFloat: Mat,
        warpedMask: Mat
    ) {
        val existingMask = Mat()
        Core.compare(accumWeight, Scalar(0.05), existingMask, Core.CMP_GT)

        val overlapMask = Mat()
        Core.bitwise_and(existingMask, warpedMask, overlapMask)
        existingMask.release()

        val overlapPixels = Core.countNonZero(overlapMask)
        if (overlapPixels < 400) {
            overlapMask.release()
            return
        }

        val w3 = Mat()
        Imgproc.cvtColor(accumWeight, w3, Imgproc.COLOR_GRAY2BGR)
        Core.max(w3, Scalar(1e-5, 1e-5, 1e-5), w3)

        val currentBgr = Mat()
        Core.divide(accumBgr, w3, currentBgr)
        w3.release()

        val meanExisting = Core.mean(currentBgr, overlapMask)
        val meanIncoming = Core.mean(frameFloat, overlapMask)
        currentBgr.release()
        overlapMask.release()

        val gainB = (meanExisting.`val`[0] / max(1.0, meanIncoming.`val`[0])).coerceIn(0.82, 1.22)
        val gainG = (meanExisting.`val`[1] / max(1.0, meanIncoming.`val`[1])).coerceIn(0.82, 1.22)
        val gainR = (meanExisting.`val`[2] / max(1.0, meanIncoming.`val`[2])).coerceIn(0.82, 1.22)

        Core.multiply(frameFloat, Scalar(gainB, gainG, gainR), frameFloat)
    }

    private fun identity3x3(): DoubleArray = doubleArrayOf(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0
    )

    private fun multiply3x3(a: DoubleArray, b: DoubleArray): DoubleArray {
        val out = DoubleArray(9)
        for (r in 0 until 3) {
            for (c in 0 until 3) {
                out[r * 3 + c] =
                    a[r * 3 + 0] * b[0 * 3 + c] +
                        a[r * 3 + 1] * b[1 * 3 + c] +
                        a[r * 3 + 2] * b[2 * 3 + c]
            }
        }
        return out
    }

    private fun invert3x3(m: DoubleArray): DoubleArray? {
        val c00 = m[4] * m[8] - m[5] * m[7]
        val c01 = -(m[3] * m[8] - m[5] * m[6])
        val c02 = m[3] * m[7] - m[4] * m[6]

        val c10 = -(m[1] * m[8] - m[2] * m[7])
        val c11 = m[0] * m[8] - m[2] * m[6]
        val c12 = -(m[0] * m[7] - m[1] * m[6])

        val c20 = m[1] * m[5] - m[2] * m[4]
        val c21 = -(m[0] * m[5] - m[2] * m[3])
        val c22 = m[0] * m[4] - m[1] * m[3]

        val det = m[0] * c00 + m[1] * c01 + m[2] * c02
        if (abs(det) < 1e-12) return null

        val invDet = 1.0 / det
        return doubleArrayOf(
            c00 * invDet, c10 * invDet, c20 * invDet,
            c01 * invDet, c11 * invDet, c21 * invDet,
            c02 * invDet, c12 * invDet, c22 * invDet
        )
    }

    private fun transformPoint(h: DoubleArray, x: Double, y: Double): Point {
        val w = h[6] * x + h[7] * y + h[8]
        val safeW = if (abs(w) < 1e-9) 1e-9 else w
        val nx = (h[0] * x + h[1] * y + h[2]) / safeW
        val ny = (h[3] * x + h[4] * y + h[5]) / safeW
        return Point(nx, ny)
    }

    private fun decodeOrientedBitmap(
        context: Context,
        uri: Uri,
        maxLongEdge: Int
    ): Bitmap? {
        val resolver = context.contentResolver

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            return try {
                val source = ImageDecoder.createSource(resolver, uri)
                ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                    decoder.isMutableRequired = false

                    val srcW = info.size.width
                    val srcH = info.size.height
                    val longest = max(srcW, srcH)
                    if (longest > maxLongEdge && longest > 0) {
                        val scale = maxLongEdge.toFloat() / longest.toFloat()
                        val targetW = max(1, (srcW * scale).roundToInt())
                        val targetH = max(1, (srcH * scale).roundToInt())
                        decoder.setTargetSize(targetW, targetH)
                    }
                }
            } catch (_: Exception) {
                decodeLegacyBitmap(context, uri, maxLongEdge)
            }
        }

        return decodeLegacyBitmap(context, uri, maxLongEdge)
    }

    private fun decodeLegacyBitmap(
        context: Context,
        uri: Uri,
        maxLongEdge: Int
    ): Bitmap? {
        val resolver = context.contentResolver

        val boundsOpts = BitmapFactory.Options().apply {
            inJustDecodeBounds = true
        }
        resolver.openInputStream(uri)?.use { stream ->
            BitmapFactory.decodeStream(stream, null, boundsOpts)
        }

        val rawW = boundsOpts.outWidth
        val rawH = boundsOpts.outHeight
        if (rawW <= 0 || rawH <= 0) return null

        var inSampleSize = 1
        val longest = max(rawW, rawH)
        while ((longest / inSampleSize) > maxLongEdge * 1.5) {
            inSampleSize *= 2
        }

        val decodeOpts = BitmapFactory.Options().apply {
            this.inSampleSize = inSampleSize
            this.inPreferredConfig = Bitmap.Config.ARGB_8888
        }

        val decoded = resolver.openInputStream(uri)?.use { stream ->
            BitmapFactory.decodeStream(stream, null, decodeOpts)
        } ?: return null

        val exifRotation = resolver.openInputStream(uri)?.use { stream ->
            val exif = ExifInterface(stream)
            when (
                exif.getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL
                )
            ) {
                ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                else -> 0f
            }
        } ?: 0f

        val currentMax = max(decoded.width, decoded.height)
        val scale = if (currentMax > maxLongEdge) {
            maxLongEdge.toFloat() / currentMax.toFloat()
        } else {
            1.0f
        }

        if (exifRotation == 0f && scale == 1.0f) {
            return decoded
        }

        val matrix = Matrix().apply {
            if (scale < 1.0f) postScale(scale, scale)
            if (exifRotation != 0f) postRotate(exifRotation)
        }

        val transformed = Bitmap.createBitmap(
            decoded, 0, 0, decoded.width, decoded.height, matrix, true
        )
        if (transformed != decoded) {
            decoded.recycle()
        }
        return transformed
    }

    /**
     * Memangkas tepi hitam panorama dengan pengaman rasio bidang agar tidak pernah
     * memotong habis lebar foto apabila masih terdapat sedikit lengkungan ujung.
     */
    private fun cropPanoramaBorders(srcBgr: Mat, validMask: Mat): Mat {
        val fullW = srcBgr.cols()
        val fullH = srcBgr.rows()
        if (fullW < 32 || fullH < 32) return srcBgr.clone()

        val targetMax = 480.0
        val scale = min(1.0, targetMax / max(fullW, fullH).toDouble())
        val smallW = max(1, (fullW * scale).roundToInt())
        val smallH = max(1, (fullH * scale).roundToInt())

        val smallMask = Mat()
        Imgproc.resize(
            validMask,
            smallMask,
            Size(smallW.toDouble(), smallH.toDouble()),
            0.0,
            0.0,
            Imgproc.INTER_NEAREST
        )

        val maskBytes = ByteArray(smallW * smallH)
        smallMask.get(0, 0, maskBytes)
        smallMask.release()

        // Hitung kotak batas area valid secara keseluruhan pada grid kecil
        var vMinX = smallW
        var vMaxX = -1
        var vMinY = smallH
        var vMaxY = -1
        for (y in 0 until smallH) {
            val rowOff = y * smallW
            for (x in 0 until smallW) {
                if (maskBytes[rowOff + x].toInt() != 0) {
                    if (x < vMinX) vMinX = x
                    if (x > vMaxX) vMaxX = x
                    if (y < vMinY) vMinY = y
                    if (y > vMaxY) vMaxY = y
                }
            }
        }
        if (vMaxX <= vMinX || vMaxY <= vMinY) {
            return srcBgr.clone()
        }
        val validSpanW = vMaxX - vMinX + 1
        val validSpanH = vMaxY - vMinY + 1

        // 1. Cari persegi panjang terdalam 100% bebas piksel hitam
        val heights = IntArray(smallW)
        val stack = IntArray(smallW + 1)

        var bestArea = 0
        var bestLeft = vMinX
        var bestTop = vMinY
        var bestRight = vMaxX
        var bestBottom = vMaxY

        for (y in 0 until smallH) {
            val rowOffset = y * smallW
            for (x in 0 until smallW) {
                heights[x] = if (maskBytes[rowOffset + x].toInt() != 0) heights[x] + 1 else 0
            }

            var topPtr = 0
            for (x in 0..smallW) {
                val curH = if (x == smallW) 0 else heights[x]
                while (topPtr > 0 && curH < heights[stack[topPtr - 1]]) {
                    val hVal = heights[stack[--topPtr]]
                    val leftIdx = if (topPtr == 0) 0 else stack[topPtr - 1] + 1
                    val widthVal = x - leftIdx
                    val area = hVal * widthVal
                    if (area > bestArea) {
                        bestArea = area
                        bestLeft = leftIdx
                        bestRight = x - 1
                        bestBottom = y
                        bestTop = y - hVal + 1
                    }
                }
                stack[topPtr++] = x
            }
        }

        val inscribedW = bestRight - bestLeft + 1
        val inscribedH = bestBottom - bestTop + 1

        // 2. Pengaman: jika inscribed rect membuang > 22% lebar atau > 28% tinggi akibat
        // lengkungan ujung panorama, gunakan pemangkasan berbasis cakupan baris/kolom (88%)
        if (bestArea <= 0 || inscribedW < validSpanW * 0.78 || inscribedH < validSpanH * 0.72) {
            var trimTop = vMinY
            var trimBottom = vMaxY
            var trimLeft = vMinX
            var trimRight = vMaxX

            while (trimTop < trimBottom) {
                var validCount = 0
                val rowOff = trimTop * smallW
                for (x in trimLeft..trimRight) {
                    if (maskBytes[rowOff + x].toInt() != 0) validCount++
                }
                if (validCount.toDouble() / (trimRight - trimLeft + 1).toDouble() >= 0.88) break
                trimTop++
            }

            while (trimBottom > trimTop) {
                var validCount = 0
                val rowOff = trimBottom * smallW
                for (x in trimLeft..trimRight) {
                    if (maskBytes[rowOff + x].toInt() != 0) validCount++
                }
                if (validCount.toDouble() / (trimRight - trimLeft + 1).toDouble() >= 0.88) break
                trimBottom--
            }

            while (trimLeft < trimRight) {
                var validCount = 0
                for (y in trimTop..trimBottom) {
                    if (maskBytes[y * smallW + trimLeft].toInt() != 0) validCount++
                }
                if (validCount.toDouble() / (trimBottom - trimTop + 1).toDouble() >= 0.88) break
                trimLeft++
            }

            while (trimRight > trimLeft) {
                var validCount = 0
                for (y in trimTop..trimBottom) {
                    if (maskBytes[y * smallW + trimRight].toInt() != 0) validCount++
                }
                if (validCount.toDouble() / (trimBottom - trimTop + 1).toDouble() >= 0.88) break
                trimRight--
            }

            bestLeft = trimLeft
            bestRight = trimRight
            bestTop = trimTop
            bestBottom = trimBottom
        }

        val inset = 2
        val cropX = ((bestLeft / scale).roundToInt() + inset).coerceIn(0, fullW - 1)
        val cropY = ((bestTop / scale).roundToInt() + inset).coerceIn(0, fullH - 1)
        val cropRight = (((bestRight + 1) / scale).roundToInt() - inset).coerceIn(cropX + 1, fullW)
        val cropBottom = (((bestBottom + 1) / scale).roundToInt() - inset).coerceIn(cropY + 1, fullH)

        val cropW = cropRight - cropX
        val cropH = cropBottom - cropY

        return if (cropW < 32 || cropH < 32) {
            srcBgr.clone()
        } else {
            Mat(srcBgr, Rect(cropX, cropY, cropW, cropH)).clone()
        }
    }

    suspend fun savePanoramaToGallery(
        context: Context,
        bitmap: Bitmap,
        format: ExportFormat = ExportFormat.HEIC
    ): Result<SaveResult> = withContext(Dispatchers.IO) {
        val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

        if (format == ExportFormat.HEIC) {
            val heicAttempt = saveHeicToGallery(context, bitmap, timestamp)
            if (heicAttempt.isSuccess) {
                return@withContext heicAttempt
            }

            val reason = heicAttempt.exceptionOrNull()?.localizedMessage ?: "Batas encoder HEVC"
            return@withContext saveJpegToGallery(
                context = context,
                bitmap = bitmap,
                timestamp = timestamp,
                fallbackNote = "Encoder HEIC gagal ($reason); otomatis disimpan sebagai JPEG."
            )
        }

        return@withContext saveJpegToGallery(
            context = context,
            bitmap = bitmap,
            timestamp = timestamp,
            fallbackNote = null
        )
    }

    private fun saveHeicToGallery(
        context: Context,
        bitmap: Bitmap,
        timestamp: String
    ): Result<SaveResult> {
        val fileName = "CEBONGRAMIC_$timestamp.heic"

        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val resolver = context.contentResolver
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
                put(MediaStore.Images.Media.MIME_TYPE, ExportFormat.HEIC.mimeType)
                put(
                    MediaStore.Images.Media.RELATIVE_PATH,
                    Environment.DIRECTORY_PICTURES + "/CebongRamic"
                )
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }

            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                ?: return Result.failure(IllegalStateException("Gagal membuat entri MediaStore HEIC."))

            try {
                resolver.openFileDescriptor(uri, "rw")?.use { pfd ->
                    val writer = HeifWriter.Builder(
                        pfd.fileDescriptor,
                        bitmap.width,
                        bitmap.height,
                        HeifWriter.INPUT_MODE_BITMAP
                    )
                        .setGridEnabled(true)
                        .setQuality(92)
                        .setMaxImages(1)
                        .build()

                    try {
                        writer.start()
                        writer.addBitmap(bitmap)
                        writer.stop(20_000L)
                    } finally {
                        runCatching { writer.close() }
                    }
                } ?: throw IllegalStateException("Gagal membuka FileDescriptor HEIC.")

                values.clear()
                values.put(MediaStore.Images.Media.IS_PENDING, 0)
                resolver.update(uri, values, null, null)

                Result.success(
                    SaveResult(
                        savedPath = "Pictures/CebongRamic/$fileName",
                        actualFormat = ExportFormat.HEIC
                    )
                )
            } catch (e: Exception) {
                runCatching { resolver.delete(uri, null, null) }
                Result.failure(e)
            }
        } else {
            @Suppress("DEPRECATION")
            val dir = File(
                Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES),
                "CebongRamic"
            )
            if (!dir.exists()) dir.mkdirs()
            val file = File(dir, fileName)

            try {
                val writer = HeifWriter.Builder(
                    file.absolutePath,
                    bitmap.width,
                    bitmap.height,
                    HeifWriter.INPUT_MODE_BITMAP
                )
                    .setGridEnabled(true)
                    .setQuality(92)
                    .setMaxImages(1)
                    .build()

                try {
                    writer.start()
                    writer.addBitmap(bitmap)
                    writer.stop(20_000L)
                } finally {
                    runCatching { writer.close() }
                }

                Result.success(
                    SaveResult(
                        savedPath = file.absolutePath,
                        actualFormat = ExportFormat.HEIC
                    )
                )
            } catch (e: Exception) {
                if (file.exists()) file.delete()
                Result.failure(e)
            }
        }
    }

    private fun saveJpegToGallery(
        context: Context,
        bitmap: Bitmap,
        timestamp: String,
        fallbackNote: String?
    ): Result<SaveResult> {
        return try {
            val fileName = "CEBONGRAMIC_$timestamp.jpg"

            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
                    put(MediaStore.Images.Media.MIME_TYPE, ExportFormat.JPEG.mimeType)
                    put(
                        MediaStore.Images.Media.RELATIVE_PATH,
                        Environment.DIRECTORY_PICTURES + "/CebongRamic"
                    )
                    put(MediaStore.Images.Media.IS_PENDING, 1)
                }

                val resolver = context.contentResolver
                val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                    ?: return Result.failure(IllegalStateException("Gagal membuat entri MediaStore JPEG."))

                resolver.openOutputStream(uri)?.use { out ->
                    bitmap.compress(Bitmap.CompressFormat.JPEG, 96, out)
                }

                values.clear()
                values.put(MediaStore.Images.Media.IS_PENDING, 0)
                resolver.update(uri, values, null, null)

                Result.success(
                    SaveResult(
                        savedPath = "Pictures/CebongRamic/$fileName",
                        actualFormat = ExportFormat.JPEG,
                        fallbackNote = fallbackNote
                    )
                )
            } else {
                @Suppress("DEPRECATION")
                val dir = File(
                    Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES),
                    "CebongRamic"
                )
                if (!dir.exists()) dir.mkdirs()
                val file = File(dir, fileName)
                FileOutputStream(file).use { out ->
                    bitmap.compress(Bitmap.CompressFormat.JPEG, 96, out)
                }
                Result.success(
                    SaveResult(
                        savedPath = file.absolutePath,
                        actualFormat = ExportFormat.JPEG,
                        fallbackNote = fallbackNote
                    )
                )
            }
        } catch (e: Exception) {
            Result.failure(e)
        }
    }
}
