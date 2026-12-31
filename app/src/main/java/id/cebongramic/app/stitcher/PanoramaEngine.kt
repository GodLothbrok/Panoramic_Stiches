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
import java.io.FileDescriptor
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.ArrayDeque
import java.util.Date
import java.util.Locale
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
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

    private data class FrameData(
        val bgr: Mat,
        val validMask: Mat,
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

    private data class PairEdge(
        val fromIdx: Int,
        val toIdx: Int,
        val hFromToTarget: DoubleArray, // 3x3 row-major homography: maps point in fromIdx -> toIdx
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
        val frames = ArrayList<FrameData>(limitedUris.size)

        try {
            val orb = ORB.create(3200)

            limitedUris.forEachIndexed { index, uri ->
                onProgress("Memuat, proyeksi anti-distorsi & ekstraksi fitur foto ${index + 1}/${limitedUris.size}...")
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

                val (warpedBgr, validMask) = if (config.mode == StitchMode.PANORAMA) {
                    val projected = cylindricalProject(rawBgr)
                    rawBgr.release()
                    projected
                } else {
                    val fullMask = Mat(rawBgr.rows(), rawBgr.cols(), CvType.CV_8UC1, Scalar(255.0))
                    Pair(rawBgr, fullMask)
                }

                val gray = Mat()
                val eqGray = Mat()
                Imgproc.cvtColor(warpedBgr, gray, Imgproc.COLOR_BGR2GRAY)
                Imgproc.equalizeHist(gray, eqGray)
                gray.release()

                val keypoints = MatOfKeyPoint()
                val descriptors = Mat()
                orb.detectAndCompute(eqGray, validMask, keypoints, descriptors)
                eqGray.release()

                frames.add(
                    FrameData(
                        bgr = warpedBgr,
                        validMask = validMask,
                        keypoints = keypoints,
                        descriptors = descriptors
                    )
                )
            }

            onProgress("Mencocokkan area overlap antar foto dengan RANSAC Homography...")
            val n = frames.size
            val adjacency = Array(n) { ArrayList<PairEdge>() }
            val matcher = DescriptorMatcher.create(DescriptorMatcher.BRUTEFORCE_HAMMING)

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
                        if (arr.size >= 2 && arr[0].distance < 0.75f * arr[1].distance) {
                            ptsSrcList.add(kpJ[arr[0].queryIdx].pt)
                            ptsDstList.add(kpI[arr[0].trainIdx].pt)
                        }
                        matMatch.release()
                    }

                    if (ptsSrcList.size < 12) continue

                    val srcMat = MatOfPoint2f(*ptsSrcList.toTypedArray())
                    val dstMat = MatOfPoint2f(*ptsDstList.toTypedArray())
                    val inlierMask = Mat()

                    val hMat = Calib3d.findHomography(
                        srcMat,
                        dstMat,
                        Calib3d.RANSAC,
                        4.0,
                        inlierMask
                    )
                    srcMat.release()
                    dstMat.release()

                    if (!hMat.empty() && hMat.rows() == 3 && hMat.cols() == 3) {
                        val hArr = DoubleArray(9)
                        hMat.get(0, 0, hArr)

                        var inlierCount = 0
                        val maskBytes = ByteArray(inlierMask.rows())
                        if (maskBytes.isNotEmpty()) {
                            inlierMask.get(0, 0, maskBytes)
                            for (b in maskBytes) {
                                if (b.toInt() != 0) inlierCount++
                            }
                        }

                        val inlierRatio = inlierCount.toDouble() / ptsSrcList.size.toDouble()
                        val det2x2 = hArr[0] * hArr[4] - hArr[1] * hArr[3]
                        val isWellConditioned =
                            inlierCount >= 14 &&
                                inlierRatio >= 0.20 &&
                                det2x2 in 0.20..5.0 &&
                                abs(hArr[6]) < 0.0025 &&
                                abs(hArr[7]) < 0.0025

                        if (isWellConditioned) {
                            val invH = invert3x3(hArr)
                            if (invH != null) {
                                adjacency[i].add(PairEdge(fromIdx = j, toIdx = i, hFromToTarget = hArr, inliers = inlierCount))
                                adjacency[j].add(PairEdge(fromIdx = i, toIdx = j, hFromToTarget = invH, inliers = inlierCount))
                            }
                        }
                    }

                    hMat.release()
                    inlierMask.release()
                }
            }

            // Temukan komponen terhubung terbesar agar urutan foto bebas (kiri-kanan / acak)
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
                    message = "Area overlap antar foto tidak cukup terdeteksi. Pastikan setiap foto bertumpuk minimal 25–35% dengan tekstur objek yang jelas."
                )
            }

            // Pilih frame tengah sebagai Anchor agar akumulasi distorsi perspektif seminimal mungkin
            val anchorIdx = selectCentralAnchor(bestComponent, adjacency)
            val globalH = arrayOfNulls<DoubleArray>(n)
            val treeOrder = ArrayList<Int>(bestComponent.size)
            val inTree = BooleanArray(n)

            globalH[anchorIdx] = identity3x3()
            inTree[anchorIdx] = true
            treeOrder.add(anchorIdx)

            // Maximum Spanning Tree (Prim) berdasarkan jumlah RANSAC inliers tertinggi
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

            // Koreksi kemiringan garis horizon (Wave / Horizon Leveling)
            if (config.waveCorrection && config.mode == StitchMode.PANORAMA && treeOrder.size >= 2) {
                applyHorizonLeveling(frames, treeOrder, globalH)
            }

            onProgress("Menghitung kanvas panorama, kompensasi eksposur & feather blending...")

            // Hitung bounding box global seluruh frame yang terhubung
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

            // Batasi dimensi kanvas maksimal agar aman di memori perangkat (maks ~50 MP / 12.000 px)
            val maxEdgeLimit = 12000.0
            val maxAreaLimit = 50_000_000.0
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

            try {
                treeOrder.forEachIndexed { stepIdx, frameIdx ->
                    onProgress("Menyatukan frame ${stepIdx + 1}/${treeOrder.size} (Exposure & Seam Blending)...")
                    val finalH = multiply3x3(normTransform, globalH[frameIdx]!!)
                    val hCv = Mat(3, 3, CvType.CV_64FC1)
                    hCv.put(0, 0, finalH)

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

                    // Kompensasi eksposur & white-balance pada area overlap
                    if (stepIdx > 0) {
                        compensateExposureInOverlap(accumBgr, accumWeight, frameFloat, warpedMask)
                    }

                    // Distance-transform feather weight agar sambungan mulus tanpa garis
                    val distWeight = Mat()
                    Imgproc.distanceTransform(warpedMask, distWeight, Imgproc.DIST_L2, 5)
                    warpedMask.release()

                    // Kuadratkan bobot jarak agar bagian tengah frame lebih dominan daripada tepi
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

                onProgress("Merender hasil akhir resolusi penuh...")
                val finalWeight3C = Mat()
                Imgproc.cvtColor(accumWeight, finalWeight3C, Imgproc.COLOR_GRAY2BGR)
                Core.max(finalWeight3C, Scalar(1e-5, 1e-5, 1e-5), finalWeight3C)

                val blendedFloat = Mat()
                Core.divide(accumBgr, finalWeight3C, blendedFloat)
                finalWeight3C.release()

                val blendedBgr = Mat()
                blendedFloat.convertTo(blendedBgr, CvType.CV_8UC3)
                blendedFloat.release()

                val croppedBgr = if (config.autoCropBorders) {
                    cropBlackBorders(blendedBgr)
                } else {
                    blendedBgr.clone()
                }
                blendedBgr.release()

                val outRgba = Mat()
                Imgproc.cvtColor(croppedBgr, outRgba, Imgproc.COLOR_BGR2RGBA)
                croppedBgr.release()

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
                    message = "CebongRamic berhasil menggabungkan ${treeOrder.size} foto$skippedNote menjadi${resultBitmap.width} × ${resultBitmap.height} px dalam${String.format(Locale.US, "%.2f", elapsed / 1000.0)} dtk."
                )
            } finally {
                accumBgr.release()
                accumWeight.release()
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

    private fun cylindricalProject(srcBgr: Mat): Pair<Mat, Mat> {
        val w = srcBgr.cols()
        val h = srcBgr.rows()
        val cx = w / 2.0
        val cy = h / 2.0
        val focal = 0.85 * max(w, h).toDouble()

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
        frames: List<FrameData>,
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

        // Terapkan leveling hanya jika bentang horizontal lebih lebar dari vertikal
        if ((maxX - minX) > (maxY - minY) * 1.2 && sXX > 1.0) {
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
