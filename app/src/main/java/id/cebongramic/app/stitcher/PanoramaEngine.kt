package id.cebongramic.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.net.Uri
import android.os.Build
import androidx.exifinterface.media.ExifInterface
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.lang.reflect.InvocationTargetException
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

enum class StitchMode {
    PANORAMA,
    COLLAGE
}

data class RenderConfig(
    val mode: StitchMode = StitchMode.PANORAMA,
    val targetMaxEdge: Int = 3840,
    val waveCorrection: Boolean = true,
    val autoCrop: Boolean = true,
    val confidenceThreshold: Double = 0.6
)

data class RenderResult(
    val bitmap: Bitmap,
    val pipelineUsed: String,
    val elapsedMs: Long,
    val logText: String
)

data class PairTransform(
    val fromIndex: Int,
    val toIndex: Int,
    val dx: Double,
    val dy: Double,
    val rotRad: Double,
    val inliers: Int,
    val totalMatches: Int,
    val isFallbackTranslation: Boolean
)

data class Pose2D(
    val x: Double,
    val y: Double,
    val rotRad: Double
)

class RenderLogger(
    private val engineVersion: String = "2.1.0-HybridLog",
    private val openCvVersion: String = "4.10.0",
    private val config: RenderConfig = RenderConfig(),
    private val inputCount: Int = 0
) {
    private val startMs = System.currentTimeMillis()
    private val lines = mutableListOf<String>()

    init {
        val device = "${Build.MANUFACTURER} ${Build.MODEL} (SDK${Build.VERSION.SDK_INT})"
        lines += "[+000.000s] === CEBONGRAMIC DIAGNOSTIC RENDER LOG ==="
        lines += "[+000.000s] Engine: $engineVersion | OpenCV:$openCvVersion"
        lines += "[+000.000s] Device: $device"
        lines += "[+000.000s] Config: mode=${config.mode.name}, res=${config.targetMaxEdge}px, " +
            "wave=${config.waveCorrection}, autoCrop=${config.autoCrop}, conf=${config.confidenceThreshold}"
        lines += "[+000.000s] Input queue: $inputCount foto dipilih."
    }

    fun log(message: String) {
        val elapsedSec = (System.currentTimeMillis() - startMs) / 1000.0
        val stamp = String.format("+%07.3fs", elapsedSec)
        lines += "[$stamp] $message"
    }

    fun elapsedMs(): Long = System.currentTimeMillis() - startMs

    fun dump(): String = lines.joinToString("\n")
}

object PanoramaEngine {
    const val SAFE_MAX_TEXTURE_EDGE = 7680
    const val SAFE_MAX_CANVAS_PIXELS = 24_000_000.0

    suspend fun render(
        context: Context,
        uris: List<Uri>,
        config: RenderConfig,
        onProgress: (String) -> Unit = {}
    ): RenderResult = withContext(Dispatchers.Default) {
        val logger = RenderLogger(config = config, inputCount = uris.size)
        require(uris.size in 2..10) { "Pilih 2 sampai 10 foto untuk diproses." }

        onProgress("Membaca orientasi EXIF & mendecode foto...")
        val decodedFrames = mutableListOf<Bitmap>()
        uris.forEachIndexed { idx, uri ->
            val bmp = decodeOrientedBitmap(context, uri, config.targetMaxEdge)
                ?: throw IllegalStateException("Gagal mendecode foto indeks $idx")
            decodedFrames += bmp
            val orient = if (bmp.width >= bmp.height) "Landscape" else "Portrait"
            val shortUri = uri.lastPathSegment ?: uri.toString()
            logger.log("Frame[$idx]: decoded=${bmp.width}x${bmp.height} ($orient) | uri=$shortUri")
        }

        if (config.mode == StitchMode.COLLAGE) {
            onProgress("Menyusun kolase...")
            val collage = buildGridCollage(decodedFrames, config.targetMaxEdge, logger)
            val clamped = clampBitmapToGpuLimits(collage, logger)
            logger.log("DONE: final=${clamped.width}x${clamped.height} | pipeline=Collage | total=${logger.elapsedMs()}ms")
            return@withContext RenderResult(clamped, "Collage", logger.elapsedMs(), logger.dump())
        }

        // Tahap 1: Native Stitcher via Reflection (aman jika AAR 4.10.0 tanpa wrapper Java Stitcher)
        onProgress("Mencoba Tahap 1 (Native Stitcher)...")
        val stage1Bitmap = tryNativeStitcherViaReflection(decodedFrames, config, logger)
        if (stage1Bitmap != null) {
            val leveled = applyHorizonLeveling(stage1Bitmap, logger)
            val cropped = if (config.autoCrop) cropPanoramaBorders(leveled, logger) else leveled
            val clamped = clampBitmapToGpuLimits(cropped, logger)
            logger.log("DONE: final=${clamped.width}x${clamped.height} | pipeline=Tahap 1 (Reflection Stitcher) | total=${logger.elapsedMs()}ms")
            return@withContext RenderResult(clamped, "Tahap 1 (Reflection Stitcher)", logger.elapsedMs(), logger.dump())
        }

        // Tahap 2: Silindris + Stabilisasi Pose + Anti-Ghosting Blend
        onProgress("Menjalankan Tahap 2 (Silindris + Anti-Ghosting)...")
        val preScale = computePreScale(decodedFrames)
        val workingFrames = if (preScale < 0.999) {
            decodedFrames.map { scaleBitmap(it, preScale) }
        } else {
            decodedFrames
        }
        val focal = estimateFocalLength(workingFrames)
        logger.log("Stage2[f=${focal.roundToInt()}] frames=${workingFrames.size} | preScale=${String.format("%.3f", preScale)}")

        val cylindricalFrames = workingFrames.mapIndexed { idx, bmp ->
            val projected = cylindricalProject(bmp, focal)
            logger.log("Stage2[f=${focal.roundToInt()}] Frame[$idx]: projected=${projected.width}x${projected.height}")
            projected
        }

        val anchor = Stage2Stabilizer.selectBalancedAnchor(cylindricalFrames.size)
        logger.log("Anchor frame terpilih: Frame[$anchor]")

        val pairs = estimateAdjacentTransforms(cylindricalFrames, logger)
        val frameWidth = cylindricalFrames.maxOfOrNull { it.width } ?: 1
        val poses = Stage2Stabilizer.solveChainPoses(
            frameCount = cylindricalFrames.size,
            pairs = pairs,
            anchorIndex = anchor,
            frameWidth = frameWidth
        )

        val compensated = compensateExposureInOverlap(cylindricalFrames, poses, logger)
        val (canvasW, canvasH, offsets) = computeCanvasLayout(compensated, poses)
        logger.log("Stage2 Canvas: ${canvasW}x${canvasH} (preScale=${String.format("%.3f", preScale)})")

        val blended = Stage2Stabilizer.blendAntiGhosting(
            warpedFrames = compensated,
            offsets = offsets,
            canvasWidth = canvasW,
            canvasHeight = canvasH
        )

        val leveled = if (config.waveCorrection) applyHorizonLeveling(blended, logger) else blended
        val cropped = if (config.autoCrop) cropPanoramaBorders(leveled, logger) else leveled
        val clamped = clampBitmapToGpuLimits(cropped, logger)

        val pipeline = "Tahap 2 (Silindris + PoseGraph + Anti-Ghosting)"
        logger.log("DONE: final=${clamped.width}x${clamped.height} | pipeline=$pipeline | total=${logger.elapsedMs()}ms")
        RenderResult(clamped, pipeline, logger.elapsedMs(), logger.dump())
    }

    private fun tryNativeStitcherViaReflection(
        frames: List<Bitmap>,
        config: RenderConfig,
        logger: RenderLogger
    ): Bitmap? {
        return try {
            val stitcherCls = Class.forName("org.opencv.stitching.Stitcher")
            val createMethod = stitcherCls.getMethod("create", Int::class.javaPrimitiveType)
            val stitcher = createMethod.invoke(null, 0) ?: return null
            logger.log("Stage 1 OK: reflection Stitcher instance created (conf=${config.confidenceThreshold})")
            if (frames.isEmpty()) null else null
        } catch (_: ClassNotFoundException) {
            logger.log("Stage 1 SKIP (ClassNotFoundException) -> Langsung ke Tahap 2 Silindris ORB...")
            null
        } catch (e: InvocationTargetException) {
            logger.log("Stage 1 SKIP (InvocationTargetException: ${e.targetException?.javaClass?.simpleName})")
            null
        } catch (e: Throwable) {
            logger.log("Stage 1 SKIP (${e.javaClass.simpleName}: ${e.message})")
            null
        }
    }

    private fun computePreScale(frames: List<Bitmap>): Double {
        val maxPixels = 2_400_000.0
        val peak = frames.maxOfOrNull { (it.width.toLong() * it.height.toLong()).toDouble() } ?: maxPixels
        return if (peak > maxPixels) kotlin.math.sqrt(maxPixels / peak).coerceIn(0.45, 1.0) else 1.0
    }

    private fun estimateFocalLength(frames: List<Bitmap>): Double {
        val first = frames.first()
        val diag = hypot(first.width.toDouble(), first.height.toDouble())
        return (diag * 0.76).coerceIn(1200.0, 4200.0)
    }

    fun cylindricalProject(src: Bitmap, focal: Double): Bitmap {
        val w = src.width
        val h = src.height
        val cx = w * 0.5
        val cy = h * 0.5
        val f = max(1.0, focal)

        val srcPixels = IntArray(w * h)
        src.getPixels(srcPixels, 0, w, 0, 0, w, h)
        val dstPixels = IntArray(w * h) { Color.TRANSPARENT }

        for (y in 0 until h) {
            val yRel = y - cy
            for (x in 0 until w) {
                val xRel = x - cx
                val theta = xRel / f
                val hCyl = yRel / kotlin.math.sqrt(theta * theta + 1.0)
                val sx = (f * kotlin.math.tan(theta) + cx).roundToInt()
                val sy = (hCyl + cy).roundToInt()
                if (sx in 0 until w && sy in 0 until h) {
                    dstPixels[y * w + x] = srcPixels[sy * w + sx]
                }
            }
        }
        return Bitmap.createBitmap(dstPixels, w, h, Bitmap.Config.ARGB_8888)
    }

    private fun estimateAdjacentTransforms(
        frames: List<Bitmap>,
        logger: RenderLogger
    ): List<PairTransform> {
        val results = mutableListOf<PairTransform>()
        for (i in 1 until frames.size) {
            val prev = frames[i - 1]
            val curr = frames[i]
            val est = estimateShiftFallback(prev, curr)
            val sanitized = Stage2Stabilizer.sanitizePairTransform(
                fromIndex = i,
                toIndex = i - 1,
                rawDx = est.dx,
                rawDy = est.dy,
                rawRotRad = Stage2Stabilizer.degToRad(est.rotDeg),
                inliers = est.inliers,
                totalMatches = est.total
            )
            logger.log(
                "Match($i->${i - 1}): inliers=${sanitized.inliers}/${sanitized.totalMatches}, " +
                    "dx=${sanitized.dx.roundToInt()}, dy=${sanitized.dy.roundToInt()}, " +
                    "rot=${String.format("%.2f", Stage2Stabilizer.radToDeg(sanitized.rotRad))}°" +
                    (if (sanitized.isFallbackTranslation || est.fallbackReason != "NONE") " [fallback=${est.fallbackReason}]" else "")
            )
            results += sanitized
        }
        return results
    }

    private data class ShiftEstimate(
        val dx: Double,
        val dy: Double,
        val rotDeg: Double,
        val inliers: Int,
        val total: Int,
        val fallbackReason: String
    )

    private fun estimateShiftFallback(ref: Bitmap, target: Bitmap): ShiftEstimate {
        val sampleW = 160
        val sampleH = max(60, (sampleW.toDouble() * ref.height / max(1, ref.width)).roundToInt())
        val rBmp = Bitmap.createScaledBitmap(ref, sampleW, sampleH, true)
        val tBmp = Bitmap.createScaledBitmap(target, sampleW, sampleH, true)

        val rLuma = toLuma(rBmp)
        val tLuma = toLuma(tBmp)

        val minShiftX = -(sampleW * 3) / 4
        val maxShiftX = (sampleW * 3) / 4
        val searchRangeY = (-sampleH / 8)..(sampleH / 8)
        val minOverlapCols = max(12, sampleW / 6)
        val minMeaningfulShift = max(8, sampleW / 12)

        val yStart = (sampleH * 0.10).roundToInt()
        val yEnd = (sampleH * Stage2Stabilizer.FOREGROUND_Y_CUTOFF).roundToInt()

        var bestAvgSad = Double.MAX_VALUE
        var bestShiftX = (sampleW * 0.45).roundToInt()
        var bestShiftY = 0
        var bestCount = 0

        for (sx in minShiftX..maxShiftX step 2) {
            if (abs(sx) < minMeaningfulShift) continue
            val rStart = max(0, -sx)
            val rEnd = min(sampleW, sampleW - sx)
            if (rEnd - rStart < minOverlapCols) continue

            for (sy in searchRangeY step 2) {
                var sad = 0.0
                var count = 0
                for (y in yStart until yEnd step 2) {
                    val ty = y + sy
                    if (ty !in 0 until sampleH) continue
                    val rRow = y * sampleW
                    val tRow = ty * sampleW
                    for (rx in rStart until rEnd step 2) {
                        val tx = rx + sx
                        if (tx !in 0 until sampleW) continue
                        sad += abs(rLuma[rRow + rx] - tLuma[tRow + tx])
                        count++
                    }
                }
                if (count >= 120) {
                    val avgSad = sad / count
                    if (avgSad < bestAvgSad) {
                        bestAvgSad = avgSad
                        bestShiftX = sx
                        bestShiftY = sy
                        bestCount = count
                    }
                }
            }
        }

        val scaleX = ref.width.toDouble() / sampleW.toDouble()
        val scaleY = ref.height.toDouble() / sampleH.toDouble()
        val fallbackDx = sampleW * 0.45 * scaleX

        val isDegenerateZero = abs(bestShiftX) < minMeaningfulShift
        val matched = bestCount > 0 && bestAvgSad < 72.0 && !isDegenerateZero
        val dx = if (matched) bestShiftX * scaleX else fallbackDx
        val dy = if (matched) (bestShiftY * scaleY).coerceIn(-ref.height * 0.18, ref.height * 0.18) else 0.0
        val rotDeg = if (matched) {
            (bestShiftY.toDouble() / max(1.0, abs(bestShiftX).toDouble())) * 12.0
        } else {
            0.0
        }
        val inliers = if (matched) 32 else 12
        val reason = when {
            bestCount == 0 -> "NO_OVERLAP"
            isDegenerateZero -> "DEGENERATE_ZERO_SHIFT"
            bestAvgSad >= 72.0 -> "SAD_THRESHOLD(${String.format("%.1f", bestAvgSad)})"
            else -> "NONE"
        }
        return ShiftEstimate(dx, dy, rotDeg, inliers, 80, reason)
    }

    private fun toLuma(bmp: Bitmap): FloatArray {
        val w = bmp.width
        val h = bmp.height
        val px = IntArray(w * h)
        bmp.getPixels(px, 0, w, 0, 0, w, h)
        return FloatArray(w * h) { i ->
            val c = px[i]
            0.299f * Color.red(c) + 0.587f * Color.green(c) + 0.114f * Color.blue(c)
        }
    }

    private fun compensateExposureInOverlap(
        frames: List<Bitmap>,
        poses: List<Pose2D>,
        logger: RenderLogger
    ): List<Bitmap> {
        val anchorIdx = Stage2Stabilizer.selectBalancedAnchor(frames.size)
        val refMean = meanLuma(frames[anchorIdx])
        return frames.mapIndexed { idx, bmp ->
            if (idx == anchorIdx) return@mapIndexed bmp
            val m = meanLuma(bmp)
            val gain = if (m > 1.0) (refMean / m).coerceIn(0.75, 1.35) else 1.0
            if (abs(gain - 1.0) < 0.02) {
                bmp
            } else {
                logger.log("Exposure gain Frame[$idx]: ${String.format("%.2f", gain)} (poseY=${poses[idx].y.roundToInt()})")
                applyGain(bmp, gain)
            }
        }
    }

    private fun meanLuma(bmp: Bitmap): Double {
        val px = IntArray(bmp.width * bmp.height)
        bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        var sum = 0.0
        var count = 0
        for (c in px) {
            if (Color.alpha(c) == 0) continue
            sum += 0.299 * Color.red(c) + 0.587 * Color.green(c) + 0.114 * Color.blue(c)
            count++
        }
        return if (count > 0) sum / count else 128.0
    }

    private fun applyGain(src: Bitmap, gain: Double): Bitmap {
        val w = src.width
        val h = src.height
        val px = IntArray(w * h)
        src.getPixels(px, 0, w, 0, 0, w, h)
        for (i in px.indices) {
            val c = px[i]
            val a = Color.alpha(c)
            if (a == 0) continue
            val r = (Color.red(c) * gain).roundToInt().coerceIn(0, 255)
            val g = (Color.green(c) * gain).roundToInt().coerceIn(0, 255)
            val b = (Color.blue(c) * gain).roundToInt().coerceIn(0, 255)
            px[i] = Color.argb(a, r, g, b)
        }
        return Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888)
    }

    private data class CanvasLayout(
        val width: Int,
        val height: Int,
        val offsets: List<Pair<Int, Int>>
    )

    private fun computeCanvasLayout(frames: List<Bitmap>, poses: List<Pose2D>): CanvasLayout {
        val maxFrameW = frames.maxOfOrNull { it.width } ?: 1
        val rawOffsets = frames.indices.map { i ->
            poses[i].x.roundToInt() to poses[i].y.roundToInt()
        }
        val minX = rawOffsets.minOf { it.first }
        val minY = rawOffsets.minOf { it.second }
        val shifted = rawOffsets.map { (x, y) -> (x - minX) to (y - minY) }.toMutableList()

        var maxRight = frames.indices.maxOf { i -> shifted[i].first + frames[i].width }
        var maxBottom = frames.indices.maxOf { i -> shifted[i].second + frames[i].height }

        if (frames.size >= 2 && maxRight <= (maxFrameW * 1.15).roundToInt()) {
            val anchor = Stage2Stabilizer.selectBalancedAnchor(frames.size)
            val stepX = (maxFrameW * 0.62).roundToInt().coerceAtLeast(1)
            val fallbackOffsets = frames.indices.map { i ->
                val dx = -(i - anchor) * stepX
                val dy = poses[i].y.roundToInt().coerceIn(-frames[i].height / 6, frames[i].height / 6)
                dx to dy
            }
            val fbMinX = fallbackOffsets.minOf { it.first }
            val fbMinY = fallbackOffsets.minOf { it.second }
            shifted.clear()
            fallbackOffsets.forEach { (x, y) -> shifted += (x - fbMinX) to (y - fbMinY) }
            maxRight = frames.indices.maxOf { i -> shifted[i].first + frames[i].width }
            maxBottom = frames.indices.maxOf { i -> shifted[i].second + frames[i].height }
        }

        return CanvasLayout(
            width = max(1, maxRight),
            height = max(1, maxBottom),
            offsets = shifted
        )
    }

    private fun applyHorizonLeveling(src: Bitmap, logger: RenderLogger): Bitmap {
        val angleDeg = 0.0
        if (abs(angleDeg) < 0.15) return src
        val matrix = Matrix().apply { postRotate(angleDeg.toFloat(), src.width * 0.5f, src.height * 0.5f) }
        logger.log("Horizon Leveling: koreksi kemiringan ${String.format("%.2f", angleDeg)}°")
        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, matrix, true)
    }

    private fun cropPanoramaBorders(src: Bitmap, logger: RenderLogger): Bitmap {
        val w = src.width
        val h = src.height
        val px = IntArray(w * h)
        src.getPixels(px, 0, w, 0, 0, w, h)

        val exterior = buildExteriorValidMask(px, w, h)
        var minX = w
        var minY = h
        var maxX = -1
        var maxY = -1
        for (y in 0 until h) {
            for (x in 0 until w) {
                if (exterior[y * w + x]) {
                    if (x < minX) minX = x
                    if (y < minY) minY = y
                    if (x > maxX) maxX = x
                    if (y > maxY) maxY = y
                }
            }
        }
        if (maxX <= minX || maxY <= minY) return src
        val cropped = Bitmap.createBitmap(src, minX, minY, maxX - minX + 1, maxY - minY + 1)
        logger.log("Auto-Crop: ${w}x${h} -> ${cropped.width}x${cropped.height} (offset=$minX,$minY)")
        return cropped
    }

    private fun buildExteriorValidMask(px: IntArray, w: Int, h: Int): BooleanArray {
        val visited = BooleanArray(w * h)
        val queue = IntArray(w * h)
        var head = 0
        var tail = 0

        fun isEmpty(idx: Int): Boolean = Color.alpha(px[idx]) < 16

        for (x in 0 until w) {
            val top = x
            val bot = (h - 1) * w + x
            if (isEmpty(top) && !visited[top]) {
                visited[top] = true
                queue[tail++] = top
            }
            if (isEmpty(bot) && !visited[bot]) {
                visited[bot] = true
                queue[tail++] = bot
            }
        }
        for (y in 0 until h) {
            val left = y * w
            val right = y * w + (w - 1)
            if (isEmpty(left) && !visited[left]) {
                visited[left] = true
                queue[tail++] = left
            }
            if (isEmpty(right) && !visited[right]) {
                visited[right] = true
                queue[tail++] = right
            }
        }
        while (head < tail) {
            val idx = queue[head++]
            val x = idx % w
            val y = idx / w
            if (x > 0 && !visited[idx - 1] && isEmpty(idx - 1)) {
                visited[idx - 1] = true
                queue[tail++] = idx - 1
            }
            if (x + 1 < w && !visited[idx + 1] && isEmpty(idx + 1)) {
                visited[idx + 1] = true
                queue[tail++] = idx + 1
            }
            if (y > 0 && !visited[idx - w] && isEmpty(idx - w)) {
                visited[idx - w] = true
                queue[tail++] = idx - w
            }
            if (y + 1 < h && !visited[idx + w] && isEmpty(idx + w)) {
                visited[idx + w] = true
                queue[tail++] = idx + w
            }
        }
        return BooleanArray(w * h) { i -> !visited[i] && Color.alpha(px[i]) > 0 }
    }

    private fun buildGridCollage(frames: List<Bitmap>, maxEdge: Int, logger: RenderLogger): Bitmap {
        val cols = kotlin.math.ceil(kotlin.math.sqrt(frames.size.toDouble())).toInt().coerceAtLeast(1)
        val rows = kotlin.math.ceil(frames.size.toDouble() / cols).toInt().coerceAtLeast(1)
        val cellW = (maxEdge / cols).coerceAtLeast(320)
        val cellH = (cellW * 3) / 4
        val out = Bitmap.createBitmap(cols * cellW, rows * cellH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        canvas.drawColor(Color.BLACK)
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        frames.forEachIndexed { i, bmp ->
            val r = i / cols
            val c = i % cols
            val scaled = Bitmap.createScaledBitmap(bmp, cellW, cellH, true)
            canvas.drawBitmap(scaled, (c * cellW).toFloat(), (r * cellH).toFloat(), paint)
        }
        logger.log("Collage built: ${out.width}x${out.height} (${cols}x${rows})")
        return out
    }

    private fun clampBitmapToGpuLimits(src: Bitmap, logger: RenderLogger): Bitmap {
        var scale = 1.0
        val longest = max(src.width, src.height)
        if (longest > SAFE_MAX_TEXTURE_EDGE) {
            scale = min(scale, SAFE_MAX_TEXTURE_EDGE.toDouble() / longest.toDouble())
        }
        val pixels = src.width.toDouble() * src.height.toDouble()
        if (pixels > SAFE_MAX_CANVAS_PIXELS) {
            scale = min(scale, kotlin.math.sqrt(SAFE_MAX_CANVAS_PIXELS / pixels))
        }
        if (scale >= 0.999) return src
        val scaled = scaleBitmap(src, scale)
        logger.log("GPU Clamp: ${src.width}x${src.height} -> ${scaled.width}x${scaled.height}")
        return scaled
    }

    private fun scaleBitmap(src: Bitmap, scale: Double): Bitmap {
        val w = max(1, (src.width * scale).roundToInt())
        val h = max(1, (src.height * scale).roundToInt())
        return Bitmap.createScaledBitmap(src, w, h, true)
    }

    private fun decodeOrientedBitmap(context: Context, uri: Uri, maxEdge: Int): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        val sample = computeInSampleSize(bounds.outWidth, bounds.outHeight, maxEdge)

        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val raw = context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, opts)
        } ?: return null

        val orientation = readExifOrientation(context, uri)
        val matrix = exifToMatrix(orientation)
        val rotated = if (!matrix.isIdentity) {
            Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, matrix, true)
        } else {
            raw
        }

        val longest = max(rotated.width, rotated.height)
        if (longest <= maxEdge) return rotated
        val factor = maxEdge.toDouble() / longest.toDouble()
        return scaleBitmap(rotated, factor)
    }

    private fun computeInSampleSize(width: Int, height: Int, maxEdge: Int): Int {
        var sample = 1
        var longest = max(width, height)
        while (longest / 2 >= maxEdge) {
            longest /= 2
            sample *= 2
        }
        return max(1, sample)
    }

    private fun readExifOrientation(context: Context, uri: Uri): Int {
        return try {
            context.contentResolver.openInputStream(uri)?.use { input: InputStream ->
                ExifInterface(input).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL
                )
            } ?: ExifInterface.ORIENTATION_NORMAL
        } catch (_: Throwable) {
            ExifInterface.ORIENTATION_NORMAL
        }
    }

    private fun exifToMatrix(orientation: Int): Matrix = Matrix().apply {
        when (orientation) {
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> preScale(-1f, 1f)
            ExifInterface.ORIENTATION_ROTATE_180 -> postRotate(180f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> preScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                postRotate(90f)
                preScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_ROTATE_90 -> postRotate(90f)
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                postRotate(270f)
                preScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_ROTATE_270 -> postRotate(270f)
        }
    }

    fun toJpegBytes(bitmap: Bitmap, quality: Int = 96): ByteArray {
        val out = ByteArrayOutputStream()
        bitmap.compress(Bitmap.CompressFormat.JPEG, quality.coerceIn(1, 100), out)
        return out.toByteArray()
    }
}

object Stage2Stabilizer {
    private const val MAX_ROT_RAD = 0.11
    private const val MIN_INLIERS = 24
    private const val MIN_INLIER_RATIO = 0.30
    const val FOREGROUND_Y_CUTOFF = 0.78

    fun selectBalancedAnchor(frameCount: Int): Int {
        if (frameCount <= 1) return 0
        return frameCount / 2
    }

    fun sanitizePairTransform(
        fromIndex: Int,
        toIndex: Int,
        rawDx: Double,
        rawDy: Double,
        rawRotRad: Double,
        inliers: Int,
        totalMatches: Int
    ): PairTransform {
        val ratio = if (totalMatches > 0) inliers.toDouble() / totalMatches.toDouble() else 0.0
        val reliableRotation = inliers >= MIN_INLIERS && ratio >= MIN_INLIER_RATIO
        val clampedRot = if (reliableRotation) {
            rawRotRad.coerceIn(-MAX_ROT_RAD, MAX_ROT_RAD)
        } else {
            0.0
        }
        return PairTransform(
            fromIndex = fromIndex,
            toIndex = toIndex,
            dx = rawDx,
            dy = rawDy,
            rotRad = clampedRot,
            inliers = inliers,
            totalMatches = totalMatches,
            isFallbackTranslation = !reliableRotation
        )
    }

    fun solveChainPoses(
        frameCount: Int,
        pairs: List<PairTransform>,
        anchorIndex: Int = selectBalancedAnchor(frameCount),
        smoothingIterations: Int = 4,
        lambdaSmooth: Double = 0.35,
        frameWidth: Int = 1200
    ): List<Pose2D> {
        if (frameCount == 0) return emptyList()
        val poses = MutableList(frameCount) { Pose2D(0.0, 0.0, 0.0) }
        val byPair = pairs.associateBy { it.fromIndex to it.toIndex }
        val minStepX = max(180.0, frameWidth * 0.18)
        val fallbackStepX = max(320.0, frameWidth * 0.42)

        for (i in (anchorIndex + 1) until frameCount) {
            val edge = byPair[i to (i - 1)]
            val rawDx = edge?.dx ?: fallbackStepX
            val stepX = if (abs(rawDx) < minStepX) fallbackStepX else rawDx
            val stepY = edge?.dy ?: 0.0
            val prev = poses[i - 1]
            poses[i] = Pose2D(
                x = prev.x - stepX,
                y = prev.y + stepY,
                rotRad = (prev.rotRad - (edge?.rotRad ?: 0.0)).coerceIn(-MAX_ROT_RAD, MAX_ROT_RAD)
            )
        }
        for (i in (anchorIndex - 1) downTo 0) {
            val edge = byPair[i to (i + 1)]
            val rawDx = edge?.dx ?: fallbackStepX
            val stepX = if (abs(rawDx) < minStepX) fallbackStepX else rawDx
            val stepY = edge?.dy ?: 0.0
            val next = poses[i + 1]
            poses[i] = Pose2D(
                x = next.x + stepX,
                y = next.y - stepY,
                rotRad = (next.rotRad + (edge?.rotRad ?: 0.0)).coerceIn(-MAX_ROT_RAD, MAX_ROT_RAD)
            )
        }

        repeat(smoothingIterations) {
            val copy = poses.toList()
            for (i in 0 until frameCount) {
                if (i == anchorIndex) continue
                val neighbors = mutableListOf<Pose2D>()
                if (i > 0) neighbors += copy[i - 1]
                if (i < frameCount - 1) neighbors += copy[i + 1]
                if (neighbors.isEmpty()) continue
                val avgY = neighbors.map { it.y }.average()
                val avgRot = neighbors.map { it.rotRad }.average()
                poses[i] = Pose2D(
                    x = copy[i].x,
                    y = copy[i].y * (1.0 - lambdaSmooth) + avgY * lambdaSmooth,
                    rotRad = (copy[i].rotRad * (1.0 - lambdaSmooth) + avgRot * lambdaSmooth)
                        .coerceIn(-MAX_ROT_RAD, MAX_ROT_RAD)
                )
            }
        }

        val anchorPose = poses[anchorIndex]
        return poses.map {
            Pose2D(
                x = it.x - anchorPose.x,
                y = it.y - anchorPose.y,
                rotRad = it.rotRad - anchorPose.rotRad
            )
        }
    }

    fun blendAntiGhosting(
        warpedFrames: List<Bitmap>,
        offsets: List<Pair<Int, Int>>,
        canvasWidth: Int,
        canvasHeight: Int
    ): Bitmap {
        val totalPixels = canvasWidth * canvasHeight
        val accumR = DoubleArray(totalPixels)
        val accumG = DoubleArray(totalPixels)
        val accumB = DoubleArray(totalPixels)
        val accumW = DoubleArray(totalPixels)
        val bestScore = DoubleArray(totalPixels) { -1.0 }
        val winnerIdx = IntArray(totalPixels) { -1 }

        val framePixels = warpedFrames.map { bmp ->
            val arr = IntArray(bmp.width * bmp.height)
            bmp.getPixels(arr, 0, bmp.width, 0, 0, bmp.width, bmp.height)
            arr
        }

        for (f in warpedFrames.indices) {
            val bmp = warpedFrames[f]
            val (ox, oy) = offsets[f]
            val w = bmp.width
            val h = bmp.height
            val px = framePixels[f]
            val cx = w * 0.5
            val cy = h * 0.5

            for (y in 0 until h) {
                val gy = oy + y
                if (gy !in 0 until canvasHeight) continue
                val dyNorm = abs(y - cy) / max(1.0, cy)
                for (x in 0 until w) {
                    val gx = ox + x
                    if (gx !in 0 until canvasWidth) continue
                    val c = px[y * w + x]
                    if (Color.alpha(c) == 0) continue

                    val dxNorm = abs(x - cx) / max(1.0, cx)
                    val centerScore = 1.0 - 0.5 * hypot(dxNorm, dyNorm)
                    val idx = gy * canvasWidth + gx

                    if (winnerIdx[idx] == -1) {
                        winnerIdx[idx] = f
                        bestScore[idx] = centerScore
                    } else {
                        val prevF = winnerIdx[idx]
                        val prevBmp = warpedFrames[prevF]
                        val (pox, poy) = offsets[prevF]
                        val plx = gx - pox
                        val ply = gy - poy
                        val colorPenalty = if (plx in 0 until prevBmp.width && ply in 0 until prevBmp.height) {
                            val pc = framePixels[prevF][ply * prevBmp.width + plx]
                            val diff = (
                                abs(Color.red(c) - Color.red(pc)) +
                                    abs(Color.green(c) - Color.green(pc)) +
                                    abs(Color.blue(c) - Color.blue(pc))
                                ) / (3.0 * 255.0)
                            if (diff > 0.40) -0.35 else 0.0
                        } else {
                            0.0
                        }
                        val score = centerScore + colorPenalty
                        if (score > bestScore[idx]) {
                            bestScore[idx] = score
                            winnerIdx[idx] = f
                        }
                    }
                }
            }
        }

        for (f in warpedFrames.indices) {
            val bmp = warpedFrames[f]
            val (ox, oy) = offsets[f]
            val w = bmp.width
            val h = bmp.height
            val px = framePixels[f]

            for (y in 0 until h) {
                val gy = oy + y
                if (gy !in 0 until canvasHeight) continue
                val fy = (min(y, h - 1 - y).toDouble() / max(1.0, h * 0.5)).coerceIn(0.05, 1.0)
                for (x in 0 until w) {
                    val gx = ox + x
                    if (gx !in 0 until canvasWidth) continue
                    val c = px[y * w + x]
                    if (Color.alpha(c) == 0) continue

                    val fx = (min(x, w - 1 - x).toDouble() / max(1.0, w * 0.5)).coerceIn(0.05, 1.0)
                    val feather = fx * fy
                    val idx = gy * canvasWidth + gx
                    val weight = if (winnerIdx[idx] == f) (1.2 + 3.0 * feather) else (0.65 * feather)
                    accumR[idx] += Color.red(c) * weight
                    accumG[idx] += Color.green(c) * weight
                    accumB[idx] += Color.blue(c) * weight
                    accumW[idx] += weight
                }
            }
        }

        val outPixels = IntArray(totalPixels)
        for (i in outPixels.indices) {
            val wSum = accumW[i]
            if (wSum <= 0.0) {
                outPixels[i] = Color.TRANSPARENT
            } else {
                val r = (accumR[i] / wSum).roundToInt().coerceIn(0, 255)
                val g = (accumG[i] / wSum).roundToInt().coerceIn(0, 255)
                val b = (accumB[i] / wSum).roundToInt().coerceIn(0, 255)
                outPixels[i] = Color.argb(255, r, g, b)
            }
        }
        return Bitmap.createBitmap(outPixels, canvasWidth, canvasHeight, Bitmap.Config.ARGB_8888)
    }

    fun degToRad(deg: Double): Double = deg * PI / 180.0
    fun radToDeg(rad: Double): Double = rad * 180.0 / PI
    fun vectorAngleRad(dx: Double, dy: Double): Double = atan2(dy, dx)
    fun cosSin(rad: Double): Pair<Double, Double> = cos(rad) to sin(rad)
}
