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
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import org.opencv.stitching.Stitcher
import java.io.File
import java.io.FileDescriptor
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max
import kotlin.math.roundToInt

enum class StitchMode(val label: String, val code: Int) {
    PANORAMA("Panorama (Silindris / Sferis)", Stitcher.PANORAMA),
    SCANS("Scan Datar (Homografi Planar)", Stitcher.SCANS)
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
        val inputMats = ArrayList<Mat>(limitedUris.size)
        val panoMat = Mat()

        try {
            limitedUris.forEachIndexed { index, uri ->
                onProgress("Memuat & mendekode foto ${index + 1}/${limitedUris.size} (HEIC/JPEG + EXIF)...")
                val bmp = decodeOrientedBitmap(
                    context = context,
                    uri = uri,
                    maxLongEdge = config.resolutionTier.maxLongEdgePx
                ) ?: return@withContext StitchOutcome(
                    success = false,
                    message = "Gagal membaca berkas gambar ke-${index + 1}."
                )

                val rgbaMat = Mat()
                val bgrMat = Mat()
                Utils.bitmapToMat(bmp, rgbaMat)
                bmp.recycle()

                Imgproc.cvtColor(rgbaMat, bgrMat, Imgproc.COLOR_RGBA2BGR)
                rgbaMat.release()

                inputMats.add(bgrMat)
            }

            onProgress("Mendeteksi fitur overlap, pencocokan homografi & koreksi horizon...")
            val stitcher = Stitcher.create(config.mode.code)
            stitcher.setWaveCorrection(config.waveCorrection)
            stitcher.setPanoConfidenceThresh(config.confidenceThreshold)

            val status = stitcher.stitch(inputMats, panoMat)

            if (status != Stitcher.OK || panoMat.empty()) {
                val reason = when (status) {
                    Stitcher.ERR_NEED_MORE_IMGS ->
                        "Area overlap antar foto kurang lebar atau fitur visual terlalu minim. Pastikan tumpang-tindih antar frame minimal 25–35%."
                    Stitcher.ERR_HOMOGRAPHY_EST_FAIL ->
                        "Estimasi homografi gagal karena pergeseran kamera terlalu ekstrem atau objek bergerak dominan di area overlap."
                    Stitcher.ERR_CAMERA_PARAMS_ADJUST_FAIL ->
                        "Kalibrasi parameter kamera (bundle adjustment) gagal menyatukan sudut lensa."
                    else ->
                        "Proses penggabungan gagal dengan kode status OpenCV: $status."
                }
                return@withContext StitchOutcome(
                    success = false,
                    elapsedMs = System.currentTimeMillis() - startTime,
                    message = reason
                )
            }

            val finalMat = if (config.autoCropBorders) {
                onProgress("Memangkas tepian melengkung & merapikan bingkai panorama...")
                cropBlackBorders(panoMat)
            } else {
                panoMat.clone()
            }

            onProgress("Merender hasil akhir resolusi penuh...")
            val outRgba = Mat()
            Imgproc.cvtColor(finalMat, outRgba, Imgproc.COLOR_BGR2RGBA)
            finalMat.release()

            val resultBitmap = Bitmap.createBitmap(
                outRgba.cols(),
                outRgba.rows(),
                Bitmap.Config.ARGB_8888
            )
            Utils.matToBitmap(outRgba, resultBitmap)
            outRgba.release()

            val elapsed = System.currentTimeMillis() - startTime
            StitchOutcome(
                success = true,
                bitmap = resultBitmap,
                width = resultBitmap.width,
                height = resultBitmap.height,
                elapsedMs = elapsed,
                message = "CebongRamic berhasil menggabungkan ${limitedUris.size} foto menjadi ${resultBitmap.width} × ${resultBitmap.height} px dalam ${String.format(Locale.US, "%.2f", elapsed / 1000.0)} dtk."
            )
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
            inputMats.forEach { it.release() }
            panoMat.release()
        }
    }

    private fun decodeOrientedBitmap(
        context: Context,
        uri: Uri,
        maxLongEdge: Int
    ): Bitmap? {
        val resolver = context.contentResolver

        // Pada Android 9+ (API 28+), ImageDecoder menangani HEIC (termasuk 10-bit HDR) & rotasi EXIF secara native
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

    private fun cropBlackBorders(srcBgr: Mat): Mat {
        val bordered = Mat()
        Core.copyMakeBorder(
            srcBgr, bordered, 10, 10, 10, 10,
            Core.BORDER_CONSTANT, Scalar(0.0, 0.0, 0.0)
        )

        val gray = Mat()
        val thresh = Mat()
        Imgproc.cvtColor(bordered, gray, Imgproc.COLOR_BGR2GRAY)
        Imgproc.threshold(gray, thresh, 1.0, 255.0, Imgproc.THRESH_BINARY)

        val contours = ArrayList<MatOfPoint>()
        val hierarchy = Mat()
        Imgproc.findContours(
            thresh, contours, hierarchy,
            Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE
        )

        if (contours.isEmpty()) {
            bordered.release()
            gray.release()
            thresh.release()
            hierarchy.release()
            return srcBgr.clone()
        }

        val largestContour = contours.maxByOrNull { Imgproc.contourArea(it) }!!
        val rect: Rect = Imgproc.boundingRect(largestContour)

        val inset = 2
        val safeX = (rect.x + inset).coerceIn(0, bordered.cols() - 1)
        val safeY = (rect.y + inset).coerceIn(0, bordered.rows() - 1)
        val safeW = (rect.width - inset * 2).coerceIn(1, bordered.cols() - safeX)
        val safeH = (rect.height - inset * 2).coerceIn(1, bordered.rows() - safeY)

        val cropped = Mat(bordered, Rect(safeX, safeY, safeW, safeH)).clone()

        contours.forEach { it.release() }
        hierarchy.release()
        thresh.release()
        gray.release()
        bordered.release()

        return cropped
    }

    suspend fun savePanoramaToGallery(
        context: Context,
        bitmap: Bitmap,
        format: ExportFormat = ExportFormat.HEIC
    ): Result<SaveResult> = withContext(Dispatchers.IO) {
        val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

        if (format == ExportFormat.HEIC) {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.P) {
                return@withContext saveJpegToGallery(
                    context = context,
                    bitmap = bitmap,
                    timestamp = timestamp,
                    fallbackNote = "Export HEIC membutuhkan Android 9+; otomatis disimpan sebagai JPEG."
                )
            }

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
                    encodeBitmapWithHeifWriter(pfd.fileDescriptor, bitmap)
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
                FileOutputStream(file).use { fos ->
                    encodeBitmapWithHeifWriter(fos.fd, bitmap)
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

    private fun encodeBitmapWithHeifWriter(fd: FileDescriptor, bitmap: Bitmap) {
        val writer = HeifWriter.Builder(
            fd,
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
